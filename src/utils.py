"""
utils.py — evaluation helpers, Lorentz boost to CoM frame, PySR Pareto utilities.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score


# ── Evaluation ─────────────────────────────────────────────────────────────


def evaluate(clf, X_te, y_te, label: str = "", device=None):
    """Run inference and return AUC, accuracy, ROC curve, and ε_S at 1/ε_B=10."""
    if device is None:
        device = next(clf.parameters()).device
    clf.eval()
    preds = []
    loader = DataLoader(
        TensorDataset(torch.tensor(X_te, dtype=torch.float32)),
        batch_size=8192, shuffle=False, num_workers=0,
    )
    with torch.no_grad():
        for (xb,) in loader:
            preds.extend(torch.sigmoid(clf(xb.to(device))).cpu().tolist())
    p = np.array(preds)
    auc = roc_auc_score(y_te, p)
    acc = accuracy_score(y_te, p > 0.5)
    fpr, tpr, _ = roc_curve(y_te, p)
    eps_s = float(np.interp(10.0, (1 / (tpr + 1e-10))[::-1], fpr[::-1]))
    if label:
        print(f"  [{label}] AUC={auc:.4f}  Acc={acc:.4f}  eps_S10={eps_s:.4f}")
    return dict(auc=auc, acc=acc, fpr=fpr, tpr=tpr, scores=p, eps_s=eps_s)


# ── Lorentz boost ──────────────────────────────────────────────────────────


def boost_to_com(jet: np.ndarray, pt_cut: float = 0.5):
    """
    Boost jet constituents to the jet rest frame (p_J_vec = 0).

    Parameters
    ----------
    jet : (M, 4) ndarray — (pT, eta, phi, pdg_id) in lab frame
    pt_cut : pT threshold for alive constituents

    Returns
    -------
    p4_rest : (M, 4) ndarray — (E, px, py, pz) in rest frame
    alive   : (M,) bool mask
    """
    pt = jet[:, 0]; eta = jet[:, 1]; phi = jet[:, 2]
    alive = pt > pt_cut
    px = pt * np.cos(phi); py = pt * np.sin(phi)
    pz = pt * np.sinh(eta); E  = pt * np.cosh(eta)

    E_J  = E[alive].sum()
    px_J = px[alive].sum()
    py_J = py[alive].sum()
    pz_J = pz[alive].sum()
    mJ   = np.sqrt(max(E_J ** 2 - px_J ** 2 - py_J ** 2 - pz_J ** 2, 0.0))

    if mJ < 1e-6:
        return np.stack([E, px, py, pz], -1), alive

    bx, by, bz = px_J / E_J, py_J / E_J, pz_J / E_J
    b2 = bx ** 2 + by ** 2 + bz ** 2
    gamma = 1.0 / np.sqrt(max(1.0 - b2, 1e-12))
    bdotp = bx * px + by * py + bz * pz
    fac   = (gamma - 1) / b2 * bdotp - gamma * E
    E_b  = gamma * (E - bdotp)
    px_b = px + bx * fac
    py_b = py + by * fac
    pz_b = pz + bz * fac
    return np.stack([E_b, px_b, py_b, pz_b], -1), alive


# ── PySR helpers ───────────────────────────────────────────────────────────


def find_pareto_elbow(complexity: np.ndarray, mse: np.ndarray) -> int:
    """
    Return the index of the elbow point on the complexity–MSE Pareto front.
    Uses the perpendicular distance from the line connecting the first and
    last points; restricts to complexity >= 5 to avoid trivially simple
    expressions.
    """
    log_mse = np.log(mse + 1e-30)
    cx = (complexity - complexity.min()) / (complexity.max() - complexity.min() + 1e-10)
    cy = (log_mse - log_mse.min()) / (log_mse.max() - log_mse.min() + 1e-10)
    x1, y1 = cx[0], cy[0]
    x2, y2 = cx[-1], cy[-1]
    dx, dy  = x2 - x1, y2 - y1
    norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-10
    dist = np.abs(dy * cx - dx * cy + x2 * y1 - y2 * x1) / norm
    mask = complexity >= 5
    if mask.sum() == 0:
        return int(np.argmax(dist))
    return int(np.where(mask)[0][np.argmax(dist[np.where(mask)[0]])])


def eval_symbolic(eqs, bi: int, feature_names: list, X_test: np.ndarray):
    """
    Evaluate a PySR equation (from pareto CSV row `bi`) on `X_test`.

    `feature_names` must match the column order of X_test.
    Returns predicted scores as a float64 array, or None on failure.
    """
    eq_str = eqs.iloc[bi]["equation"]
    local = {name: X_test[:, i] for i, name in enumerate(feature_names)}
    local.update({"square": np.square, "sqrt": np.sqrt, "log": np.log})
    try:
        return eval(eq_str, {"__builtins__": {}}, local).astype(np.float64)
    except Exception as e:
        print(f"eval error: {e}")
        return None
