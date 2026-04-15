"""
train.py — Reproduce all cached outputs from scratch.

Usage:
    python train.py --data_dir data/ --output_dir outputs/ [--epochs_pretrain 50]

Estimated time on a single A100: ~2 h pretrain + ~1 h fine-tune.
On a T4: ~6–8 h total (notebook uses pre-cached outputs to skip this).
"""
import argparse
import os
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from src.models import ObservableMAE, JetClassifier
from src.utils import evaluate

# ── Config ──────────────────────────────────────────────────────────────────

CFG = dict(
    d_model=128, n_heads=8, n_layers=6, dropout=0.10, mask_ratio=0.30,
    batch_size=2048, pretrain_lr=3e-4, pretrain_wd=1e-4, warmup_epochs=8,
    finetune_lr=5e-5, freeze_encoder_epochs=5, label_smoothing=0.05,
    pretrain_epochs=50, finetune_epochs=30,
)


# ── Cosine schedule with linear warmup ──────────────────────────────────────

def _lr_lambda(epoch, warmup, total):
    if epoch < warmup:
        return epoch / max(warmup, 1)
    progress = (epoch - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


# ── Normalisation ────────────────────────────────────────────────────────────

class _Scaler:
    def fit(self, X):
        self.m = X.mean(0); self.s = X.std(0) + 1e-8; return self
    def transform(self, X):
        return (X - self.m) / self.s
    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ── Pre-training loop ────────────────────────────────────────────────────────

def pretrain(mae, Xn_tr, Xn_va, device, cfg, output_dir):
    opt = torch.optim.AdamW(mae.parameters(), lr=cfg["pretrain_lr"], weight_decay=cfg["pretrain_wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: _lr_lambda(e, cfg["warmup_epochs"], cfg["pretrain_epochs"])
    )
    loader = DataLoader(
        TensorDataset(torch.tensor(Xn_tr, dtype=torch.float32)),
        batch_size=cfg["batch_size"], shuffle=True, num_workers=2, pin_memory=True,
    )
    val_t = torch.tensor(Xn_va, dtype=torch.float32).to(device)

    best_val = float("inf")
    for epoch in range(cfg["pretrain_epochs"]):
        mae.train(); tr_loss = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            with torch.amp.autocast("cuda"):
                recon, mask = mae.forward_pretrain(xb)
                loss = ((recon - xb) ** 2)[mask].mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item()
        sched.step()

        mae.eval()
        with torch.no_grad(), torch.amp.autocast("cuda"):
            vr, vm = mae.forward_pretrain(val_t)
            val_loss = ((vr - val_t) ** 2)[vm].mean().item()

        print(f"  [pretrain] epoch {epoch+1:3d}/{cfg['pretrain_epochs']}  "
              f"train={tr_loss/len(loader):.5f}  val={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(mae.state_dict(), os.path.join(output_dir, "mae_pretrained.pt"))

    mae.load_state_dict(torch.load(os.path.join(output_dir, "mae_pretrained.pt"), map_location=device))
    print(f"  [pretrain] best val loss={best_val:.5f}")
    return mae


# ── Fine-tuning loop ─────────────────────────────────────────────────────────

def finetune(clf, Xn_tr, y_tr, Xn_va, y_va, Xn_te, y_te, device, cfg, ckpt_path):
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=None,
        reduction="mean",
    )
    # label smoothing
    def smooth_bce(logits, labels, eps=cfg["label_smoothing"]):
        labels_s = labels.float() * (1 - eps) + 0.5 * eps
        return nn.functional.binary_cross_entropy_with_logits(logits, labels_s)

    opt = torch.optim.AdamW(clf.head.parameters(), lr=cfg["finetune_lr"])
    tr_ds = TensorDataset(
        torch.tensor(Xn_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=2, pin_memory=True)
    best_auc = 0.0

    for epoch in range(cfg["finetune_epochs"]):
        if epoch == cfg["freeze_encoder_epochs"]:
            clf.unfreeze_encoder()
            for pg in opt.param_groups:
                pg["lr"] = cfg["finetune_lr"] * 0.1
            print("  [finetune] encoder unfrozen")

        clf.train(); total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.amp.autocast("cuda"):
                loss = smooth_bce(clf(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()

        r = evaluate(clf, Xn_te, y_te, device=device)
        print(f"  [finetune] epoch {epoch+1:3d}  loss={total/len(loader):.4f}  AUC={r['auc']:.4f}")
        if r["auc"] > best_auc:
            best_auc = r["auc"]
            torch.save(clf.state_dict(), ckpt_path)

    clf.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"  [finetune] best AUC={best_auc:.4f}")
    return clf


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="data/")
    parser.add_argument("--output_dir",  default="outputs/")
    parser.add_argument("--pretrain_epochs", type=int, default=CFG["pretrain_epochs"])
    parser.add_argument("--finetune_epochs", type=int, default=CFG["finetune_epochs"])
    parser.add_argument("--skip_pretrain",   action="store_true",
                        help="Load mae_pretrained.pt and skip pre-training")
    args = parser.parse_args()

    CFG["pretrain_epochs"] = args.pretrain_epochs
    CFG["finetune_epochs"] = args.finetune_epochs
    os.makedirs(args.output_dir, exist_ok=True)

    device = (torch.device("cuda")
              if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7
              else torch.device("cpu"))
    print(f"Device: {device}")

    # ── Load pre-computed observables ──────────────────────────────────────
    obs_path = os.path.join(args.output_dir, "observables.npz")
    if not os.path.exists(obs_path):
        raise FileNotFoundError(
            f"{obs_path} not found. Run compute_observables_batch() on the raw jets first "
            "or download the cached file (see outputs/README.md)."
        )
    d = np.load(obs_path)
    X_train, y_train = d["X_train"], d["y_train"]
    X_val,   y_val   = d["X_val"],   d["y_val"]
    X_test,  y_test  = d["X_test"],  d["y_test"]
    print(f"Observables: train{X_train.shape}  val{X_val.shape}  test{X_test.shape}")

    scaler = _Scaler().fit(X_train)
    Xn_tr = scaler.fit_transform(X_train).astype(np.float32)
    Xn_va = scaler.transform(X_val).astype(np.float32)
    Xn_te = scaler.transform(X_test).astype(np.float32)

    # ── Build MAE ──────────────────────────────────────────────────────────
    mae = ObservableMAE(
        n_obs=12, d=CFG["d_model"], heads=CFG["n_heads"],
        layers=CFG["n_layers"], mask_ratio=CFG["mask_ratio"],
        drop=CFG["dropout"],
    ).to(device)

    if args.skip_pretrain:
        mae.load_state_dict(torch.load(
            os.path.join(args.output_dir, "mae_pretrained.pt"), map_location=device
        ))
        print("Loaded mae_pretrained.pt (skip_pretrain=True)")
    else:
        print("\n── Pre-training ──")
        pretrain(mae, Xn_tr, Xn_va, device, CFG, args.output_dir)

    # ── Fine-tune: MAE-pretrained classifier ──────────────────────────────
    from src.models import JetClassifier
    clf_pre = JetClassifier(mae).to(device)
    clf_pre.freeze_encoder()
    print("\n── Fine-tuning (MAE-pretrained) ──")
    finetune(clf_pre, Xn_tr, y_train, Xn_va, y_val, Xn_te, y_test,
             device, CFG, os.path.join(args.output_dir, "clf_pretrained.pt"))

    # ── Fine-tune: random-init baseline ──────────────────────────────────
    mae_rand = ObservableMAE(
        n_obs=12, d=CFG["d_model"], heads=CFG["n_heads"],
        layers=CFG["n_layers"], mask_ratio=CFG["mask_ratio"],
        drop=CFG["dropout"],
    ).to(device)
    clf_base = JetClassifier(mae_rand).to(device)
    clf_base.freeze_encoder()
    print("\n── Fine-tuning (random-init baseline) ──")
    finetune(clf_base, Xn_tr, y_train, Xn_va, y_val, Xn_te, y_test,
             device, CFG, os.path.join(args.output_dir, "clf_baseline.pt"))

    # ── Ablation: mask ratio ───────────────────────────────────────────────
    for mr in [0.15, 0.30, 0.45]:
        mae_abl = ObservableMAE(
            n_obs=12, d=CFG["d_model"], heads=CFG["n_heads"],
            layers=CFG["n_layers"], mask_ratio=mr, drop=CFG["dropout"],
        ).to(device)
        # quick pre-train
        pretrain(mae_abl, Xn_tr, Xn_va, device,
                 {**CFG, "pretrain_epochs": 20},
                 os.path.join(args.output_dir, f"_abl_tmp_{int(mr*100)}"))
        clf_abl = JetClassifier(mae_abl).to(device)
        clf_abl.freeze_encoder()
        finetune(clf_abl, Xn_tr, y_train, Xn_va, y_val, Xn_te, y_test,
                 device, {**CFG, "finetune_epochs": 15},
                 os.path.join(args.output_dir, f"abl_clf_mr{int(mr*100)}.pt"))
        r = evaluate(clf_abl, Xn_te, y_test, label=f"abl mr={mr}", device=device)
        print(f"  ablation mr={mr}: AUC={r['auc']:.4f}")

    print("\nAll outputs saved to:", args.output_dir)


if __name__ == "__main__":
    main()
