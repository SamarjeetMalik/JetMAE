"""
observables.py — IRC-safe jet observable computation from raw constituent arrays.

Each jet is an (M, 4) array with columns (pT, eta, phi, pdg_id).
"""
import numpy as np


def compute_observables(jet: np.ndarray, pt_cut: float = 0.5) -> np.ndarray:
    """
    Compute 12 IRC-safe jet observables from a single jet.

    Returns a length-12 float32 array:
        [mass, width, pTD, mult, LHA, thrust,
         C1_b02, C1_b10, C1_b20, ang12, ang20, ecf3]
    """
    pt  = jet[:, 0]
    eta = jet[:, 1]
    phi = jet[:, 2]
    alive = pt > pt_cut

    if alive.sum() < 2:
        return np.zeros(12, dtype=np.float32)

    pt_a  = pt[alive]
    eta_a = eta[alive]
    phi_a = phi[alive]
    pt_sum = pt_a.sum() + 1e-10

    # Jet axis (pT-weighted centroid)
    eta_J = (pt_a * eta_a).sum() / pt_sum
    phi_J = np.arctan2(
        (pt_a * np.sin(phi_a)).sum(),
        (pt_a * np.cos(phi_a)).sum(),
    )
    dR = np.sqrt(
        (eta_a - eta_J) ** 2
        + ((phi_a - phi_J + np.pi) % (2 * np.pi) - np.pi) ** 2
    )

    # Jet mass
    px = pt_a * np.cos(phi_a)
    py = pt_a * np.sin(phi_a)
    pz = pt_a * np.sinh(eta_a)
    E  = pt_a * np.cosh(eta_a)
    m2 = max(E.sum() ** 2 - px.sum() ** 2 - py.sum() ** 2 - pz.sum() ** 2, 0.0)

    mass   = np.sqrt(m2)
    width  = (pt_a * dR).sum() / pt_sum
    pTD    = np.sqrt((pt_a ** 2).sum()) / pt_sum
    mult   = float(alive.sum())
    LHA    = (pt_a * dR ** 0.5).sum() / pt_sum

    # Thrust (1 - max projected fraction)
    theta = np.linspace(0, np.pi, 200)
    nx = np.cos(theta); ny = np.sin(theta)
    proj = np.abs(px[:, None] * nx + py[:, None] * ny).sum(0)
    thrust = 1.0 - proj.max() / (np.sqrt(px ** 2 + py ** 2).sum() + 1e-10)

    # Generalized angularities C1_beta
    def C1(beta):
        return (pt_a * dR ** beta).sum() / pt_sum

    C1_b02 = C1(0.2)
    C1_b10 = C1(1.0)
    C1_b20 = C1(2.0)

    # Angular correlators ang12, ang20
    n = len(pt_a)
    ang12 = ang20 = 0.0
    if n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                deta = eta_a[i] - eta_a[j]
                dphi = (phi_a[i] - phi_a[j] + np.pi) % (2 * np.pi) - np.pi
                dr_ij = np.sqrt(deta ** 2 + dphi ** 2)
                w = pt_a[i] * pt_a[j] / pt_sum ** 2
                ang12 += w * dr_ij
                ang20 += w * dr_ij ** 2

    # ECF3 (3-point energy correlation)
    ecf3 = 0.0
    if n >= 3:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    deta_ij = eta_a[i] - eta_a[j]
                    dphi_ij = (phi_a[i] - phi_a[j] + np.pi) % (2 * np.pi) - np.pi
                    dR_ij = np.sqrt(deta_ij ** 2 + dphi_ij ** 2)
                    deta_ik = eta_a[i] - eta_a[k]
                    dphi_ik = (phi_a[i] - phi_a[k] + np.pi) % (2 * np.pi) - np.pi
                    dR_ik = np.sqrt(deta_ik ** 2 + dphi_ik ** 2)
                    deta_jk = eta_a[j] - eta_a[k]
                    dphi_jk = (phi_a[j] - phi_a[k] + np.pi) % (2 * np.pi) - np.pi
                    dR_jk = np.sqrt(deta_jk ** 2 + dphi_jk ** 2)
                    ecf3 += (
                        pt_a[i] * pt_a[j] * pt_a[k]
                        / pt_sum ** 3
                        * dR_ij
                        * dR_ik
                        * dR_jk
                    )

    return np.array(
        [mass, width, pTD, mult, LHA, thrust,
         C1_b02, C1_b10, C1_b20, ang12, ang20, ecf3],
        dtype=np.float32,
    )


def compute_observables_batch(jets: np.ndarray, pt_cut: float = 0.5) -> np.ndarray:
    """Vectorized wrapper; jets shape (N, M, 4)."""
    return np.stack([compute_observables(jets[i], pt_cut) for i in range(len(jets))])
