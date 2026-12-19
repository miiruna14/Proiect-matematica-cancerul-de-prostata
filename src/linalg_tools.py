"""
Instrumente de algebra liniara implementate de la zero (doar numpy):
SVD trunchiat, pseudoinversa, operatori de prag (soft / SVT),
Robust PCA prin IALM, NMF (Lee-Seung), HOSVD.
Fiecare functie corespunde unei sectiuni din partea teoretica (PDF).
"""
import numpy as np


# ---------------------------------------------------------------- SVD / PCA
def svd_truncate(A, k):
    """Aproximarea optima de rang k (Eckart-Young-Mirsky)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k], s


def pinv_svd(A, tol=None):
    """Pseudoinversa Moore-Penrose: A+ = V Sigma+ U^T."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if tol is None:
        tol = max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0)
    s_inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1), 0.0)
    return (Vt.T * s_inv) @ U.T


def penrose_residuals(A, Ap):
    """Erorile celor 4 conditii Penrose (toate trebuie sa fie ~0)."""
    return [np.linalg.norm(A @ Ap @ A - A),
            np.linalg.norm(Ap @ A @ Ap - Ap),
            np.linalg.norm((A @ Ap).T - A @ Ap),
            np.linalg.norm((Ap @ A).T - Ap @ A)]


# ------------------------------------------------------- operatori de prag
def soft_threshold(X, tau):
    """Operatorul proximal al normei l1: S_tau(x) = sign(x) max(|x|-tau, 0)."""
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def svt(X, tau):
    """Singular Value Thresholding: operatorul proximal al normei nucleare."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    r = int((s > 0).sum())
    return (U[:, :r] * s[:r]) @ Vt[:r], r


# ------------------------------------------------------------ Robust PCA
def rpca_ialm(M, lam=None, tol=1e-7, max_iter=500, rho=1.5):
    """
    Robust PCA (Principal Component Pursuit):
        min ||L||_* + lam ||S||_1   s.l.  M = L + S
    rezolvat cu Inexact Augmented Lagrange Multipliers (Lin, Chen, Ma 2010).
    """
    m, n = M.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    norm_M = np.linalg.norm(M, "fro")
    spec = np.linalg.norm(M, 2)
    Y = M / max(spec, np.abs(M).max() / lam)        # multiplicator initial
    mu = 1.25 / spec
    mu_bar = mu * 1e7
    L = np.zeros_like(M)
    S = np.zeros_like(M)
    hist = []
    for it in range(max_iter):
        L, rank = svt(M - S + Y / mu, 1.0 / mu)
        S = soft_threshold(M - L + Y / mu, lam / mu)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        err = np.linalg.norm(Z, "fro") / norm_M
        hist.append(err)
        if err < tol:
            break
    return L, S, {"iter": it + 1, "rank": rank, "err": hist}


# --------------------------------------------------------------------- NMF
def nmf(X, r, n_iter=800, seed=0, eps=1e-10):
    """Factorizare nenegativa X ~ W H cu actualizarile multiplicative Lee-Seung
    (pentru norma Frobenius). Eroarea nu creste de la o iteratie la alta."""
    rng = np.random.default_rng(seed)
    m, n = X.shape
    W = rng.random((m, r)) + 0.1
    H = rng.random((r, n)) + 0.1
    errs = []
    for _ in range(n_iter):
        H *= (W.T @ X) / (W.T @ W @ H + eps)
        W *= (X @ H.T) / (W @ H @ H.T + eps)
        errs.append(np.linalg.norm(X - W @ H, "fro"))
    return W, H, errs


# ------------------------------------------------------------ tensori/HOSVD
def unfold(T, mode):
    """Matricizarea (desfasurarea) tensorului dupa modul dat."""
    return np.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)


def mode_product(T, M, mode):
    """Produsul tensor x_mode matrice."""
    Tm = np.moveaxis(T, mode, 0)
    shp = Tm.shape
    R = (M @ Tm.reshape(shp[0], -1)).reshape((M.shape[0],) + shp[1:])
    return np.moveaxis(R, 0, mode)


def hosvd(T, ranks=None):
    """Higher-Order SVD (De Lathauwer, De Moor, Vandewalle 2000).
    T = G x_1 U1 x_2 U2 ... ; Uk = vectorii singulari stangi ai lui unfold(T,k)."""
    Us = []
    for k in range(T.ndim):
        U, _, _ = np.linalg.svd(unfold(T, k), full_matrices=False)
        if ranks is not None:
            U = U[:, :ranks[k]]
        Us.append(U)
    G = T
    for k, U in enumerate(Us):
        G = mode_product(G, U.T, k)
    return G, Us


def hosvd_reconstruct(G, Us):
    T = G
    for k, U in enumerate(Us):
        T = mode_product(T, U, k)
    return T
