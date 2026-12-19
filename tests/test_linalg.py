"""Teste numerice pentru rezultatele teoretice din PDF.
Rulare:  python -m pytest -q   (sau  python tests/test_linalg.py)"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.linalg_tools import (pinv_svd, penrose_residuals, svd_truncate, svt,  # noqa: E402
                              soft_threshold, nmf, hosvd, hosvd_reconstruct,
                              rpca_ialm, unfold)

rng = np.random.default_rng(1)


def test_penrose():
    A = rng.standard_normal((30, 8)) @ rng.standard_normal((8, 20))   # rang 8
    P = pinv_svd(A)
    assert max(penrose_residuals(A, P)) < 1e-10
    assert np.allclose(P, np.linalg.pinv(A))


def test_least_squares_min_norm():
    A = rng.standard_normal((20, 5)) @ rng.standard_normal((5, 10))
    b = rng.standard_normal(20)
    x = pinv_svd(A) @ b
    x_ls = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(x, x_ls)


def test_eckart_young():
    A = rng.standard_normal((40, 25))
    s = np.linalg.svd(A, compute_uv=False)
    for k in (1, 5, 10):
        Ak, _ = svd_truncate(A, k)
        assert np.isclose(np.linalg.norm(A - Ak) ** 2, np.sum(s[k:] ** 2))
        assert np.isclose(np.linalg.norm(A - Ak, 2), s[k])
        # orice alta matrice de rang k (aleatoare) e mai proasta
        B = rng.standard_normal((40, k)) @ rng.standard_normal((k, 25))
        assert np.linalg.norm(A - B) >= np.linalg.norm(A - Ak)


def test_prox_operators():
    # soft-threshold = argmin tau|x|_1 + 1/2||x-y||^2  (verificare pe grila)
    y, tau = 0.7, 0.3
    grid = np.linspace(-2, 2, 400001)
    f = tau * np.abs(grid) + 0.5 * (grid - y) ** 2
    assert abs(grid[np.argmin(f)] - soft_threshold(np.array(y), tau)) < 1e-4
    # SVT micsoreaza valorile singulare cu tau
    Y = rng.standard_normal((15, 10))
    L, _ = svt(Y, 1.0)
    s, sl = np.linalg.svd(Y, compute_uv=False), np.linalg.svd(L, compute_uv=False)
    assert np.allclose(sl, np.maximum(s - 1.0, 0), atol=1e-10)


def test_nmf_monotone():
    X = np.abs(rng.standard_normal((50, 12)))
    W, H, errs = nmf(X, 3, n_iter=300)
    assert (W >= 0).all() and (H >= 0).all()
    assert np.all(np.diff(errs) <= 1e-9)


def test_hosvd_exact_full_rank():
    T = rng.standard_normal((6, 5, 4))
    G, Us = hosvd(T, T.shape)
    assert np.allclose(hosvd_reconstruct(G, Us), T)
    # all-orthogonality: liniile desfasurarii mod-1 ale nucleului sunt ortogonale
    G1 = unfold(G, 0)
    Gram = G1 @ G1.T
    assert np.allclose(Gram - np.diag(np.diag(Gram)), 0, atol=1e-10)


def test_rpca_recovers():
    L0 = rng.standard_normal((60, 3)) @ rng.standard_normal((3, 60))
    S0 = np.zeros((60, 60))
    idx = rng.random((60, 60)) < 0.05
    S0[idx] = 10 * rng.standard_normal(idx.sum())
    L, S, info = rpca_ialm(L0 + S0)
    assert np.linalg.norm(L - L0) / np.linalg.norm(L0) < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
