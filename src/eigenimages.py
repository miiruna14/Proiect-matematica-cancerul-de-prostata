"""
Eigen-imagini (metoda "eigenfaces", Turk & Pentland 1991) aplicata pe
volume RMN multiparametrice: PCA prin SVD + clasificare in subspatiu.
"""
import numpy as np


class EigenImages:
    def __init__(self, var_kept=0.95, k=None):
        self.var_kept = var_kept
        self.k = k

    def fit(self, X, y=None):
        """X: N x d (o linie = o imagine vectorizata)."""
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        # SVD a matricei centrate: Xc = U S V^T ; coloanele lui V = eigen-imagini
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.sing = s
        self.explained = s ** 2 / np.sum(s ** 2)
        if self.k is None:
            self.k = int(np.searchsorted(np.cumsum(self.explained),
                                         self.var_kept) + 1)
        self.Vk = Vt[: self.k].T                      # d x k, coloane ortonormate
        if y is not None:
            self.Z = self.transform(X)
            self.y = np.asarray(y)
            self.centroids = {c: self.Z[self.y == c].mean(0)
                              for c in np.unique(self.y)}
        return self

    def transform(self, X):
        """z = Vk^T (x - mu) = Vk^+ (x - mu)  (proiectie ortogonala)."""
        return (X - self.mu) @ self.Vk

    def reconstruct(self, X):
        """x_hat = mu + Vk Vk^T (x - mu)."""
        return self.mu + self.transform(X) @ self.Vk.T

    def distance_from_space(self, X):
        """epsilon = ||(x - mu) - Vk Vk^T (x - mu)|| (distanta fata de subspatiu)."""
        return np.linalg.norm(X - self.reconstruct(X), axis=1)

    def predict_nn(self, X):
        """Nearest Neighbor in R^k (ca in articolul Turk-Pentland)."""
        Z = self.transform(X)
        d = ((Z[:, None, :] - self.Z[None]) ** 2).sum(-1)
        return self.y[np.argmin(d, axis=1)]

    def predict_centroid(self, X):
        """Clasa cu centroidul cel mai apropiat (distanta euclidiana in R^k)."""
        Z = self.transform(X)
        cls = np.array(list(self.centroids))
        C = np.array([self.centroids[c] for c in cls])
        d = ((Z[:, None, :] - C[None]) ** 2).sum(-1)
        return cls[np.argmin(d, axis=1)]


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    return {"acc": (tp + tn) / len(y_true),
            "sens": tp / max(tp + fn, 1),
            "spec": tn / max(tn + fp, 1),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}
