"""Ruleaza aceleasi metode pe imagini REALE (ex. felii T2/ADC exportate din PI-CAI).

Structura asteptata:
    folder/benign/*.png|*.npy
    folder/malign/*.png|*.npy
Toate imaginile sunt aduse la aceeasi dimensiune (implicit 64x64) si normalizate.

Exemplu:  python experiments/run_on_folder.py data/real --size 64
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eigenimages import EigenImages, binary_metrics  # noqa: E402
from src.linalg_tools import rpca_ialm  # noqa: E402


def load(path, size):
    if path.endswith(".npy"):
        a = np.load(path).astype(float)
    else:
        a = plt.imread(path).astype(float)
        if a.ndim == 3:
            a = a[..., :3].mean(-1)
    # redimensionare simpla prin esantionare (fara dependente in plus)
    yi = np.linspace(0, a.shape[0] - 1, size).astype(int)
    xi = np.linspace(0, a.shape[1] - 1, size).astype(int)
    a = a[np.ix_(yi, xi)]
    return (a - a.min()) / (np.ptp(a) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y = [], []
    for lab, sub in ((0, "benign"), (1, "malign")):
        files = sorted(glob.glob(os.path.join(args.folder, sub, "*.png")) +
                       glob.glob(os.path.join(args.folder, sub, "*.npy")))
        for f in files:
            X.append(load(f, args.size).ravel())
            y.append(lab)
    X, y = np.array(X), np.array(y, bool)
    print(f"{len(y)} imagini ({y.sum()} maligne, {(~y).sum()} benigne)")
    if len(y) < 10 or y.sum() == 0 or (~y).sum() == 0:
        sys.exit("Prea putine imagini sau lipseste o clasa.")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(y))
    ntr = int(0.7 * len(y))
    tr, te = idx[:ntr], idx[ntr:]

    # 1) eigen-imagini + cel mai apropiat vecin
    m = EigenImages(var_kept=0.95).fit(X[tr], y[tr])
    print("eigen-imagini NN:", binary_metrics(y[te], m.predict_nn(X[te])))

    # 2) distanta fata de subspatiul benign (DFFS)
    #    benignii din antrenare se impart: jumatate pentru subspatiu, jumatate
    #    pentru calibrarea pragului (altfel eroarea in-sample e artificial mica)
    ben = tr[~y[tr]]
    fit_b, cal_b = ben[: len(ben) // 2], ben[len(ben) // 2:]
    mb = EigenImages(var_kept=0.95).fit(X[fit_b])
    thr = np.percentile(mb.distance_from_space(X[cal_b]), 95)
    e_te = mb.distance_from_space(X[te])
    print("DFFS (prag = percentila 95 benigni de calibrare):",
          binary_metrics(y[te], e_te > thr))

    # 3) RPCA pe matricea pixeli x pacienti
    M = X.T
    L, S, info = rpca_ialm(M, lam=3 / np.sqrt(M.shape[0]))
    score = np.abs(S).max(0)
    print("RPCA: iteratii", info["iter"], "| scor mediu benign / malign:",
          score[~y].mean().round(3), score[y].mean().round(3))


if __name__ == "__main__":
    main()
