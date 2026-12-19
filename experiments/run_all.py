"""
Ruleaza toate experimentele proiectului si salveaza figurile + metricile.

    python experiments/run_all.py

Rezultate: results/figures/*.png si results/metrics.json
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.phantom import make_cohort, make_patient, stack, SEQUENCES  # noqa: E402
from src.linalg_tools import (svd_truncate, pinv_svd, penrose_residuals,  # noqa: E402
                              rpca_ialm, nmf, hosvd, hosvd_reconstruct, unfold)
from src.eigenimages import EigenImages, binary_metrics  # noqa: E402

FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})
METRICS = {}
N = 64


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close()


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


# ===================================================================== date
cohort = make_cohort(200, seed=0)
y = np.array([p["malignant"] for p in cohort])
infl = np.array([p["inflamed"] for p in cohort])

# figura 0: exemple din cele 4 grupuri
rng = np.random.default_rng(7)
ex = [make_patient(rng, m, i) for m, i in [(0, 0), (0, 1), (1, 0), (1, 1)]]
titles = ["benign", "benign + inflamatie", "malign", "malign + inflamatie"]
fig, ax = plt.subplots(4, 4, figsize=(7, 7.2))
for r, p in enumerate(ex):
    for c, s in enumerate(SEQUENCES):
        ax[r, c].imshow(p["img"][s], cmap="gray", vmin=0, vmax=1.25)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0:
            ax[r, c].set_title(s)
        if c == 0:
            ax[r, c].set_ylabel(titles[r], fontsize=8)
save("fig0_fantome.png")

# ============================================= E0: pseudoinversa (verificare)
A = rng.standard_normal((6, 4)) @ rng.standard_normal((4, 9))   # rang 4
Ap = pinv_svd(A)
METRICS["E0_penrose_residuals"] = [float(x) for x in penrose_residuals(A, Ap)]
METRICS["E0_diff_numpy_pinv"] = float(np.linalg.norm(Ap - np.linalg.pinv(A)))

# ========================= E1: SVD pe o sectiune (ipoteza modurilor singulare)
p = ex[3]                        # malign + inflamatie
s = "DWI"
A = p["img"][s]
U, sv, Vt = np.linalg.svd(A)
comps = {"anatomie": p["parts"][s]["anat"], "BPH": p["parts"][s]["BPH"],
         "inflamatie I": p["parts"][s]["I"], "cancer C": p["parts"][s]["C"],
         "zgomot E": p["parts"][s]["E"]}
# energia fiecarei componente capturata de subspatiul primelor k moduri
ks = np.arange(1, 41)
capt = {}
for name, X in comps.items():
    tot = np.linalg.norm(X) ** 2
    capt[name] = [float(np.linalg.norm(U[:, :k].T @ X @ Vt[:k].T) ** 2 / tot)
                  for k in ks]
# atributia pe moduri individuale |u_k^T X v_k|^2 / ||X||^2
attrib = {name: [float((U[:, k] @ X @ Vt[k]) ** 2 / np.linalg.norm(X) ** 2)
                 for k in range(20)] for name, X in comps.items()}
METRICS["E1"] = {
    "sigma_first10": [float(x) for x in sv[:10]],
    "energy_rank": {str(k): float(np.sum(sv[:k] ** 2) / np.sum(sv ** 2))
                    for k in (1, 2, 3, 5, 10)},
    "captured_k5": {n: capt[n][4] for n in capt},
    "captured_k15": {n: capt[n][14] for n in capt},
}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].semilogy(np.arange(1, 65), sv, "o-", ms=2)
ax[0].set_xlabel("indicele k"); ax[0].set_ylabel(r"$\sigma_k$")
ax[0].set_title("Spectrul valorilor singulare (DWI)")
for n in capt:
    ax[1].plot(ks, capt[n], label=n)
ax[1].set_xlabel("k (nr. de moduri pastrate)")
ax[1].set_ylabel("fractiunea de energie capturata")
ax[1].set_title(r"$\|U_k^T X V_k\|_F^2/\|X\|_F^2$ pe componente")
ax[1].legend(fontsize=7)
save("fig1_svd_spectru.png")

fig, ax = plt.subplots(1, 5, figsize=(10, 2.3))
ax[0].imshow(A, cmap="gray"); ax[0].set_title("A (DWI)")
for j, k in enumerate((1, 3, 10)):
    Ak, _ = svd_truncate(A, k)
    ax[j + 1].imshow(Ak, cmap="gray"); ax[j + 1].set_title(f"rang {k}")
A10, _ = svd_truncate(A, 3)
ax[4].imshow(A - A10, cmap="gray"); ax[4].set_title("A - A_3 (rest)")
for a in ax:
    a.axis("off")
save("fig2_svd_reconstructii.png")

fig, ax = plt.subplots(figsize=(7, 2.6))
names = list(attrib)
M = np.array([attrib[n] for n in names])
im = ax.imshow(M, aspect="auto", cmap="magma")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.set_xticks(range(20)); ax.set_xticklabels(range(1, 21))
ax.set_xlabel("modul singular k")
ax.set_title(r"Atributia energiei pe moduri: $(u_k^T X v_k)^2/\|X\|_F^2$")
plt.colorbar(im, ax=ax, fraction=0.03)
save("fig3_svd_atributie.png")

# ===================== E2: Robust PCA pe matricea pacienti (DWI, 4096 x Np)
sub = cohort[:100]
Mdwi = np.array([q["img"]["DWI"].ravel() for q in sub]).T        # 4096 x 100
LAM = 3.0 / np.sqrt(Mdwi.shape[0])
L, S, info = rpca_ialm(Mdwi, lam=LAM)
sL = np.linalg.svd(L, compute_uv=False)
eff_rank = int(np.searchsorted(np.cumsum(sL**2) / np.sum(sL**2), 0.99) + 1)
ys = np.array([q["malignant"] for q in sub])
infs = np.array([q["inflamed"] for q in sub])
score_rpca = S.max(axis=0)                     # scor pacient: max(S) pozitiv
# baza de comparatie: SVD trunchiat cu rangul care pastreaza 95% din energia lui M
sM = np.linalg.svd(Mdwi, compute_uv=False)
k_svd = int(np.searchsorted(np.cumsum(sM**2) / np.sum(sM**2), 0.95) + 1)
Mk, _ = svd_truncate(Mdwi, k_svd)
R = Mdwi - Mk
score_svd = R.max(axis=0)


def best_threshold(score, ytrue):
    best = (0, None)
    for t in np.unique(score):
        acc = np.mean((score >= t) == ytrue)
        if acc > best[0]:
            best = (acc, t)
    return best[1]


def auc(score, ytrue):
    pos, neg = score[ytrue], score[~ytrue]
    return float(np.mean(pos[:, None] > neg[None, :]) +
                 0.5 * np.mean(pos[:, None] == neg[None, :]))


res_e2 = {}
for name, sc in (("RPCA_S", score_rpca), ("SVD_rest", score_svd)):
    t = best_threshold(sc, ys)
    pred = sc >= t
    mb = binary_metrics(ys, pred)
    mb["auc"] = auc(sc, ys)
    mb["spec_benign_inflamed"] = float(np.mean(~pred[(~ys) & infs]))
    mb["spec_benign_clean"] = float(np.mean(~pred[(~ys) & (~infs)]))
    res_e2[name] = mb
# segmentarea leziunii si corelatii cu componentele reale
dices, cS_C, cS_I, cL_I = [], [], [], []
dR, cR_C, cR_I = [], [], []
thr = 0.5 * np.median(score_rpca[ys])
thrR = 0.5 * np.median(score_svd[ys])
for j, q in enumerate(sub):
    Sj = S[:, j].reshape(N, N)
    Lj = L[:, j].reshape(N, N)
    Rj = R[:, j].reshape(N, N)
    if q["malignant"]:
        dices.append(dice(Sj > thr, q["cancer_mask"]))
        cS_C.append(corr(np.maximum(Sj, 0), q["parts"]["DWI"]["C"]))
        dR.append(dice(Rj > thrR, q["cancer_mask"]))
        cR_C.append(corr(np.maximum(Rj, 0), q["parts"]["DWI"]["C"]))
    if q["inflamed"]:
        cS_I.append(corr(np.maximum(Sj, 0), q["parts"]["DWI"]["I"]))
        cR_I.append(corr(np.maximum(Rj, 0), q["parts"]["DWI"]["I"]))
        cL_I.append(corr(Lj - Mdwi.mean(1).reshape(N, N),
                         q["parts"]["DWI"]["I"]))
res_e2["rpca"] = {"lambda": LAM, "eff_rank_L_99": eff_rank, "iter": info["iter"],
                  "final_rel_err": info["err"][-1],
                  "sparsity_S": float(np.mean(np.abs(S) > 1e-6)),
                  "dice_mean": float(np.mean(dices)),
                  "dice_median": float(np.median(dices)),
                  "corr_S_cancer": float(np.mean(cS_C)),
                  "corr_S_inflam": float(np.mean(cS_I)),
                  "corr_L_inflam": float(np.mean(cL_I))}
res_e2["svd_rest_detail"] = {"k": k_svd, "dice_mean": float(np.mean(dR)),
                              "corr_R_cancer": float(np.mean(cR_C)),
                              "corr_R_inflam": float(np.mean(cR_I))}
METRICS["E2"] = res_e2

# figura: 3 pacienti (benign+infl, malign, malign+infl)
pick = [int(np.where((~ys) & infs)[0][0]), int(np.where(ys & ~infs)[0][0]),
        int(np.where(ys & infs)[0][0])]
fig, ax = plt.subplots(3, 4, figsize=(8, 6.2))
for r, j in enumerate(pick):
    q = sub[j]
    for c, (img, t) in enumerate([(Mdwi[:, j].reshape(N, N), "DWI observat"),
                                  (L[:, j].reshape(N, N), "L (rang redus)"),
                                  (S[:, j].reshape(N, N), "S (rar)"),
                                  (q["cancer_mask"].astype(float), "masca cancer reala")]):
        ax[r, c].imshow(img, cmap="gray" if c != 2 else "RdBu_r",
                        **({} if c != 2 else {"vmin": -0.5, "vmax": 0.5}))
        ax[r, c].axis("off")
        if r == 0:
            ax[r, c].set_title(t)
    ax[r, 0].text(-8, 32, ["benign+infl", "malign", "malign+infl"][r],
                  rotation=90, va="center", fontsize=8)
save("fig4_rpca.png")

fig, ax = plt.subplots(figsize=(5, 3))
ax.semilogy(info["err"])
ax.set_xlabel("iteratia IALM"); ax.set_ylabel(r"$\|M-L-S\|_F/\|M\|_F$")
ax.set_title("Convergenta Robust PCA (IALM)")
save("fig5_rpca_convergenta.png")

# ======================= E3: NMF vs SVD pe matricea pixeli x 10 canale RMN
from scipy.optimize import linear_sum_assignment  # noqa: E402
from src.phantom import EXT_CHANNELS  # noqa: E402
TISS = ["fond", "normal", "bph", "infl", "canc"]
cn, cs = {t: [] for t in TISS}, {t: [] for t in TISS}
for q in [q for q in cohort if q["malignant"] and q["inflamed"]][:25]:
    X = q["ext"].reshape(-1, len(EXT_CHANNELS))                    # 4096 x 10
    W, H, errs = nmf(X, 5, n_iter=1500)
    Us, ss, Vts = np.linalg.svd(X, full_matrices=False)
    for comp, absval, store in ((W, False, cn), (Us[:, :5], True, cs)):
        C = np.array([[corr(comp[:, j], q["frac"][t]) for j in range(5)]
                      for t in TISS])
        if absval:
            C = np.abs(C)
        ri, ci = linear_sum_assignment(-C)
        for a_, b_ in zip(ri, ci):
            store[TISS[a_]].append(C[a_, b_])
METRICS["E3"] = {"nmf_corr": {t: float(np.mean(cn[t])) for t in TISS},
                 "svd_corr": {t: float(np.mean(cs[t])) for t in TISS},
                 "nmf_mean": float(np.mean([np.mean(cn[t]) for t in TISS])),
                 "svd_mean": float(np.mean([np.mean(cs[t]) for t in TISS])),
                 "nmf_monotone": bool(np.all(np.diff(errs) <= 1e-9)),
                 "n_patients": len(cn["canc"])}
# figura pentru ultimul pacient: hartile W si semnaturile H
C = np.array([[corr(W[:, j], q["frac"][t]) for j in range(5)] for t in TISS])
ri, ci = linear_sum_assignment(-C)
order = ci[np.argsort(ri)]
fig, ax = plt.subplots(3, 5, figsize=(10, 6))
for k, t in enumerate(TISS):
    j = order[k]
    ax[0, k].imshow(q["frac"][t], cmap="viridis"); ax[0, k].set_title(f"fractia reala: {t}", fontsize=8)
    ax[1, k].imshow(W[:, j].reshape(N, N), cmap="viridis"); ax[1, k].set_title(f"NMF W (r={C[k, j]:.2f})", fontsize=8)
    Cs = np.abs([corr(Us[:, i], q["frac"][t]) for i in range(5)])
    i = int(np.argmax(Cs))
    ax[2, k].imshow(Us[:, i].reshape(N, N), cmap="RdBu_r"); ax[2, k].set_title(f"SVD u{i+1} (|r|={Cs[i]:.2f})", fontsize=8)
for a_ in ax.ravel():
    a_.axis("off")
save("fig6_nmf_vs_svd.png")
fig, ax = plt.subplots(figsize=(6, 3))
for k, t in enumerate(TISS):
    h = H[order[k]]
    ax.plot(h / h.max(), "o-", ms=3, label=t)
ax.set_xticks(range(len(EXT_CHANNELS))); ax.set_xticklabels(EXT_CHANNELS, rotation=45, fontsize=7)
ax.set_title("Semnaturile H invatate de NMF (normalizate)"); ax.legend(fontsize=7)
save("fig6b_nmf_semnaturi.png")

# ========================= E4: HOSVD pe tensorul x * y * secventa (denoising)
res_e4 = []
for q in cohort[:30]:
    T = np.stack([q["img"][s] for s in SEQUENCES], axis=2)           # 64x64x4
    Tc = np.stack([q["parts"][s]["clean"] for s in SEQUENCES], axis=2)
    row = {}
    for k in (4, 8, 12):
        G, Us_ = hosvd(T, ranks=(k, k, 3))
        Th = hosvd_reconstruct(G, Us_)
        params_t = G.size + sum(u.size for u in Us_)
        # SVD matricial pe fiecare secventa, cu acelasi rang k
        Tm = np.stack([svd_truncate(T[:, :, j], k)[0] for j in range(4)], 2)
        params_m = 4 * (k * (2 * N + 1))
        # SVD pe desfasurarea (pixeli x secvente) de rang 3
        X = unfold(T, 2).T
        Xm = svd_truncate(X, 3)[0].T.reshape(T.shape[2], N, N)
        Tu = np.moveaxis(Xm, 0, 2)
        row[k] = {"hosvd_err": float(np.linalg.norm(Th - Tc) / np.linalg.norm(Tc)),
                  "svd_err": float(np.linalg.norm(Tm - Tc) / np.linalg.norm(Tc)),
                  "unfold_err": float(np.linalg.norm(Tu - Tc) / np.linalg.norm(Tc)),
                  "noisy_err": float(np.linalg.norm(T - Tc) / np.linalg.norm(Tc)),
                  "params_hosvd": int(params_t), "params_svd": int(params_m)}
    res_e4.append(row)
METRICS["E4"] = {str(k): {m: float(np.mean([r[k][m] for r in res_e4]))
                          for m in res_e4[0][k]} for k in (4, 8, 12)}
# multiliniaritate: valorile singulare ale celor 3 desfasurari
T = np.stack([ex[3]["img"][s] for s in SEQUENCES], axis=2)
fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
for m, t in enumerate(["modul 1 (linii)", "modul 2 (coloane)", "modul 3 (secvente)"]):
    sv_m = np.linalg.svd(unfold(T, m), compute_uv=False)
    ax[m].semilogy(np.arange(1, len(sv_m) + 1), sv_m, "o-", ms=2)
    ax[m].set_title(t)
save("fig7_hosvd_spectre.png")

# ====================== E5: eigen-imagini + clasificare benign / malign
X = stack(cohort)                                   # 200 x 16384
rng = np.random.default_rng(1)
runs = {"NN": [], "centroid": [], "NN_pixeli": [], "DFFS": []}
aucs_dffs = []
spec_dffs_inf, spec_dffs_cln = [], []
sub_spec = {"benign_infl": [], "benign_curat": []}
for rep in range(20):
    idx = rng.permutation(len(cohort))
    ntr = int(0.7 * len(cohort))
    tr, te = idx[:ntr], idx[ntr:]
    model = EigenImages(var_kept=0.95).fit(X[tr], y[tr])
    pnn = model.predict_nn(X[te])
    pce = model.predict_centroid(X[te])
    runs["NN"].append(binary_metrics(y[te], pnn))
    runs["centroid"].append(binary_metrics(y[te], pce))
    # referinta: nearest neighbor direct pe pixeli (fara PCA)
    D = ((X[te][:, None, :] - X[tr][None]) ** 2).sum(-1)
    runs["NN_pixeli"].append(binary_metrics(y[te], y[tr][np.argmin(D, 1)]))
    # distanta fata de "spatiul benign" (distance from face space, Turk-Pentland):
    # PCA invatat DOAR pe cazurile benigne; o leziune focala nu poate fi
    # reprezentata in acest subspatiu -> eroare de reconstructie mare.
    #  Benignii de antrenare se impart: jumatate construiesc subspatiul,
    #  restul (+ malignii de antrenare) calibreaza pragul -> fara eroare in-sample.
    trb = tr[~y[tr]]
    fit_b = trb[: len(trb) // 2]
    cal = np.setdiff1d(tr, fit_b)
    mb_ = EigenImages(var_kept=0.95).fit(X[fit_b])
    eps_cal = mb_.distance_from_space(X[cal])
    eps_te = mb_.distance_from_space(X[te])
    t_ = best_threshold(eps_cal, y[cal])
    pd_ = eps_te >= t_
    runs["DFFS"].append(binary_metrics(y[te], pd_))
    aucs_dffs.append(auc(eps_te, y[te]))
    spec_dffs_inf.append(np.mean(~pd_[(~y[te]) & infl[te]]))
    spec_dffs_cln.append(np.mean(~pd_[(~y[te]) & ~infl[te]]))
    be = ~y[te]
    sub_spec["benign_infl"].append(np.mean(~pnn[be & infl[te]]))
    sub_spec["benign_curat"].append(np.mean(~pnn[be & ~infl[te]]))
METRICS["E5"] = {m: {k: float(np.mean([r[k] for r in runs[m]]))
                     for k in ("acc", "sens", "spec")} for m in runs}
METRICS["E5"]["k_components"] = int(model.k)
METRICS["E5"]["DFFS_auc"] = float(np.mean(aucs_dffs))
METRICS["E5"]["spec_benign_inflamed_DFFS"] = float(np.mean(spec_dffs_inf))
METRICS["E5"]["spec_benign_clean_DFFS"] = float(np.mean(spec_dffs_cln))
METRICS["E5"]["spec_benign_inflamed_NN"] = float(np.mean(sub_spec["benign_infl"]))
METRICS["E5"]["spec_benign_clean_NN"] = float(np.mean(sub_spec["benign_curat"]))
# verificare: z = Vk^T phi coincide cu solutia celor mai mici patrate Vk^+ phi
phi = X[te[:3]] - model.mu
METRICS["E5"]["proj_vs_pinv_diff"] = float(np.linalg.norm(
    phi @ model.Vk - (pinv_svd(model.Vk) @ phi.T).T))

full = EigenImages(var_kept=0.95).fit(X, y)
fig, ax = plt.subplots(2, 5, figsize=(10, 4.3))
ax[0, 0].imshow(full.mu[:4096].reshape(N, N), cmap="gray")
ax[0, 0].set_title("imaginea medie (T2)")
for j in range(4):
    ax[0, j + 1].imshow(full.Vk[:4096, j].reshape(N, N), cmap="RdBu_r")
    ax[0, j + 1].set_title(f"eigen-imaginea {j+1} (T2)")
ax[1, 0].imshow(full.mu[4096:8192].reshape(N, N), cmap="gray")
ax[1, 0].set_title("imaginea medie (DWI)")
for j in range(4):
    ax[1, j + 1].imshow(full.Vk[4096:8192, j].reshape(N, N), cmap="RdBu_r")
    ax[1, j + 1].set_title(f"eigen-imaginea {j+1} (DWI)")
for a in ax.ravel():
    a.axis("off")
save("fig8_eigenimagini.png")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(np.cumsum(full.explained)[:60], "o-", ms=2)
ax[0].axhline(0.95, ls="--", c="gray")
ax[0].set_xlabel("k"); ax[0].set_ylabel("varianta explicata cumulata")
ax[0].set_title(f"k = {full.k} componente pentru 95%")
Z = full.Z
for cls, col, lab in ((False, "tab:blue", "benign"), (True, "tab:red", "malign")):
    for inf, mk in ((False, "o"), (True, "^")):
        sel = (y == cls) & (infl == inf)
        ax[1].scatter(Z[sel, 0], Z[sel, 1], s=10, c=col, marker=mk,
                      label=f"{lab}{' + infl.' if inf else ''}")
ax[1].set_xlabel("z1"); ax[1].set_ylabel("z2")
ax[1].set_title("Proiectia pe primele 2 eigen-imagini")
ax[1].legend(fontsize=7)
save("fig9_varianta_proiectie.png")

# distributia distantei fata de subspatiul benign (model antrenat pe toti benignii)
mb_all = EigenImages(var_kept=0.95).fit(X[~y])
eps_all = mb_all.distance_from_space(X)
fig, ax = plt.subplots(figsize=(6, 3))
groups = [((~y) & (~infl), "benign"), ((~y) & infl, "benign + infl."),
          (y & (~infl), "malign"), (y & infl, "malign + infl.")]
ax.boxplot([eps_all[g] for g, _ in groups])
ax.set_xticks(range(1, 5)); ax.set_xticklabels([l for _, l in groups])
ax.set_ylabel(r"$\varepsilon=\|\phi-V_kV_k^T\phi\|$")
ax.set_title("Distanta fata de subspatiul benign (in-sample pentru benigni)")
save("fig10_dffs.png")

with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
    json.dump(METRICS, f, indent=2)
print(json.dumps(METRICS, indent=2))
