"""
Generator de fantome RMN multiparametrice ale prostatei (date sintetice).

Fiecare "pacient" este o sectiune axiala 64x64 observata in 4 secvente
(T2, DWI, ADC, DCE). Imaginea observata respecta modelul aditiv din curs (amestec liniar de tesuturi):

    A_s = Anatomie_s + H_s + I_s + E_s ,   s in {T2, DWI, ADC, DCE},
    A_s(pixel) = sum_t f_t(pixel) * semnatura_t(s) + zgomot

unde
    H = hiperplazie benigna (BPH) + eventual leziune maligna (cancer),
    I = proces inflamator (prostatita),
    E = zgomot de achizitie.

Toate componentele "adevarate" (ground truth) sunt returnate separat, astfel
incat metodele de separare (SVD, Robust PCA, NMF, HOSVD) sa poata fi evaluate
cantitativ. Datele NU sunt imagini clinice reale; contrastele sunt alese
calitativ conform descrierilor radiologice uzuale (PI-RADS):
cancerul are T2 scazut, DWI crescut, ADC foarte scazut, priza de contrast
DCE precoce si focala; inflamatia are semnal asemanator, dar mai slab si difuz.
"""
import numpy as np

SEQUENCES = ("T2", "DWI", "ADC", "DCE")

# Model de amestec liniar: fiecare pixel contine fractiuni de tesut f_t >= 0,
# iar fiecare tip de tesut are o "semnatura" nenegativa in cele 4 secvente.
#              T2    DWI   ADC   DCE
SIGNATURE = {
    "fond":   (0.25, 0.05, 0.10, 0.05),   # tesut periprostatic / fond
    "normal": (1.00, 0.30, 0.90, 0.35),   # glanda normala
    "bph":    (1.20, 0.40, 0.80, 0.50),   # hiperplazie benigna
    "infl":   (0.65, 0.60, 0.65, 0.70),   # inflamatie (prostatita)
    "canc":   (0.45, 1.05, 0.30, 1.00),   # cancer
}

# Semnaturi extinse (10 canale) pentru factorizarea nenegativa:
# T2, ADC, DWI b=800, DWI b=1400 si 6 momente ale curbei DCE (wash-in / wash-out).
EXT_CHANNELS = ("T2", "ADC", "DWI800", "DWI1400",
                "DCE1", "DCE2", "DCE3", "DCE4", "DCE5", "DCE6")
EXT_SIGNATURE = {
    #          T2    ADC   b800  b1400 ---------------- DCE(t) ----------------
    "fond":   (0.25, 0.10, 0.05, 0.03, 0.02, 0.04, 0.05, 0.06, 0.06, 0.06),
    "normal": (1.00, 0.90, 0.30, 0.18, 0.05, 0.12, 0.22, 0.30, 0.35, 0.38),
    "bph":    (1.20, 0.80, 0.40, 0.25, 0.08, 0.25, 0.40, 0.48, 0.50, 0.50),
    "infl":   (0.65, 0.65, 0.60, 0.40, 0.20, 0.55, 0.70, 0.72, 0.72, 0.72),
    "canc":   (0.45, 0.30, 1.05, 0.95, 0.35, 0.95, 1.00, 0.85, 0.70, 0.60),
}

N = 64


def _grid(n=N):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    return y, x


def _soft_ellipse(cy, cx, ry, rx, sharp=1.5, n=N):
    y, x = _grid(n)
    r = np.sqrt(((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2)
    return 1.0 / (1.0 + np.exp((r - 1.0) * rx / sharp))


def _gauss(cy, cx, s, n=N):
    y, x = _grid(n)
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s))


def make_patient(rng, malignant, inflamed, noise=0.04, n=N):
    """Genereaza un pacient. Returneaza dict cu imagini si componente."""
    sc = rng.uniform(0.9, 1.1)
    cy, cx = 34 + rng.uniform(-2, 2), 32 + rng.uniform(-2, 2)
    gland = _soft_ellipse(cy, cx, 17 * sc, 22 * sc)
    tz = _soft_ellipse(cy - 4, cx, 9 * sc, 12 * sc)
    pz = np.clip(gland - tz, 0, 1)

    # hiperplazie benigna: noduli in zona de tranzitie
    bph = np.zeros((n, n))
    for _ in range(rng.integers(2, 6)):
        ny = cy - 4 + rng.uniform(-6, 6) * sc
        nx = cx + rng.uniform(-9, 9) * sc
        bph += rng.uniform(0.4, 0.9) * _gauss(ny, nx, rng.uniform(2.5, 5))
    bph = np.clip(bph, 0, 1) * tz

    # inflamatie: proces difuz, intins, in zona periferica
    infl = np.zeros((n, n))
    if inflamed:
        ang = rng.uniform(0, np.pi)
        iy, ix = cy + 10 * sc * np.sin(ang), cx + 15 * sc * np.cos(ang)
        infl = rng.uniform(0.6, 0.95) * _gauss(iy, ix, rng.uniform(4, 9)) * pz

    # cancer: leziune focala, bine delimitata
    canc = np.zeros((n, n))
    mask = np.zeros((n, n), bool)
    if malignant:
        for _ in range(100):
            if rng.random() < 0.7:  # zona periferica (70% din cazuri)
                ang = rng.uniform(0, np.pi)
                ly, lx = cy + 11 * sc * np.sin(ang), cx + 16 * sc * np.cos(ang)
            else:
                ly, lx = cy - 4 + rng.uniform(-5, 5), cx + rng.uniform(-8, 8)
            if gland[int(ly), int(lx)] > 0.8:
                break
        r = rng.uniform(2.0, 4.5)
        canc = rng.uniform(0.45, 0.95) * _soft_ellipse(ly, lx, r, r, sharp=0.6)
        mask = canc > 0.35 * canc.max()

    # fractiunile de tesut (suma = 1 in fiecare pixel)
    f_canc = canc * gland
    f_infl = np.clip(infl, 0, 1) * (gland - f_canc)
    f_bph = np.clip(bph, 0, 1) * (gland - f_canc - f_infl)
    f_norm = np.clip(gland - f_canc - f_infl - f_bph, 0, None)
    f_fond = 1.0 - gland
    frac = {"fond": f_fond, "normal": f_norm, "bph": f_bph,
            "infl": f_infl, "canc": f_canc}

    img, parts = {}, {}
    for j, s in enumerate(SEQUENCES):
        sig = {t: SIGNATURE[t][j] for t in SIGNATURE}
        anat = sig["fond"] * f_fond + sig["normal"] * f_norm
        B = sig["bph"] * f_bph
        C = sig["canc"] * f_canc
        I = sig["infl"] * f_infl
        E = noise * rng.standard_normal((n, n))
        img[s] = np.clip(anat + B + C + I + E, 0, None)
        # modelul din curs: A = I + H + E, cu H = BPH sau cancer (+ anatomie)
        parts[s] = {"anat": anat, "BPH": B, "C": C, "I": I, "E": E,
                    "H": anat + B + C, "clean": anat + B + C + I}
    ext = np.stack([sum(EXT_SIGNATURE[t][j] * frac[t] for t in frac)
                    + noise * rng.standard_normal((n, n))
                    for j in range(len(EXT_CHANNELS))], axis=-1)
    ext = np.clip(ext, 0, None)
    return {"img": img, "parts": parts, "frac": frac, "ext": ext,
            "cancer_mask": mask, "malignant": bool(malignant),
            "inflamed": bool(inflamed)}


def make_cohort(n_patients=200, seed=0, noise=0.04):
    """Cohorta echilibrata: 4 grupuri (benign/malign) x (cu/fara inflamatie)."""
    rng = np.random.default_rng(seed)
    pts = []
    for i in range(n_patients):
        malignant = i % 2 == 1
        inflamed = (i // 2) % 2 == 1
        pts.append(make_patient(rng, malignant, inflamed, noise))
    order = rng.permutation(n_patients)
    return [pts[i] for i in order]


def stack(pts, seqs=SEQUENCES):
    """Matricea datelor X: o linie = un pacient (secventele vectorizate)."""
    return np.array([np.concatenate([p["img"][s].ravel() for s in seqs])
                     for p in pts])
