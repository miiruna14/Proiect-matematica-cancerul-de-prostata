# Separarea inflamației de leziunile prostatice suspecte prin descompuneri de rang redus

Proiect la **Algebră liniară** (ASE – CSIE), pornind de la tema de cercetare din
Cursul 9 (pseudoinversa Moore–Penrose, PCA, Eckart–Young–Mirsky, Eigenfaces).

Ideea: algoritmul **Eigenfaces** (Turk & Pentland, 1991) învață un subspațiu de
„imagini tipice” cu SVD. Îl aplicăm pe imagini RMN de prostată și îl comparăm cu
metode mai potrivite pentru leziuni mici și localizate: **RPCA** (rang redus + rar),
**NMF** și **HOSVD** (tensori). Modelul de lucru este `A = I + H + E`
(inflamație + țesut/leziune + zgomot).

> Atenție: datele sunt **fantome sintetice** (simulări), nu pacienți reali.
> Rezultatele arată comportamentul matematic al metodelor și NU sunt un instrument
> de diagnostic.

Lucrarea (partea teoretică și rezultatele): [`docs/Proiect_Algebra.pdf`](docs/Proiect_Algebra.pdf).

## Structura

```
docs/
  Proiect_Algebra.pdf  lucrarea: teoria, metodologia și rezultatele
src/
  phantom.py        generator de fantome RMN multiparametrice (T2, DWI, ADC, DCE + 10 canale)
  linalg_tools.py   SVD trunchiat, pseudoinversă, SVT, soft-threshold, RPCA (IALM), NMF, HOSVD
  eigenimages.py    clasa EigenImages (eigenfaces), distanța față de subspațiu, metrici
experiments/
  run_all.py        experimentele E0–E5, salvează figurile și results/metrics.json
  run_on_folder.py  aceleași metode pe un folder cu imagini reale (benign/ și malign/)
tests/
  test_linalg.py    verifică numeric teoremele din PDF (Penrose, Eckart–Young, prox, NMF, HOSVD, RPCA)
results/
  figures/          figurile folosite în PDF
  metrics.json      toate valorile numerice raportate
```

## Rulare

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python experiments/run_all.py        # ~30-60 s, generează results/
python tests/test_linalg.py          # sau: python -m pytest -q
```

## Experimente

| | Ce verifică | Rezultat principal |
|---|---|---|
| E0 | condițiile Penrose pentru A⁺ = VΣ⁺Uᵀ | reziduuri ~1e-15 |
| E1 | SVD pe o imagine; ce energie din I, H, E prind primele k moduri | niciun mod nu e exclusiv „inflamație” sau „cancer” |
| E2 | RPCA pe matricea pixeli × pacienți (DWI) | S izolează leziunea: AUC 1.0, corr(S, cancer) ≈ 0.93, corr(S, inflamație) ≈ 0.12 |
| E3 | NMF vs SVD pe matricea pixeli × 10 canale | NMF dă hărți nenegative interpretabile, dar nu e unic |
| E4 | HOSVD vs SVD pe fiecare secvență | HOSVD reduce zgomotul mai bine cu ~3× mai puțini parametri |
| E5 | eigen-imagini (eigenfaces) pentru benign / malign | clasificarea globală e slabă; „distanța față de subspațiul benign” e mult mai bună |

## Bibliografie

- M. Turk, A. Pentland, *Eigenfaces for Recognition*, J. Cognitive Neuroscience, 1991.
- E. Candès, X. Li, Y. Ma, J. Wright, *Robust Principal Component Analysis?*, J. ACM, 2011.
- Z. Lin, M. Chen, Y. Ma, *The Augmented Lagrange Multiplier Method for Exact Recovery of Corrupted Low-Rank Matrices*, 2010.
- D. Lee, H. S. Seung, *Algorithms for Non-negative Matrix Factorization*, NIPS 2001.
- L. De Lathauwer, B. De Moor, J. Vandewalle, *A Multilinear Singular Value Decomposition*, SIAM J. Matrix Anal. Appl., 2000.
- C. Eckart, G. Young, *The approximation of one matrix by another of lower rank*, Psychometrika, 1936.
- D.-P. Covei, *Algebră liniară pentru IA – Curs 9*, ASE București.
