# Date

Proiectul NU include imagini medicale reale (licente + date personale).
Experimentele principale folosesc fantome sintetice generate de `src/phantom.py`
(adevarul de baza este cunoscut, deci metodele pot fi evaluate exact).

Pentru date reale (de ex. PI-CAI – https://pi-cai.grand-challenge.org/ sau
PROSTATEx din The Cancer Imaging Archive) exportati felii 2D si puneti-le astfel:

```
data/real/benign/*.png  (sau *.npy)
data/real/malign/*.png
```

apoi rulati `python experiments/run_on_folder.py data/real`.
