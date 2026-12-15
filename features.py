"""Seleksi dan normalisasi landmark (sesuai Bagian 3.2 naskah).

Normalisasi: translasi terhadap ujung hidung (indeks 1 MediaPipe) lalu pembagian
dengan IPD. IPD di sini = jarak Euclidean 3D antara dua pusat mata, dengan pusat
mata = rata-rata dua sudut mata (indeks 33,133 dan 362,263). Tulis definisi ini
di naskah. Rotasi kepala TIDAK dikoreksi.
"""
import numpy as np

NOSE_TIP = 1
EYE_A = (33, 133)
EYE_B = (362, 263)


def eye_centers(lm):
    return lm[list(EYE_A)].mean(axis=0), lm[list(EYE_B)].mean(axis=0)


def normalize(lm468, indices):
    """lm468: (>=468, 3) koordinat mentah; indices: daftar indeks titik terpilih.
    Mengembalikan (len(indices), 3) float32."""
    lm468 = np.asarray(lm468, dtype=np.float64)
    a, b = eye_centers(lm468)
    ipd = np.linalg.norm(a - b)
    if ipd < 1e-6:
        raise ValueError('IPD terlalu kecil')
    sel = lm468[np.asarray(indices, dtype=int)]
    return ((sel - lm468[NOSE_TIP]) / ipd).astype(np.float32)
