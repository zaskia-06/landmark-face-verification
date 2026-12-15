"""Uji logika non-torch dengan data SINTETIS. Hasilnya hanya untuk memastikan kode benar, bukan hasil penelitian."""
import numpy as np
from metrics import *
from features import normalize

rng = np.random.default_rng(0)
# 1) kluster terpisah baik -> EER ~ 0, akurasi ~ 1
d, ncls, per = 32, 40, 12
centers = rng.normal(size=(ncls, d)) * 5
emb = np.concatenate([c + rng.normal(size=(per, d)) * 0.3 for c in centers]); lab = np.repeat(np.arange(ncls), per)
r = evaluate_embeddings(emb, lab, seed=0, n_pairs=2000)
assert r['pairs_acc_mean'] > 0.99 and r['pairs_eer'] < 0.01 and r['rank1'] > 0.99, r
assert r['theta_intra'] < r['theta_inter'], r
# 2) embedding acak -> ~ chance
rnd = rng.normal(size=(ncls * per, d))
r2 = evaluate_embeddings(rnd, lab, seed=0, n_pairs=2000)
assert 0.45 < r2['pairs_acc_mean'] < 0.58 and 0.4 < r2['pairs_eer'] < 0.6, r2
# 3) TAR@FAR=1e-6 harus None bila impostor terlalu sedikit
assert r['tar@far=1e-06'] is None and r['tar@far=0.01'] is not None
# 4) normalisasi: invarian terhadap translasi dan skala
lm = rng.normal(size=(468, 3)) * 10 + 100
idx = list(range(0, 148))
a = normalize(lm, idx); b = normalize(lm * 3.0 + 7.0, idx)
assert np.allclose(a, b, atol=1e-5) and a.shape == (148, 3)
# 5) titik hidung (indeks 1) menjadi nol bila ikut terpilih
assert np.allclose(normalize(lm, [1, 5])[0], 0, atol=1e-6)
# 6) helper panjang W model
def out_len(n, s): return (n + 2 - 3) // s + 1
w = 148
for _ in range(3): w = out_len(w, 2)
assert w == 19, w
print('semua uji numpy lulus:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('pairs_acc_mean', 'pairs_eer', 'rank1', 'theta_intra', 'theta_inter')})
