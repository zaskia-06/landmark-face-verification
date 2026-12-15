"""Pisahkan data berdasarkan IDENTITAS (tanpa tumpang tindih) -> train.npz / test.npz."""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--landmarks', required=True); ap.add_argument('--out', default='data')
ap.add_argument('--train-frac', type=float, default=0.8); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
d = np.load(a.landmarks, allow_pickle=True)
X, y = d['X'], d['y']
ids = np.unique(y)
rng = np.random.default_rng(a.seed)
rng.shuffle(ids)
k = int(len(ids) * a.train_frac)
tr_ids, te_ids = set(ids[:k].tolist()), set(ids[k:].tolist())
assert not (tr_ids & te_ids)
mtr = np.array([v in tr_ids for v in y]); mte = ~mtr
os.makedirs(a.out, exist_ok=True)
np.savez(os.path.join(a.out, 'train.npz'), X=X[mtr], y=y[mtr])
np.savez(os.path.join(a.out, 'test.npz'), X=X[mte], y=y[mte])
print('train: %d sampel / %d identitas | test: %d sampel / %d identitas' % (mtr.sum(), len(tr_ids), mte.sum(), len(te_ids)))
