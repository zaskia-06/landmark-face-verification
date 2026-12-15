"""Metrik evaluasi (numpy + scikit-learn saja, tanpa torch)."""
import numpy as np
from sklearn.metrics import roc_curve


def l2norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def make_pairs(labels, n_pairs, rng):
    """Pasangan genuine/impostor acak. Mengembalikan (idx_a, idx_b, same)."""
    labels = np.asarray(labels)
    by_id = {}
    for i, l in enumerate(labels):
        by_id.setdefault(l, []).append(i)
    multi = [v for v in by_id.values() if len(v) >= 2]
    if not multi:
        raise ValueError('Tidak ada identitas dengan >=2 sampel')
    a, b = [], []
    for _ in range(n_pairs):
        v = multi[rng.integers(len(multi))]
        i, j = rng.choice(len(v), 2, replace=False)
        a.append(v[i]); b.append(v[j])
    ia, ib = [], []
    n = len(labels)
    while len(ia) < n_pairs:
        i, j = rng.integers(n), rng.integers(n)
        if labels[i] != labels[j]:
            ia.append(i); ib.append(j)
    idx_a = np.array(a + ia); idx_b = np.array(b + ib)
    same = np.array([True] * n_pairs + [False] * n_pairs)
    return idx_a, idx_b, same


def best_threshold(s, same):
    """Ambang yang memaksimalkan akurasi (prediksi 'sama' bila skor >= ambang)."""
    order = np.argsort(s)
    s = s[order]; same = same[order]
    neg_below = np.concatenate([[0], np.cumsum(~same)])
    pos_above = same.sum() - np.concatenate([[0], np.cumsum(same)])
    acc = (neg_below + pos_above) / len(s)
    i = int(acc.argmax())
    if i == 0:
        thr = s[0] - 1e-6
    elif i == len(s):
        thr = s[-1] + 1e-6
    else:
        thr = (s[i - 1] + s[i]) / 2
    return thr, float(acc[i])


def kfold_accuracy(scores, same, folds=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(scores))
    parts = np.array_split(idx, folds)
    accs = []
    for k in range(folds):
        te = parts[k]
        tr = np.concatenate([parts[j] for j in range(folds) if j != k])
        thr, _ = best_threshold(scores[tr], same[tr])
        pred = scores[te] >= thr
        accs.append(float((pred == same[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def eer(scores, same):
    fpr, tpr, _ = roc_curve(same.astype(int), scores)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def tar_at_far(gen, imp, far):
    """TAR pada FAR tertentu. None bila jumlah impostor terlalu sedikit
    (butuh >= 10/FAR pasangan agar estimasi bermakna)."""
    if len(imp) * far < 10:
        return None
    thr = np.quantile(imp, 1 - far)
    return float((gen >= thr).mean())


def all_pairs(emb_n, labels):
    S = emb_n @ emb_n.T
    iu = np.triu_indices(len(labels), 1)
    sc = S[iu]
    same = (labels[iu[0]] == labels[iu[1]])
    return sc[same], sc[~same]


def rank1(emb_n, labels):
    """Identifikasi closed-set: galeri = 1 sampel pertama tiap identitas
    (hanya identitas dengan >=2 sampel); probe = sisanya."""
    first = {}
    for i, l in enumerate(labels):
        if l not in first:
            first[l] = i
    cnt = {l: int((labels == l).sum()) for l in first}
    g_ids = [l for l in first if cnt[l] >= 2]
    g_idx = np.array([first[l] for l in g_ids])
    g_set = set(g_idx.tolist())
    probes = np.array([i for i in range(len(labels)) if i not in g_set and labels[i] in set(g_ids)])
    if len(probes) == 0:
        return None
    sim = emb_n[probes] @ emb_n[g_idx].T
    pred = np.array(g_ids)[sim.argmax(1)]
    return float((pred == labels[probes]).mean())


def angles(emb_n, labels, max_classes=2000, seed=0):
    """theta_intra: rerata sudut (derajat) sampel terhadap pusat kelasnya.
    theta_inter: rerata sudut antar pusat kelas berbeda.
    Definisikan ini di naskah, karena naskah awal tidak mendefinisikannya."""
    ids = np.unique(labels)
    rng = np.random.default_rng(seed)
    if len(ids) > max_classes:
        ids = rng.choice(ids, max_classes, replace=False)
    centers, intra = [], []
    for l in ids:
        e = emb_n[labels == l]
        c = e.mean(0); c = c / max(np.linalg.norm(c), 1e-12)
        centers.append(c)
        intra.extend(np.degrees(np.arccos(np.clip(e @ c, -1, 1))).tolist())
    C = np.array(centers)
    A = np.degrees(np.arccos(np.clip(C @ C.T, -1, 1)))
    iu = np.triu_indices(len(C), 1)
    return float(np.mean(intra)), float(A[iu].mean())


def evaluate_embeddings(emb, labels, seed=0, n_pairs=3000, folds=10, max_samples=3000):
    emb = np.asarray(emb, dtype=np.float64)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    en = l2norm(emb)
    out = {}
    ia, ib, same = make_pairs(labels, n_pairs, rng)
    sc = (en[ia] * en[ib]).sum(1)
    out['pairs_acc_mean'], out['pairs_acc_std'] = kfold_accuracy(sc, same, folds, seed)
    out['pairs_eer'] = eer(sc, same)
    # all-pairs (disubsampel agar muat memori)
    if len(labels) > max_samples:
        sub = rng.choice(len(labels), max_samples, replace=False)
    else:
        sub = np.arange(len(labels))
    gen, imp = all_pairs(en[sub], labels[sub])
    out['allpairs_eer'] = eer(np.concatenate([gen, imp]), np.concatenate([np.ones(len(gen), bool), np.zeros(len(imp), bool)]))
    out['n_genuine_allpairs'] = int(len(gen)); out['n_impostor_allpairs'] = int(len(imp))
    for far in (1e-2, 1e-3, 1e-4, 1e-6):
        out['tar@far=%g' % far] = tar_at_far(gen, imp, far)
    out['rank1'] = rank1(en, labels)
    out['theta_intra'], out['theta_inter'] = angles(en, labels, seed=seed)
    return out
