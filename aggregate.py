"""Gabungkan results/*.json menjadi tabel rata-rata +- simpangan baku per konfigurasi."""
import glob, json, sys, collections
import numpy as np

folder = sys.argv[1] if len(sys.argv) > 1 else 'results'
groups = collections.defaultdict(list)
for f in sorted(glob.glob(folder + '/*.json')):
    r = json.load(open(f))
    if 'loss' in r and 'pairs_acc_mean' in r:
        groups[(r['loss'], r['attn'])].append(r)
cols = [('pairs_acc_mean', 'Akurasi verifikasi (10-fold)'), ('pairs_eer', 'EER'), ('rank1', 'Rank-1'),
        ('theta_intra', 'theta_intra (deg)'), ('theta_inter', 'theta_inter (deg)')]


def fmt(vals, pct):
    v = [x for x in vals if x is not None]
    if not v:
        return 'n/a'
    v = np.array(v) * (100 if pct else 1)
    return '%.2f +- %.2f' % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


lines = ['| Loss | Atensi | n seed | ' + ' | '.join(c[1] for c in cols) + ' |', '|' + '---|' * (3 + len(cols))]
for (loss, attn), rs in sorted(groups.items()):
    cells = [fmt([r[k] for r in rs], k in ('pairs_acc_mean', 'pairs_eer', 'rank1')) for k, _ in cols]
    lines.append('| %s | %s | %d | %s |' % (loss, attn, len(rs), ' | '.join(cells)))
out = '\n'.join(lines)
print(out)
open(folder + '/summary.md', 'w').write(out + '\n')
