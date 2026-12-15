import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from model import LandmarkFaceNet, make_head
from metrics import evaluate_embeddings


def embed(model, X, dev, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def set_margin(head, m):
    if hasattr(head, 'set_margin'):
        head.set_margin(m)      # ArcFace
    elif hasattr(head, 'm'):
        head.m = m              # CosFace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True); ap.add_argument('--test', required=True)
    ap.add_argument('--attn', default='ca', choices=['none', 'se', 'ca'])
    ap.add_argument('--loss', default='arcface', choices=['softmax', 'cosface', 'arcface'])
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--s', type=float, default=64.0); ap.add_argument('--m', type=float, default=None)
    ap.add_argument('--warmup-epochs', type=int, default=0, help='margin naik linear dari ~0 ke target selama N epoch pertama')
    ap.add_argument('--jitter', type=float, default=0.0, help='std noise Gaussian pada koordinat ternormalisasi (augmentasi)')
    ap.add_argument('--val-frac', type=float, default=0.0, help='fraksi IDENTITAS data latih yang disisihkan sebagai validasi (untuk tuning)')
    ap.add_argument('--no-test', action='store_true', help='jangan evaluasi pada data uji (gunakan saat tuning)')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='results')
    ap.add_argument('--n-pairs', type=int, default=3000)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    tr = np.load(a.train, allow_pickle=True); te = np.load(a.test, allow_pickle=True)
    Xall = tr['X'].astype(np.float32); yall = tr['y']
    Xte = te['X'].astype(np.float32); yte = te['y']
    assert not (set(np.unique(yall).tolist()) & set(np.unique(yte).tolist())), 'identitas latih/uji tumpang tindih!'

    # set validasi: identitas dipisah dari data latih; seed TETAP agar semua konfigurasi memakai validasi yang sama
    Xval = yval = None
    if a.val_frac > 0:
        ids = np.unique(yall)
        rng = np.random.default_rng(1234)
        rng.shuffle(ids)
        val_ids = set(ids[:max(1, int(len(ids) * a.val_frac))].tolist())
        mv = np.array([v in val_ids for v in yall])
        Xval, yval = Xall[mv], yall[mv]
        Xtr, ytr_raw = Xall[~mv], yall[~mv]
    else:
        Xtr, ytr_raw = Xall, yall
    classes, ytr = np.unique(ytr_raw, return_inverse=True)

    model = LandmarkFaceNet(n_points=Xtr.shape[1], attn=a.attn).to(dev)
    head = make_head(a.loss, 512, len(classes), a.s, a.m).to(dev)
    target_m = getattr(head, 'm', None)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr).long()

    t0 = time.time(); last = None
    for ep in range(a.epochs):
        if target_m is not None and a.warmup_epochs > 0:
            set_margin(head, target_m * min(1.0, (ep + 1) / a.warmup_epochs))
        model.train(); head.train()
        perm = torch.randperm(len(Xt)); tot = 0.0; nb = 0
        for i in range(0, len(Xt), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            xb = Xt[idx].to(dev); yb = yt[idx].to(dev)
            if a.jitter > 0:
                xb = xb + a.jitter * torch.randn_like(xb)
            loss = F.cross_entropy(head(model(xb), yb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step(); last = tot / max(nb, 1)
        if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == a.epochs:
            msg = 'epoch %d/%d loss %.4f' % (ep + 1, a.epochs, last)
            if Xval is not None:
                v = evaluate_embeddings(embed(model, Xval, dev), yval, seed=a.seed, n_pairs=1500)
                msg += ' | val acc %.3f eer %.3f' % (v['pairs_acc_mean'], v['pairs_eer'])
            print(msg, flush=True)
    train_sec = time.time() - t0
    if target_m is not None:
        set_margin(head, target_m)

    res = {}
    if Xval is not None:
        v = evaluate_embeddings(embed(model, Xval, dev), yval, seed=a.seed, n_pairs=a.n_pairs)
        res.update({'val_' + k: val for k, val in v.items()})
    if not a.no_test:
        res.update(evaluate_embeddings(embed(model, Xte, dev), yte, seed=a.seed, n_pairs=a.n_pairs))
    res.update(dict(loss=a.loss, attn=a.attn, seed=a.seed, epochs=a.epochs, bs=a.bs, lr=a.lr, wd=a.wd,
                    s=a.s, m=a.m, warmup_epochs=a.warmup_epochs, jitter=a.jitter, val_frac=a.val_frac,
                    n_train=int(len(Xtr)), n_train_ids=int(len(classes)),
                    n_val=int(len(Xval)) if Xval is not None else 0,
                    n_test=int(len(Xte)), n_test_ids=int(len(np.unique(yte))), final_train_loss=last,
                    train_seconds=train_sec, device=dev, n_points=int(Xtr.shape[1]), test_evaluated=(not a.no_test)))
    os.makedirs(a.out, exist_ok=True); os.makedirs('ckpt', exist_ok=True)
    name = '%s_%s_seed%d' % (a.loss, a.attn, a.seed)
    torch.save(model.state_dict(), 'ckpt/%s.pt' % name)
    json.dump(res, open(os.path.join(a.out, name + '.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
