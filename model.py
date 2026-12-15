"""MobileFaceNets-style untuk vektor landmark (B, N, 3) + opsi atensi (none/se/ca).

Desain (JELASKAN DI NASKAH, Bagian 3.3): landmark disusun sebagai peta 1 x 3 x N
(kanal=1, tinggi H=3 untuk sumbu x/y/z, lebar W=N untuk indeks titik). Dengan
begitu Coordinate Attention memiliki dua sumbu nyata untuk di-pool: sumbu
koordinat (H) dan indeks titik (W). Stride hanya diterapkan pada W.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def out_len(n, stride):
    return (n + 2 * 1 - 3) // stride + 1  # kernel 3, padding 1


class CoordAtt(nn.Module):
    """Hou et al. (2021)."""
    def __init__(self, ch, reduction=8):
        super().__init__()
        mip = max(8, ch // reduction)
        self.conv1 = nn.Conv2d(ch, mip, 1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, ch, 1)
        self.conv_w = nn.Conv2d(mip, ch, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                      # (n,c,h,1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (n,c,w,1)
        y = torch.cat([x_h, x_w], dim=2)                       # (n,c,h+w,1)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                          # (n,mip,1,w)
        a_h = torch.sigmoid(self.conv_h(y_h))                  # (n,c,h,1)
        a_w = torch.sigmoid(self.conv_w(y_w))                  # (n,c,1,w)
        return x * a_h * a_w


class SE(nn.Module):
    """Hu et al. (2018)."""
    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class Block(nn.Module):
    """Inverted residual; atensi diletakkan antara depthwise dan proyeksi 1x1."""
    def __init__(self, cin, cout, stride, t, attn):
        super().__init__()
        hid = cin * t
        self.expand = nn.Sequential(nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.PReLU(hid))
        self.dw = nn.Sequential(nn.Conv2d(hid, hid, 3, stride=stride, padding=1, groups=hid, bias=False),
                                nn.BatchNorm2d(hid), nn.PReLU(hid))
        self.attn = {'ca': CoordAtt, 'se': SE}.get(attn, None)
        self.attn = self.attn(hid) if self.attn is not None else nn.Identity()
        self.proj = nn.Sequential(nn.Conv2d(hid, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.use_res = tuple(stride) == (1, 1) and cin == cout

    def forward(self, x):
        y = self.proj(self.attn(self.dw(self.expand(x))))
        return x + y if self.use_res else y


class LandmarkFaceNet(nn.Module):
    def __init__(self, n_points=148, emb_dim=512, attn='ca', cfg=None, c0=24):
        super().__init__()
        cfg = cfg or [(2, 32, 2, 2), (2, 48, 3, 2), (2, 64, 3, 2)]  # (t, c, n, stride_W)
        self.stem = nn.Sequential(nn.Conv2d(1, c0, 3, padding=1, bias=False), nn.BatchNorm2d(c0), nn.PReLU(c0))
        layers, cin, w = [], c0, n_points
        for t, c, n, s in cfg:
            for i in range(n):
                st = s if i == 0 else 1
                layers.append(Block(cin, c, (1, st), t, attn))
                cin = c
                if st == 2:
                    w = out_len(w, 2)
        self.features = nn.Sequential(*layers)
        self.head_conv = nn.Sequential(nn.Conv2d(cin, 128, 1, bias=False), nn.BatchNorm2d(128), nn.PReLU(128))
        self.gdconv = nn.Sequential(nn.Conv2d(128, 128, kernel_size=(3, w), groups=128, bias=False), nn.BatchNorm2d(128))
        self.fc = nn.Linear(128, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)

    def forward(self, x):                      # x: (B, N, 3)
        x = x.permute(0, 2, 1).unsqueeze(1)    # (B, 1, 3, N)
        x = self.features(self.stem(x))
        x = self.gdconv(self.head_conv(x)).flatten(1)
        return self.bn(self.fc(x))


class ArcMargin(nn.Module):
    def __init__(self, emb, ncls, s=64.0, m=0.5):
        super().__init__()
        import math
        self.s = s
        self.weight = nn.Parameter(torch.empty(ncls, emb))
        nn.init.xavier_uniform_(self.weight)
        self.set_margin(m)

    def set_margin(self, m):
        import math
        self.m = m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th, self.mm = math.cos(math.pi - m), math.sin(math.pi - m) * m

    def forward(self, e, y):
        cos = F.linear(F.normalize(e), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1.0 - cos * cos)
        phi = cos * self.cos_m - sin * self.sin_m           # cos(theta + m)
        phi = torch.where(cos > self.th, phi, cos - self.mm)
        oh = F.one_hot(y, cos.shape[1]).bool()
        return self.s * torch.where(oh, phi, cos)


class CosMargin(nn.Module):
    def __init__(self, emb, ncls, s=64.0, m=0.35):
        super().__init__()
        self.s, self.m = s, m
        self.weight = nn.Parameter(torch.empty(ncls, emb))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, e, y):
        cos = F.linear(F.normalize(e), F.normalize(self.weight))
        oh = F.one_hot(y, cos.shape[1]).bool()
        return self.s * torch.where(oh, cos - self.m, cos)


def make_head(kind, emb, ncls, s=64.0, m=None):
    if kind == 'arcface':
        return ArcMargin(emb, ncls, s, 0.5 if m is None else m)
    if kind == 'cosface':
        return CosMargin(emb, ncls, s, 0.35 if m is None else m)
    if kind == 'softmax':
        lin = nn.Linear(emb, ncls)
        class _H(nn.Module):
            def __init__(self):
                super().__init__(); self.lin = lin
            def forward(self, e, y):
                return self.lin(e)
        return _H()
    raise ValueError(kind)
