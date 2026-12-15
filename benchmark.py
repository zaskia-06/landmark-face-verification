"""Parameter, ukuran model, MACs, dan latensi. PERHATIAN: latensi di laptop/PC BUKAN latensi smartphone."""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from model import LandmarkFaceNet


def count_macs(model, n_points):
    macs = [0]; hooks = []
    def conv(m, i, o):
        macs[0] += (o.numel() // o.shape[0]) * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def lin(m, i, o):
        macs[0] += m.in_features * m.out_features
    for m in model.modules():
        if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(conv))
        if isinstance(m, nn.Linear): hooks.append(m.register_forward_hook(lin))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, n_points, 3))
    for h in hooks: h.remove()
    return macs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attn', default='ca'); ap.add_argument('--n-points', type=int, default=148)
    ap.add_argument('--ckpt', default=None); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=50); ap.add_argument('--runs', type=int, default=500)
    ap.add_argument('--onnx', default='landmark_model.onnx')
    a = ap.parse_args()
    model = LandmarkFaceNet(n_points=a.n_points, attn=a.attn)
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    model.eval(); torch.set_num_threads(a.threads)
    params = sum(p.numel() for p in model.parameters())
    print('Parameter: %d (%.3f M)' % (params, params / 1e6))
    print('Ukuran fp32 (perkiraan): %.3f MB' % (params * 4 / 1e6))
    print('MACs (M-Adds): %.3f M' % (count_macs(model, a.n_points) / 1e6))
    x = torch.randn(1, a.n_points, 3)
    with torch.no_grad():
        for _ in range(a.warmup): model(x)
        t = []
        for _ in range(a.runs):
            s = time.perf_counter(); model(x); t.append((time.perf_counter() - s) * 1e3)
    print('Latensi PyTorch CPU (%d thread, bukan smartphone): %.3f +- %.3f ms (median %.3f)' % (a.threads, np.mean(t), np.std(t), np.median(t)))
    torch.onnx.export(model, x, a.onnx, input_names=['landmarks'], output_names=['embedding'], opset_version=14)
    print('ONNX: %s (%.3f MB)' % (a.onnx, os.path.getsize(a.onnx) / 1e6))
    try:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(a.onnx, so, providers=['CPUExecutionProvider'])
        xn = x.numpy()
        for _ in range(a.warmup): sess.run(None, {'landmarks': xn})
        t = []
        for _ in range(a.runs):
            s = time.perf_counter(); sess.run(None, {'landmarks': xn}); t.append((time.perf_counter() - s) * 1e3)
        print('Latensi ONNX Runtime CPU (PC): %.3f +- %.3f ms' % (np.mean(t), np.std(t)))
    except Exception as e:
        print('ORT dilewati:', e)
    print('Untuk angka smartphone: jalankan file ONNX di perangkat (ONNX Runtime Mobile) dan ukur di sana.')


if __name__ == '__main__':
    main()
