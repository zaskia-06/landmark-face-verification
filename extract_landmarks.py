"""Ekstraksi landmark MediaPipe dari dataset folder-per-identitas -> landmarks.npz.

Struktur: <root>/<identitas>/<gambar>.jpg|png
Butuh file model 'face_landmarker.task' (unduh dari dokumentasi MediaPipe Face Landmarker).

Daftar 148 indeks HARUS diambil dari Al Hammami & Hassan (2025) dan diberikan lewat
--indices (file JSON berisi list 148 bilangan). Preset bawaan hanya untuk uji coba dan
BUKAN seleksi 148 titik di naskah (hitungan oval 36 + mata 32 + bibir 40 = 108 titik).
"""
import argparse, json, os, sys
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from features import normalize


def idx_of(conns):
    return sorted({i for c in conns for i in (c.start, c.end)})


def preset(name):
    C = vision.FaceLandmarksConnections
    s = set()
    for n in ('FACE_LANDMARKS_FACE_OVAL', 'FACE_LANDMARKS_LEFT_EYE', 'FACE_LANDMARKS_RIGHT_EYE', 'FACE_LANDMARKS_LIPS'):
        s |= set(idx_of(getattr(C, n)))
    if name == 'regions_nose':
        s |= set(idx_of(C.FACE_LANDMARKS_NOSE))
    return sorted(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='landmarks.npz')
    ap.add_argument('--indices', default=None, help='JSON list indeks titik (mis. 148 titik dari Al Hammami & Hassan)')
    ap.add_argument('--preset', default='regions', choices=['regions', 'regions_nose'])
    ap.add_argument('--min-imgs', type=int, default=2)
    a = ap.parse_args()

    indices = json.load(open(a.indices)) if a.indices else preset(a.preset)
    print('Jumlah titik terpilih: %d (%s)' % (len(indices), a.indices or ('preset ' + a.preset)))
    opts = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.IMAGE, num_faces=1)
    lm = vision.FaceLandmarker.create_from_options(opts)

    X, y, paths, fail, total = [], [], [], 0, 0
    for ident in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, ident)
        if not os.path.isdir(d):
            continue
        files = [f for f in sorted(os.listdir(d)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(files) < a.min_imgs:
            continue
        for f in files:
            total += 1
            img = cv2.imread(os.path.join(d, f))
            if img is None:
                fail += 1; continue
            h, w = img.shape[:2]
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                fail += 1; continue
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0][:468]])
            try:
                X.append(normalize(pts, indices))
            except ValueError:
                fail += 1; continue
            y.append(ident); paths.append(os.path.join(d, f))
    X = np.stack(X); y = np.array(y)
    # buang identitas yang tersisa <2 sampel setelah deteksi gagal
    keep_ids = [i for i in np.unique(y) if (y == i).sum() >= a.min_imgs]
    m = np.isin(y, keep_ids)
    np.savez(a.out, X=X[m], y=y[m], paths=np.array(paths)[m], indices=np.array(indices))
    print('Gambar: %d | deteksi gagal: %d (%.1f%%) | tersimpan: %d sampel, %d identitas' % (
        total, fail, 100.0 * fail / max(total, 1), m.sum(), len(keep_ids)))
    print('LAPORKAN angka kegagalan deteksi ini di naskah.')


if __name__ == '__main__':
    main()
