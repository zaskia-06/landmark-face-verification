# Verifikasi Wajah Ringan Berbasis Landmark 3D

Kode, hasil, dan checkpoint untuk naskah *"Verifikasi Wajah Ringan Berbasis Landmark 3D: Studi Empiris Efisiensi dan Akurasi MobileFaceNets dengan Coordinate Attention dan ArcFace"*.

## Ringkasan
- **Masukan:** 108 landmark 3D dari MediaPipe Face Landmarker (324 fitur). Koordinat z adalah estimasi dari citra RGB, bukan sensor kedalaman.
- **Model:** MobileFaceNets-style yang menerima peta 1 x 3 x 108, dengan atensi `none` / `se` / `ca` dan fungsi rugi `softmax` / `cosface` / `arcface`.
- **Data:** LFW (versi *funneled*), identitas dengan minimal 2 citra: 9.147 citra, 1.676 identitas. Dipisah per identitas (80/20, seed 0): 7.094 citra latih (1.340 identitas) dan 2.053 citra uji (336 identitas).
- **Tidak dievaluasi:** serangan presentasi (PAD/DepthFake), sensor kedalaman nyata, dan smartphone.

### Hasil akurasi (data uji, rata-rata +- simpangan baku, 3 seed)
| Konfigurasi | Akurasi verifikasi (%) | EER (%) | Rank-1 (%) |
|---|---|---|---|
| Softmax, tanpa atensi | 74.95 +- 0.49 | 25.54 +- 0.86 | 8.48 +- 0.58 |
| Softmax + SE | 74.91 +- 0.77 | 25.19 +- 0.76 | 8.21 +- 1.00 |
| Softmax + CA | 75.24 +- 0.59 | 25.14 +- 1.27 | 8.35 +- 0.69 |
| ArcFace (m=0.5), tanpa atensi | 76.27 +- 0.42 | 24.12 +- 0.74 | 11.69 +- 0.61 |
| ArcFace (m=0.5) + CA | 76.04 +- 1.03 | 24.47 +- 0.76 | 11.28 +- 1.08 |
| CosFace (m=0.35) + CA | 74.77 +- 0.93 | 26.23 +- 0.55 | 9.59 +- 0.03 |

Detail lengkap ada di `results/summary.md` dan file JSON per latihan.

### Efisiensi (CPU laptop Intel Core i3-1215U, satu thread; BUKAN smartphone)
| Varian | Parameter | M-Adds (juta) | Latensi PyTorch (ms) | Latensi ONNX Runtime (ms) |
|---|---|---|---|---|
| Tanpa atensi | 166.512 | 6.335 | 3.47 +- 0.96 | 0.51 +- 0.32 |
| + SE | 185.244 | 6.353 | 4.67 +- 1.67 | 0.68 +- 0.29 |
| + CA | 195.108 | 6.784 | 5.27 +- 1.04 | 1.03 +- 0.19 |

Latensi tidak mencakup ekstraksi landmark MediaPipe.

## Isi repositori
- `extract_landmarks.py`, `features.py`: ekstraksi, seleksi 108 titik, dan normalisasi (translasi ke ujung hidung, skala IPD).
- `make_split.py`: pembagian per identitas.
- `model.py`, `train.py`, `metrics.py`: model, pelatihan, dan evaluasi.
- `run_ablation.ps1` (Windows) / `run_ablation.sh`: 6 konfigurasi x 3 seed. `aggregate.py` merangkum hasilnya.
- `benchmark.py`: parameter, M-Adds, ukuran, latensi, ekspor ONNX.
- `results/`: hasil ablation. `results_tuning/` dan `results_tuning_jitter/`: percobaan penentuan pengaturan pada set validasi.
- `ckpt/`: checkpoint model.
- File ONNX tidak disertakan; dibuat ulang oleh `benchmark.py` (lihat langkah 5 di bawah).
- `landmarks_public.npz`: landmark ternormalisasi (`X`), label identitas (`y`), dan indeks titik (`indices`).
- `requirements.txt`, `requirements-lock.txt`: pustaka dan versi yang dipakai.

## Cara mereproduksi (Windows PowerShell)
1. Buat lingkungan dan pasang pustaka:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Versi yang dipakai pada eksperimen ada di `requirements-lock.txt` (Python 3.12.7, PyTorch 2.15.0, mediapipe 1.4.0).
2. Lewati ekstraksi dengan memakai `landmarks_public.npz`, atau ulangi dari foto:
   - Unduh LFW dari situs resminya (http://vis-www.cs.umass.edu/lfw/) atau dengan `fetch_lfw_people(min_faces_per_person=2)` dari scikit-learn.
   - Unduh `face_landmarker.task` dari dokumentasi MediaPipe Face Landmarker.
   - `python extract_landmarks.py --root <folder LFW> --model face_landmarker.task`
3. Bagi data (seed 0):
   ```
   python make_split.py --landmarks landmarks_public.npz --out data
   ```
4. Jalankan ablation (beberapa jam di CPU):
   ```
   .\run_ablation.ps1
   ```
5. Benchmark efisiensi:
   ```
   python benchmark.py --attn ca --n-points 108 --ckpt ckpt\arcface_ca_seed0.pt --onnx model_ca.onnx
   ```

## Catatan penting
- **108 titik** berasal dari himpunan koneksi standar MediaPipe (oval wajah 36, mata 32, bibir 40) dan bukan replikasi 148 titik Al Hammami & Hassan (2025). Area hidung tidak disertakan.
- Dua percobaan awal (2 dan 30 epoch) dievaluasi langsung pada data uji sebelum set validasi digunakan (lihat Bagian 3.5 naskah).
- Tiga *seed* hanya mengubah inisialisasi dan urutan data, bukan pembagian data latih/uji.
- Label `y` pada `landmarks_public.npz` berisi nama tokoh publik dari LFW. Foto LFW tidak disertakan; unduh dari sumber resminya (Huang et al., 2007).
- Hasil bergantung pada versi pustaka dan perangkat keras; angka latensi bervariasi antar-pengukuran.

## Lisensi dan sitasi
- Lisensi kode: **[isi, misalnya MIT]**
- Sitasi: **[isi setelah naskah terbit atau DOI Zenodo tersedia]**
