# Ablation untuk Windows PowerShell: 6 konfigurasi x 3 seed.
# Isi $common dengan pengaturan HASIL TUNING (pada validasi) sebelum menjalankan.
$common = @('--epochs','60','--warmup-epochs','20')
$seeds = 0,1,2
$configs = @(@('softmax','none'), @('arcface','none'), @('softmax','se'), @('softmax','ca'), @('cosface','ca'), @('arcface','ca'))
foreach ($c in $configs) {
  foreach ($s in $seeds) {
    python train.py @common --loss $c[0] --attn $c[1] --seed $s --train data/train.npz --test data/test.npz --out results
  }
}
python aggregate.py results
