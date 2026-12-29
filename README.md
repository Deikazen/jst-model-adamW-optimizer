# Klasifikasi Fetal Health dengan MLP

Proyek Jaringan Syaraf Tiruan untuk mengklasifikasikan kesehatan janin (*fetal health*) ke dalam tiga kelas menggunakan **Multi-Layer Perceptron (MLP)**.

Fokus proyek saat ini adalah eksperimen sistematis **48 kombinasi** arsitektur, regularisasi, loss function, dan optimizer pada notebook `model_architecture_comparison_fast.ipynb`. Model terbaik hasil eksperimen disimpan di `model/fetal_health_model.keras`, dan tiga model terbaik tersedia di `model/top_3_best_models.zip`.

## Dataset

Dataset yang digunakan adalah **Fetal Health Classification** dari Kaggle:

- Sumber: [Fetal Health Classification](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification/data)
- Jumlah data: 2.126 baris, 21 fitur klinis numerik (cardiotocography), tanpa nilai kosong
- Target: `fetal_health` dengan 3 kelas:
  - `1` → Normal (1.655 data)
  - `2` → Suspect (295 data)
  - `3` → Pathological (176 data)

Pada tahap pelatihan, label target digeser menjadi `0, 1, 2` (`y - 1`) agar sesuai dengan indeks output softmax.

## Eksperimen Sistematis (48 Kombinasi)

Notebook `model_architecture_comparison_fast.ipynb` menguji seluruh kombinasi:

- **Arsitektur (3):** Shallow (`64`), Medium (`128 -> 64`), Deep (`256 -> 128 -> 64`) — semua hidden layer `relu`, output `Dense(3, softmax)`
- **Regularisasi (4):** Tanpa Regularisasi, Dropout (`rate=0.3` di setiap hidden layer), EarlyStopping (`patience=10`), Dropout + EarlyStopping
- **Loss function (2):** `sparse_categorical_crossentropy`, `binary_crossentropy` (target *one-hot*)
- **Optimizer (2):** `adam` (`learning_rate=0.001`), `rmsprop` (`learning_rate=0.001`)

Total: **3 × 4 × 2 × 2 = 48 kombinasi**.

Konfigurasi pelatihan:

| Komponen | Nilai |
|---|---|
| Split | 80/20 stratified, `random_state=42` → 1.700 train / 426 test |
| Validasi | 80/20 dari data train (340 sampel validasi), `sample_weight` class weight seimbang |
| Scaling | `StandardScaler` di-fit pada data train saja |
| Seed | `42` per kombinasi |
| Epoch maksimal | 100 |
| Batch size | 32 |
| EarlyStopping | `monitor='val_loss'`, `patience=10`, `restore_best_weights=True` (hanya jika dipilih) |
| Metrik | Test Accuracy dan Macro F1-Score dihitung dari `argmax` probabilitas output |

`Train Acc` dan `Val Acc` diambil dari epoch terbaik (minimum `val_loss`) untuk kombinasi dengan EarlyStopping, dan dari epoch terakhir untuk kombinasi tanpa EarlyStopping. Metrik test selalu dihitung dari bobot final.

## Hasil Eksperimen

Sumber angka: `docs/experiment_results.csv` (cocok dengan grafik di `docs/` dan model di `model/top_3_best_models.zip`).

### Model Terbaik

**Deep (`256 -> 128 -> 64`) + Dropout 0.3 + `binary_crossentropy` + `adam`**

| Metrik | Nilai |
|---|---|
| Test Accuracy | **92.49%** |
| Macro F1-Score | 0.8615 |
| Test Loss | 0.2652 |
| Train Accuracy | 97.50% |
| Validation Accuracy | 92.65% |
| Epoch | 100 (val_loss minimum di epoch 29) |
| Waktu latih | 22,9 detik |

Kombinasi paling stabil (sesuai ringkasan notebook: kandidat dalam 1% akurasi terbaik dengan gap Train–Val terkecil) adalah **Deep + Dropout + `sparse_categorical_crossentropy` + `adam`** dengan Test Acc 91,55%, Macro F1 0,8550, dan gap Train–Val 0,0096 (0,96 poin persentase).

### Top-10 Kombinasi

| # | Arsitektur | Regularisasi | Loss | Optimizer | Train Acc | Val Acc | Test Acc | Macro F1 | Test Loss | Epoch | Waktu (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Deep (256→128→64) | Dropout | binary CE | adam | 97,50% | 92,65% | **92,49%** | 0,8615 | 0,2652 | 100 | 22,9 |
| 2 | Medium (128→64) | Dropout | binary CE | adam | 93,90% | 92,65% | 91,78% | **0,8757** | 0,2314 | 100 | 17,2 |
| 3 | Deep (256→128→64) | Tanpa Regularisasi | sparse CE | adam | 99,26% | 93,24% | 91,78% | 0,8455 | 0,6465 | 100 | 17,9 |
| 4 | Deep (256→128→64) | Tanpa Regularisasi | binary CE | adam | 99,04% | 94,12% | 91,78% | 0,8367 | 0,4022 | 100 | 18,6 |
| 5 | Deep (256→128→64) | Dropout | sparse CE | adam | 94,78% | 93,82% | 91,55% | 0,8550 | 0,4085 | 100 | 19,1 |
| 6 | Medium (128→64) | Tanpa Regularisasi | binary CE | adam | 98,68% | 92,94% | 90,38% | 0,8068 | 0,3188 | 100 | 18,6 |
| 7 | Deep (256→128→64) | Tanpa Regularisasi | sparse CE | rmsprop | 98,75% | 92,65% | 90,14% | 0,8251 | 0,9844 | 100 | 16,8 |
| 8 | Medium (128→64) | Tanpa Regularisasi | sparse CE | adam | 98,97% | 93,82% | 90,14% | 0,8177 | 0,6241 | 100 | 16,7 |
| 9 | Medium (128→64) | Dropout | sparse CE | adam | 93,24% | 92,35% | 89,91% | 0,8388 | 0,3939 | 100 | 17,1 |
| 10 | Deep (256→128→64) | Tanpa Regularisasi | binary CE | rmsprop | 98,97% | 94,71% | 89,91% | 0,8215 | 0,5678 | 100 | 19,6 |

Seluruh 48 kombinasi berada pada rentang Test Accuracy 86,85%–92,49% dan Macro F1 0,7901–0,8757. Total waktu latih run ini ±685 detik (rata-rata 14,3 detik per kombinasi).

### Ringkasan per Kategori Hyperparameter

| Kategori | Nilai | Rata-rata Test Acc | Test Acc Tertinggi | Rata-rata Macro F1 |
|---|---|---|---|---|
| Arsitektur | Deep | 89,30% | 92,49% | 0,8246 |
| | Medium | 89,03% | 91,78% | 0,8219 |
| | Shallow | 88,41% | 89,20% | 0,8187 |
| Optimizer | adam | 89,45% | 92,49% | 0,8296 |
| | rmsprop | 88,38% | 90,14% | 0,8139 |
| Loss | binary_crossentropy | 88,94% | 92,49% | 0,8224 |
| | sparse_categorical_crossentropy | 88,89% | 91,78% | 0,8211 |
| Regularisasi | Tanpa Regularisasi | 89,79% | 91,78% | 0,8243 |
| | Dropout | 89,59% | 92,49% | 0,8313 |
| | EarlyStopping | 88,44% | 89,44% | 0,8215 |
| | Dropout + EarlyStopping | 87,83% | 88,73% | 0,8099 |

Catatan analisis:

- **Arsitektur:** Deep dan Medium sedikit lebih baik dari Shallow; model terbaik memakai Deep.
- **Optimizer:** `adam` konsisten mengungguli `rmsprop` pada rata-rata maupun skor tertinggi.
- **Loss:** `binary_crossentropy` dan `sparse_categorical_crossentropy` nyaris setara; `binary_crossentropy` memberi model terbaik dan Macro F1 tertinggi.
- **Regularisasi:** Tanpa regularisasi punya rata-rata akurasi tertinggi tetapi paling overfit (Train Acc sampai 99,26% vs Val Acc ±93%). Dropout menghasilkan model terbaik dan rata-rata Macro F1 tertinggi. EarlyStopping (patience 10) justru menurunkan performa rata-rata karena berhenti terlalu awal (rata-rata ±60 epoch vs 100 epoch tanpa ES).
- **Kesimpulan:** Top-10 didominasi arsitektur Deep/Medium dengan optimizer `adam`; kombinasi terbaik adalah **Deep + Dropout + `binary_crossentropy` + `adam`**.

### Grafik Perbandingan

Top-10 kombinasi terbaik (Test Accuracy vs Macro F1-Score):

![Top-10 Kombinasi Terbaik](docs/comparison_top_models.png)

Rata-rata dan skor tertinggi per kategori hyperparameter:

![Perbandingan per Kategori Hyperparameter](docs/comparison_by_hyperparams.png)

Kurva training vs validation 3 model terbaik:

![Kurva 3 Model Terbaik](docs/best_models_learning_curves.png)

Arsitektur 3 model terbaik:

![Arsitektur 3 Model Terbaik](docs/arsitektur_top3_jst.drawio.png)

## Model Tersimpan

### Model Terbaik (`model/fetal_health_model.keras`)

`model/fetal_health_model.keras` adalah salinan model Rank 1 hasil eksperimen 48 kombinasi:

- Arsitektur: Deep `Dense(256, relu) -> Dropout(0.3) -> Dense(128, relu) -> Dropout(0.3) -> Dense(64, relu) -> Dropout(0.3) -> Dense(3, softmax)`
- Training: `binary_crossentropy` (target one-hot), optimizer `adam(learning_rate=0.001)`, 100 epoch, batch size 32, seed 42, class weight seimbang
- Hasil test: **Accuracy 92,49%**, Macro F1 0,8615, loss 0,2652

### Tiga Model Terbaik Eksperimen

`model/top_3_best_models.zip` berisi 3 model `.keras` hasil eksperimen 48 kombinasi:

| Rank | File | Arsitektur | Konfigurasi |
|---|---|---|---|
| 1 | `best_model_rank1_deep_adam.keras` | Deep `256 -> 128 -> 64` | Dropout 0.3, `binary_crossentropy`, adam |
| 2 | `best_model_rank2_medium_adam.keras` | Medium `128 -> 64` | Dropout 0.3, `binary_crossentropy`, adam |
| 3 | `best_model_rank3_deep_adam.keras` | Deep `256 -> 128 -> 64` | Tanpa regularisasi, `sparse_categorical_crossentropy`, adam |

## Struktur Repositori

```
.
├── model_architecture_comparison_fast.ipynb  # Notebook utama: eksperimen 48 kombinasi
├── model/
│   ├── fetal_health_model.keras              # Model terbaik (Rank 1) hasil eksperimen
│   └── top_3_best_models.zip                 # 3 model terbaik eksperimen 48 kombinasi
├── docs/
│   ├── dataset.md                            # Sumber dataset
│   ├── experiment_results.csv                # Hasil lengkap 48 kombinasi (ditulis notebook)
│   ├── comparison_top_models.png             # Grafik Top-10 kombinasi terbaik
│   ├── comparison_by_hyperparams.png         # Grafik rata-rata & skor tertinggi per kategori
│   ├── best_models_learning_curves.png       # Kurva training vs validation 3 model terbaik
│   └── arsitektur_top3_jst.drawio.png        # Diagram arsitektur 3 model terbaik
├── AGENTS.md
└── README.md
```

## Cara Menjalankan

Notebook dirancang untuk **Google Colab**, tetapi dapat dijalankan lokal jika TensorFlow tersedia:

1. Buka `model_architecture_comparison_fast.ipynb` di Google Colab (sel pertama otomatis mount Google Drive) atau Jupyter lokal.
2. Siapkan dataset `fetal_health.csv` dari Kaggle. Notebook mencari file di salah satu path berikut:
   - `/content/drive/MyDrive/Colab Notebooks/jst/dataset/fetal_health.csv`
   - `dataset/fetal_health.csv`
   - `fetal_health.csv`
   - `../fetal_health.csv`
3. Jalankan seluruh sel secara berurutan. Notebook akan:
   - melatih 48 kombinasi (sekitar 5–15 menit tergantung hardware),
   - menulis/menimpa `docs/experiment_results.csv`,
   - membuat grafik `docs/comparison_top_models.png`, `docs/comparison_by_hyperparams.png`, dan `docs/best_models_learning_curves.png`,
   - menampilkan ringkasan analisis di sel terakhir (model terbaik, rata-rata per kategori, model paling stabil).
4. Notebook **tidak** menyimpan file model otomatis; arsip `model/top_3_best_models.zip` dan diagram `docs/arsitektur_top3_jst.drawio.png` merupakan artefak hasil run yang disimpan manual.

> **Catatan inferensi:** `StandardScaler` tidak ikut tersimpan di dalam file `.keras`. Untuk prediksi pada data baru, terapkan urutan 21 fitur yang sama, lakukan scaling dengan cara yang sama seperti saat pelatihan (fit pada data train), lalu gunakan `argmax` output softmax dan petakan indeks kelas `0–2` kembali ke label `1–3` / nama kelas (`Normal`, `Suspect`, `Pathological`).

## Kebutuhan

- Python 3 dengan TensorFlow / Keras
- `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `jupyter`/`google-colab`
