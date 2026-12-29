# Klasifikasi Fetal Health dengan MLP & Optimizer AdamW

Proyek Jaringan Syaraf Tiruan untuk mengklasifikasikan kesehatan janin (*fetal health*) ke dalam tiga kelas menggunakan model **Multi-Layer Perceptron (MLP)** dan optimizer **AdamW**.

## Dataset

Dataset yang digunakan adalah **Fetal Health Classification** dari Kaggle:

- Sumber: [Fetal Health Classification](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification/data)
- Jumlah data: 2.126 baris, 21 fitur klinis numerik (cardiotocography)
- Target: `fetal_health` dengan 3 kelas:
  - `1` → Normal
  - `2` → Suspect
  - `3` → Pathological

Pada tahap pelatihan, label target digeser menjadi `0, 1, 2` (`y - 1`) agar sesuai dengan indeks output softmax.

## Arsitektur Model

```mermaid
flowchart LR
    subgraph Input_Layer ["Input Layer"]
        IN["<b>Input Layer</b><br/>21 Fitur Klinis<br/>(StandardScaler)<br/>Shape: (None, 21)"]
    end

    subgraph Hidden_Layers ["Hidden Layers (MLP)"]
        D1["<b>Hidden Layer 1</b><br/>Dense: 128 Neuron<br/>Aktivasi: ReLU<br/>Params: 2.816"]
        DR1["<b>Dropout 1</b><br/>Rate: 0.3 (30%)"]

        D2["<b>Hidden Layer 2</b><br/>Dense: 64 Neuron<br/>Aktivasi: ReLU<br/>Params: 8.256"]
        DR2["<b>Dropout 2</b><br/>Rate: 0.2 (20%)"]

        D3["<b>Hidden Layer 3</b><br/>Dense: 32 Neuron<br/>Aktivasi: ReLU<br/>Params: 2.080"]
        DR3["<b>Dropout 3</b><br/>Rate: 0.2 (20%)"]
    end

    subgraph Output_Layer ["Output Layer"]
        OUT["<b>Output Layer</b><br/>Dense: 3 Neuron<br/>Aktivasi: Softmax<br/>Params: 99"]
    end

    subgraph Classification ["Prediksi Kelas (fetal_health)"]
        C0["<b>Kelas 0:</b> Normal"]
        C1["<b>Kelas 1:</b> Suspect"]
        C2["<b>Kelas 2:</b> Pathological"]
    end

    IN --> D1 --> DR1 --> D2 --> DR2 --> D3 --> DR3 --> OUT
    OUT --> C0
    OUT --> C1
    OUT --> C2

    classDef inputStyle fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1;
    classDef denseStyle fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20;
    classDef dropStyle fill:#fff3e0,stroke:#ef6c00,stroke-width:1.5px,stroke-dasharray: 5 5,color:#e65100;
    classDef outStyle fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px,color:#4a148c;
    classDef classStyle fill:#eceff1,stroke:#455a64,stroke-width:1.5px,color:#263238;

    class IN inputStyle;
    class D1,D2,D3 denseStyle;
    class DR1,DR2,DR3 dropStyle;
    class OUT outStyle;
    class C0,C1,C2 classStyle;
```

**Total parameter:** 13.251 parameter (semua trainable).

## Tahapan Pemrosesan & Pelatihan

1. **Pra-pemrosesan data**
   - Pemisahan fitur dan target (`fetal_health`), lalu label digeser `1–3` → `0–2`.
   - Train-test split 80% / 20% dengan `stratify=y` dan `random_state=42`.
   - Normalisasi fitur menggunakan `StandardScaler` (fit pada data train).
   - Perhitungan *class weight* seimbang untuk menangani ketidakseimbangan kelas.
2. **Arsitektur & kompilasi**
   - Optimizer: `AdamW(learning_rate=0.001, weight_decay=1e-4)`
   - Loss: `sparse_categorical_crossentropy`
   - Metrik: `accuracy`
3. **Pelatihan**
   - Epoch maksimal: 150, batch size: 32
   - `validation_split=0.2` dari data train
   - `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`
   - Menggunakan `class_weight` hasil perhitungan.
4. **Evaluasi & penyimpanan**
   - Evaluasi pada data test, menampilkan classification report dan confusion matrix.
   - Model disimpan dalam format Keras (`fetal_health_model.keras`).

## Hasil Evaluasi

Berdasarkan data test (426 sampel):

| Metrik | Nilai |
|---|---|
| Test Accuracy | **90,61%** |
| Test Loss | 0,4523 |

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Normal | 0,97 | 0,93 | 0,95 | 332 |
| Suspect | 0,65 | 0,80 | 0,72 | 59 |
| Pathological | 0,84 | 0,89 | 0,86 | 35 |
| **Macro Avg** | 0,82 | 0,87 | 0,84 | 426 |
| **Weighted Avg** | 0,92 | 0,91 | 0,91 | 426 |

## Struktur Repositori

```
.
├── adamW_mlp.ipynb              # Notebook utama (pelatihan, evaluasi, penyimpanan model)
├── model/
│   └── fetal_health_model.keras # Model hasil pelatihan
├── docs/
│   └── dataset.md               # Sumber dataset
├── AGENTS.md
└── README.md
```

## Cara Menjalankan

Notebook dirancang untuk **Google Colab**:

1. Buka `adamW_mlp.ipynb` di Google Colab.
2. Unduh dataset `fetal_health.csv` dari Kaggle, lalu letakkan di Google Drive pada path:
   `/content/drive/MyDrive/Colab Notebooks/jst/dataset/fetal_health.csv`
   (atau sesuaikan `file_path` pada notebook bila disimpan di lokasi lain).
3. Jalankan seluruh sel secara berurutan.
4. Model akan tersimpan sebagai `fetal_health_model.keras` dan diunduh melalui `google.colab.files.download`.

> **Catatan inferensi:** `StandardScaler` tidak ikut tersimpan di file model. Untuk prediksi pada data baru, lakukan scaling fitur dengan cara yang sama seperti saat pelatihan (fit pada data train), dan petakan indeks kelas `0–2` kembali ke label `1–3` / nama kelas bila diperlukan.

## Kebutuhan

- Python 3 dengan TensorFlow / Keras (lingkungan bawaan Google Colab)
- `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`
