# Spotify Sentiment Analysis

Klasifikasi sentimen ulasan aplikasi Spotify berbahasa Indonesia ke dalam tiga kelas: `negative`, `neutral`, dan `positive`. Proyek ini membandingkan **BiLSTM-Attention** dan **IndoBERT**, mulai dari eksplorasi data, preprocessing, training, evaluasi, hingga dashboard Streamlit.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://spotify-sentiment-analysis-smf.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.27.0-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)

> **Ringkasan:** Dari 100.000 ulasan mentah, 60.814 ulasan lolos preprocessing dan dipakai untuk membandingkan kedua model. Pada data test, **IndoBERT** menjadi model dengan performa terbaik: **Accuracy 83,49%** dan **Macro-F1 65,20%**.

## Daftar Isi

- [Tentang Proyek](#tentang-proyek)
- [Dataset](#dataset)
- [Preprocessing dan Split](#preprocessing-dan-split)
- [Model](#model)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Perbandingan Model](#perbandingan-model)
- [Fitur Aplikasi](#fitur-aplikasi)
- [Live Demo](#live-demo)
- [Instalasi dan Menjalankan](#instalasi-dan-menjalankan)
- [Penggunaan](#penggunaan)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi](#teknologi)
- [Keterbatasan](#keterbatasan)
- [Referensi](#referensi)
- [Kontributor dan Lisensi](#kontributor-dan-lisensi)

---

## Tentang Proyek

Proyek ini dibuat untuk Ujian Akhir Praktikum (UAP) Machine Learning. Fokus utamanya adalah membandingkan model deep learning berbasis recurrent network dan transformer pada data ulasan Spotify berbahasa Indonesia.

Aplikasi dikembangkan di **VS Code**, sedangkan training model dijalankan di **Google Colab** karena keterbatasan RAM laptop. Hasil training kemudian diunduh dan diintegrasikan kembali ke aplikasi Streamlit.

Checkpoint model tidak disimpan di GitHub. Kedua model disimpan di **Hugging Face** dan diunduh oleh aplikasi saat dibutuhkan, yaitu ketika prediksi pertama kali dijalankan dan checkpoint lokal belum tersedia.

## Dataset

Dataset berisi ulasan pengguna aplikasi Spotify dalam bahasa Indonesia. File mentah yang dipakai saat pengembangan adalah `data/raw/ulasan_com.spotify.music.csv` (tidak dipublikasikan di repositori).

| Atribut | Keterangan |
|---|---|
| Jumlah data | 100.000 ulasan, 6 kolom |
| Kolom | `Nama User`, `Ulasan`, `Rating`, `Tanggal`, `Likes`, `Versi App` |
| Periode ulasan | 23 Mei 2024 – 31 Desember 2025 |
| SHA-256 | `acf050c69826c183b727f8ff2e75dfff530fd77fba9317e756c4759a38f76752` |
| Sumber eksternal | Belum tercatat di repositori maupun notebook |

Label sentimen diturunkan dari kolom `Rating`. Kolom `Ulasan` menjadi input model, sedangkan metadata lain tidak dipakai sebagai fitur.

| Rating | Label | ID | Jumlah | Proporsi |
|---:|---|---:|---:|---:|
| 1–2 | `negative` | 0 | 19.689 | 19,69% |
| 3 | `neutral` | 1 | 4.641 | 4,64% |
| 4–5 | `positive` | 2 | 75.670 | 75,67% |
| **Total** | — | — | **100.000** | **100,00%** |

Dari EDA awal diketahui bahwa kolom `Versi App` memiliki **27.702 nilai hilang (27,70%)**, terdapat **29.845 duplikat teks persis**, dan hanya tersedia **70.155 teks unik**. Distribusi kelas sangat timpang: `positive` mendominasi, sementara `neutral` hanya 4,64%. Detailnya ada di [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## Preprocessing dan Split

Pipeline preprocessing ada di [`src/preprocessing.py`](src/preprocessing.py). Ringkasnya:

```text
100.000 ulasan mentah
→ normalisasi teks (Unicode NFKC, lowercase, non-alfanumerik → spasi)
→ buang placeholder dan teks kurang dari 2 token
→ mapping rating ke label sentimen
→ deduplikasi exact dan near-duplicate (MinHash–LSH, ambang Jaccard 0,85)
→ 60.814 selected | 39.186 dropped
→ split temporal berbasis cluster (train / validation / test)
```

Deduplikasi near-duplicate memakai MinHash–LSH dengan 16 fungsi hash, 4 band × 4 baris, dan ambang Jaccard 0,85. Group atau cluster yang memiliki label konflik dibuang seluruhnya.

Rincian 39.186 baris yang dibuang:

- **32.335 baris** dieliminasi sebelum kanonikalisasi: 3.357 placeholder, 24.022 baris dalam 474 grup konflik label exact, dan 4.956 baris dengan kurang dari 2 token.
- **6.580 baris** diringkas menjadi satu perwakilan: 5.639 duplikat exact dan 941 baris redundan near-duplicate pada cluster berlabel konsisten.
- **271 baris** berasal dari 70 cluster near-duplicate campuran label: 171 perwakilan konflik dan 100 duplikat exact di dalam cluster tersebut.

Total data mentah **100.000 baris** terbagi menjadi **60.814 selected (60,81%)** dan **39.186 dropped (39,19%)**. Split dilakukan berdasarkan `cluster_anchor_date`, sehingga satu cluster tidak muncul di lebih dari satu split.

| Split | Rentang `cluster_anchor_date` | Total | Negative | Neutral | Positive | Proporsi |
|---|---|---:|---:|---:|---:|---:|
| Train | s.d. 2025-03-31 | 32.264 | 9.691 | 2.142 | 20.431 | 53,05% |
| Validation | 2025-04-01 s.d. 2025-08-31 | 15.209 | 3.547 | 907 | 10.755 | 25,01% |
| Test | mulai 2025-09-01 | 13.341 | 3.655 | 854 | 8.832 | 21,94% |
| **Total** | — | **60.814** | **16.893** | **3.903** | **40.018** | **100,00%** |

Catatan metodologi: pembersihan konflik label memakai label dari seluruh dataset, termasuk periode validation dan test. Test bersifat *retrospective cluster-based holdout* setelah pembersihan global. Konfigurasi dan hash keluaran tercatat di [`preprocessing_manifest.json`](data/processed/audit/preprocessing_manifest.json).

## Model

Kedua model memakai split yang sama. Bobot kelas dihitung dari data train tanpa oversampling atau augmentasi.

### BiLSTM-Attention

Model TensorFlow/Keras dengan **1.587.715 parameter**. Tokenizer whitespace dilatih hanya pada data train dengan vocabulary **11.564 token** dan sequence maksimal 64 token.

```text
Input token (64)
→ Embedding (128 dimensi)
→ BiLSTM (64 unit per arah)
→ TemporalAdditiveAttention (64 unit + padding mask)
→ Dense (3 kelas, softmax)
```

Training berjalan 5 epoch dengan model terbaik pada **epoch 1** (Validation Macro-F1 **60,95%**). Detail arsitektur dan hyperparameter ada di notebook [`03_bilstm_attention.ipynb`](notebooks/03_bilstm_attention.ipynb) serta [`config.json`](models/bilstm_attention/config.json).

### IndoBERT

Model PyTorch/Hugging Face dengan **124.443.651 parameter** dan backbone [`indobenchmark/indobert-base-p1`](https://huggingface.co/indobenchmark/indobert-base-p1). Klasifikasi memakai `AutoModelForSequenceClassification` untuk 3 kelas, tokenizer `BertTokenizer` dengan vocabulary **30.521 token**, dan sequence maksimal 128 token.

Training berjalan 5 epoch dengan model terbaik pada **epoch 4** (Validation Macro-F1 **65,29%**). Detail hyperparameter tersimpan di notebook [`04_indobert.ipynb`](notebooks/04_indobert.ipynb), [`config.json`](models/indobert/config.json), dan [`training_summary.json`](models/indobert/training_summary.json).

## Hasil Evaluasi

### Metrik Utama

| Model | Split | Sampel | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| BiLSTM-Attention | Validation | 15.209 | 76,77% | 61,00% | 65,67% | 60,95% | 80,25% |
| BiLSTM-Attention | Test | 13.341 | 76,31% | 62,10% | 65,67% | 61,65% | 79,68% |
| **IndoBERT** | Validation | 15.209 | **84,52%** | **64,30%** | **66,58%** | **65,29%** | **85,13%** |
| **IndoBERT** | Test | 13.341 | **83,49%** | **64,54%** | **66,15%** | **65,20%** | **84,14%** |

Pada test, IndoBERT lebih tinggi **+7,17 poin persentase Accuracy**, **+3,55 poin persentase Macro-F1**, dan **+4,46 poin persentase Weighted-F1** dibandingkan BiLSTM-Attention (selisih dihitung dari metrik mentah sebelum pembulatan). Sumber angkanya ada di [`models/bilstm_attention/`](models/bilstm_attention) dan [`models/indobert/`](models/indobert), masing-masing berisi `metrics_validation.json` dan `metrics_test.json`.

### Performa per Kelas (Test)

| Model | Kelas | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| BiLSTM-Attention | `negative` | 74,92% | 73,21% | 74,06% | 3.655 |
| BiLSTM-Attention | `neutral` | 16,13% | 42,97% | 23,46% | 854 |
| BiLSTM-Attention | `positive` | 95,25% | 80,82% | 87,44% | 8.832 |
| IndoBERT | `negative` | 77,07% | 79,37% | 78,20% | 3.655 |
| IndoBERT | `neutral` | 22,36% | 28,57% | 25,09% | 854 |
| IndoBERT | `positive` | 94,19% | 90,50% | 92,31% | 8.832 |

Kelas `neutral` hanya mencakup **6,42%** data selected, **5,96%** validation (907 dari 15.209), dan **6,40%** test (854 dari 13.341). F1 `neutral` pada validation adalah **22,86%** untuk BiLSTM-Attention dan **25,98%** untuk IndoBERT. Classification report lengkap tersedia dalam format CSV, JSON, dan TXT di masing-masing folder model.

### Confusion Matrix dan Kesalahan

| Model | Prediksi benar | Prediksi salah | `neutral` dikenali | Kesalahan menonjol |
|---|---:|---:|---:|---|
| BiLSTM-Attention | 10.181 | 3.160 | 367 / 854 | 1.161 `positive` → `neutral` |
| IndoBERT | 11.138 | 2.203 | 244 / 854 | 465 `negative` → `neutral`; 457 `positive` → `negative` |

Keduanya masih kesulitan pada kelas `neutral`. BiLSTM-Attention terlalu sering memprediksi `neutral`, sehingga recall-nya lebih tinggi (42,97%) tetapi precision-nya rendah (16,13%). IndoBERT lebih jarang menebak `neutral` dengan precision sedikit lebih tinggi (22,36%), meskipun recall turun menjadi 28,57%. Arah kesalahan lain dapat dilihat pada confusion matrix di bawah.

<details open>
<summary><strong>Confusion matrix test</strong></summary>

Baris menunjukkan label aktual dan kolom label prediksi dengan urutan `negative`, `neutral`, `positive`.

![Confusion matrix BiLSTM-Attention test](models/bilstm_attention/confusion_matrix_test.png)

![Confusion matrix IndoBERT test](models/indobert/confusion_matrix_test.png)

</details>

<details>
<summary><strong>Confusion matrix validation</strong></summary>

![Confusion matrix BiLSTM-Attention validation](models/bilstm_attention/confusion_matrix_validation.png)

![Confusion matrix IndoBERT validation](models/indobert/confusion_matrix_validation.png)

</details>

### Kurva Training

<details open>
<summary><strong>BiLSTM-Attention</strong></summary>

![Kurva training BiLSTM-Attention](models/bilstm_attention/learning_curves.png)

</details>

<details>
<summary><strong>IndoBERT</strong></summary>

![Kurva training IndoBERT](models/indobert/learning_curves.png)

</details>

## Perbandingan Model

| Aspek | BiLSTM-Attention | IndoBERT |
|---|---|---|
| Test Accuracy | 76,31% | **83,49%** |
| Test Macro-F1 | 61,65% | **65,20%** |
| Test Weighted-F1 | 79,68% | **84,14%** |
| Test F1 `neutral` | 23,46% | **25,09%** |
| Test Recall `neutral` | **42,97%** | 28,57% |
| Jumlah parameter | 1.587.715 | 124.443.651 |
| Ukuran file model | 19,1 MB / 18,2 MiB (`best_model.keras`) | 497,8 MB / 474,7 MiB (`model.safetensors`) |
| Framework | TensorFlow/Keras | PyTorch/Hugging Face Transformers |
| Kekuatan | Lebih ringan; recall `neutral` lebih tinggi | Metrik keseluruhan dan F1 semua kelas lebih tinggi |
| Kelemahan | Precision `neutral` rendah; banyak `positive` diprediksi `neutral` | Recall `neutral` lebih rendah; checkpoint jauh lebih besar |

Checkpoint IndoBERT sekitar **26 kali lebih besar** dibandingkan BiLSTM-Attention. Karena itu, **IndoBERT dijadikan model default** di aplikasi untuk akurasi terbaik, sedangkan BiLSTM-Attention tetap tersedia sebagai alternatif yang lebih ringan.

## Fitur Aplikasi

Dashboard Streamlit punya empat halaman utama:

| Halaman | Fungsi |
|---|---|
| **Ringkasan** | Menampilkan KPI dataset, distribusi sentimen, komposisi split, ringkasan model, dan perbandingan metrik utama |
| **Prediksi Sentimen** | Memprediksi satu ulasan dengan pilihan model IndoBERT atau BiLSTM-Attention, lengkap dengan label, confidence, dan probabilitas tiap kelas |
| **Prediksi Batch** | Memprediksi banyak ulasan sekaligus dengan format satu ulasan per baris |
| **Evaluasi Model** | Menampilkan metrik validation/test, classification report, confusion matrix, learning curves, dan perbandingan kedua model |

Halaman Ringkasan dan Evaluasi membaca artefak evaluasi ringan yang ada di repositori. Checkpoint baru dimuat saat halaman prediksi membutuhkan model. Aplikasi belum menyediakan unggah CSV, ekspor hasil prediksi, atau autentikasi pengguna.

## Live Demo

Aplikasi dapat langsung dicoba di Streamlit Community Cloud:

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://spotify-sentiment-analysis-smf.streamlit.app)

**Link:** [https://spotify-sentiment-analysis-smf.streamlit.app](https://spotify-sentiment-analysis-smf.streamlit.app)

Checkpoint model tidak ikut diunggah ke GitHub. Saat pengguna menjalankan prediksi pertama kali, aplikasi akan mengunduh checkpoint yang dibutuhkan dari Hugging Face menggunakan token yang disimpan di Streamlit Secrets. Karena itu, prediksi pertama bisa terasa lebih lama dibandingkan prediksi berikutnya.

## Instalasi dan Menjalankan

Kebutuhan utama: Python 3.13, Git, dan koneksi internet. Dependency dikelola dengan Poetry dan tersedia juga lockfile PDM.

```bash
git clone https://github.com/siti-miftahul-farihah/spotify-sentiment-analysis.git
cd spotify-sentiment-analysis
python -m venv .venv
```

Aktifkan virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install poetry
poetry install
poetry run streamlit run app/streamlit_app.py
```

Alternatif jika environment sudah aktif dan Streamlit tersedia langsung di PATH:

```bash
streamlit run app/streamlit_app.py
```

Buka `http://localhost:8501` di browser. Jika ingin memakai checkpoint lokal tanpa mengunduh dari Hugging Face, tempatkan `best_model.keras` di `models/bilstm_attention/` dan folder checkpoint IndoBERT di `models/indobert/best_model/`. Jika checkpoint lokal belum tersedia, siapkan environment variable `HF_TOKEN` atau secret Streamlit dengan nama yang sama. Jangan pernah meng-commit token ke repositori.

## Penggunaan

### Dashboard Web

1. Buka halaman **Ringkasan** untuk melihat gambaran dataset, split, model, dan metrik utama.
2. Pilih **Prediksi Sentimen**, tentukan model, tulis satu ulasan Spotify, lalu klik **Analisis sentimen**.
3. Untuk beberapa ulasan sekaligus, buka **Prediksi Batch**, tulis satu ulasan per baris, lalu jalankan prediksi.
4. Buka **Evaluasi Model** untuk membandingkan hasil validation/test, melihat classification report, confusion matrix, dan kurva training.

### Prediksi via Python

```python
from src.inference.registry import predict, predict_batch

hasil = predict(
    "indobert",  # atau "bilstm_attention"
    "Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.",
)

print(hasil.label)
print(hasil.confidence)
print(hasil.probabilities)

results = predict_batch(
    "bilstm_attention",
    [
        "Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.",
        "Aplikasi sering crash dan iklan terlalu banyak.",
    ],
)
```

Nama model yang tersedia adalah `indobert` dan `bilstm_attention`. Predictor dimuat secara lazy saat pertama dibutuhkan, lalu disimpan di cache registry.

### Notebook

| Tahap | Notebook | Isi |
|---:|---|---|
| 1 | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Eksplorasi dataset, missing value, duplikasi, distribusi label, dan panjang teks |
| 2 | [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Audit preprocessing, seleksi data, aturan split, dan verifikasi hash |
| 3 | [`03_bilstm_attention.ipynb`](notebooks/03_bilstm_attention.ipynb) | Tokenizer, class weights, arsitektur BiLSTM-Attention, training/verifikasi, dan evaluasi |
| 4 | [`04_indobert.ipynb`](notebooks/04_indobert.ipynb) | Tokenizer, class weights, arsitektur IndoBERT, training/verifikasi, dan ekspor artefak |
| 5 | [`05_evaluation.ipynb`](notebooks/05_evaluation.ipynb) | Perbandingan metrik, classification report, confusion matrix, dan kesimpulan |

Notebook 03 dan 04 memakai `RUN_TRAINING=False` secara default, jadi bisa dijalankan untuk verifikasi atau evaluasi tanpa training ulang.

## Struktur Proyek

```text
spotify-sentiment-analysis/
├── app/
│   └── streamlit_app.py              # Dashboard Streamlit
├── data/
│   └── processed/audit/
│       ├── label_mapping.json
│       └── preprocessing_manifest.json
├── models/
│   ├── bilstm_attention/             # config, metrik, report, history, gambar evaluasi
│   └── indobert/                     # config, training summary, metrik, report, gambar
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_bilstm_attention.ipynb
│   ├── 04_indobert.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── attention.py                  # Layer TemporalAdditiveAttention
│   ├── preprocessing.py              # Pipeline preprocessing dan split
│   └── inference/
│       ├── common.py                 # Kontrak hasil prediksi dan validasi input
│       ├── registry.py               # Registry dan cache predictor
│       ├── bilstm_attention.py       # Predictor BiLSTM-Attention
│       └── indobert.py               # Predictor IndoBERT
├── .gitignore
├── pdm.lock
├── poetry.lock
├── pyproject.toml
└── README.md
```

Dataset mentah, file split CSV, predictions CSV, checkpoint model, arsip ZIP, dan notebook backup tidak disertakan di repositori publik. Artefak evaluasi ringan tetap disimpan di `models/` agar dashboard dan gambar evaluasi dapat ditampilkan.

## Teknologi

| Kategori | Teknologi |
|---|---|
| Bahasa | Python 3.13.17 (`requires-python = "==3.13.*"`) |
| Model BiLSTM | TensorFlow 2.22.1, Keras 3.16.0 |
| Model IndoBERT | PyTorch 2.16.0, Transformers 5.27.0, Hugging Face Hub |
| Data & evaluasi | pandas, scikit-learn, NumPy |
| Visualisasi | Matplotlib, Plotly |
| Dashboard | Streamlit 1.69.0 |
| Notebook | Jupyter, ipykernel |
| Dependency | Poetry (`poetry.lock`) dan PDM (`pdm.lock`) |
| Lingkungan | VS Code untuk pengembangan aplikasi, Google Colab untuk training model |

Dependency dan versi lengkap ada di [`pyproject.toml`](pyproject.toml).

## Keterbatasan

- **Kelas `neutral` masih sulit diprediksi.** Proporsinya hanya 6,42% data selected, dengan F1 test 23,46% (BiLSTM-Attention) dan 25,09% (IndoBERT). Class weighting membantu model memperhatikan kelas minoritas, tetapi belum cukup membuat performanya setara kelas lain.
- **Label berasal dari rating.** Rating 3 yang dipetakan ke `neutral` bisa saja berisi ulasan yang sebenarnya condong positif atau negatif.
- **Evaluasi masih internal.** Hasil diukur pada test berbasis waktu dan cluster dari dataset yang sama, belum pada data eksternal atau periode yang benar-benar baru.
- **Sumber dan lisensi dataset belum tercatat.** File mentah juga tidak didistribusikan di repositori.
- **Fitur dashboard masih terbatas.** Prediksi batch hanya menerima text area satu ulasan per baris; belum ada unggah CSV atau ekspor hasil.

## Referensi

- Dataset ulasan Spotify lokal (`data/raw/ulasan_com.spotify.music.csv`, tidak dipublikasikan) dan audit preprocessing di [`preprocessing_manifest.json`](data/processed/audit/preprocessing_manifest.json)
- Artefak evaluasi di [`models/bilstm_attention/`](models/bilstm_attention) dan [`models/indobert/`](models/indobert)
- [IndoBERT base p1 — IndoBenchmark](https://huggingface.co/indobenchmark/indobert-base-p1)
- [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/) dan [Transformers](https://huggingface.co/docs/transformers/) untuk checkpoint dan model IndoBERT
- [TensorFlow](https://www.tensorflow.org/) dan [Keras](https://keras.io/) untuk BiLSTM-Attention
- [PyTorch](https://pytorch.org/) untuk training IndoBERT
- [Streamlit](https://docs.streamlit.io/) untuk dashboard

## Kontributor dan Lisensi

**Pengembang:** Siti Miftahul Farihah

GitHub: [@siti-miftahul-farihah](https://github.com/siti-miftahul-farihah)

Repositori ini belum memiliki file `LICENSE` resmi. Metadata `pyproject.toml` memang mencantumkan `license = "MIT"`, tetapi itu belum berarti file lisensi sudah tersedia. Sumber eksternal dan lisensi dataset juga belum tercatat.

---

Dibuat untuk Ujian Akhir Praktikum Machine Learning.
