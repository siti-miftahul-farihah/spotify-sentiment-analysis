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

<a id="teknologi"></a>

## 🛠️ Teknologi yang Digunakan

### Pembelajaran Mendalam

[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)

### Pemrosesan Bahasa Alami

[![IndoBERT](https://img.shields.io/badge/IndoBERT-Model-blue)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![Hugging Face Hub](https://img.shields.io/badge/Hugging%20Face%20Hub-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)

### Pengolahan Data dan Evaluasi

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

### Visualisasi

[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=matplotlib&logoColor=white)](https://matplotlib.org/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

### Pengembangan Web

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CSS](https://img.shields.io/badge/CSS-1572B6?logo=css3&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)

### Lingkungan Pengembangan dan Perangkat

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![VS Code](https://img.shields.io/badge/VS%20Code-007ACC?logo=visualstudiocode&logoColor=white)](https://code.visualstudio.com/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=black)](https://colab.research.google.com/)
[![Poetry](https://img.shields.io/badge/Poetry-60A5FA?logo=poetry&logoColor=white)](https://python-poetry.org/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/)

Dependency dan versi lengkap ada di [`pyproject.toml`](pyproject.toml).

---

<a id="keterbatasan"></a>

## Keterbatasan

- **Kelas `neutral` masih sulit diprediksi.** Proporsinya hanya 6,42% data selected, dengan F1 test 23,46% (BiLSTM-Attention) dan 25,09% (IndoBERT). Class weighting membantu model memperhatikan kelas minoritas, tetapi belum cukup membuat performanya setara kelas lain.
- **Label berasal dari rating.** Rating 3 yang dipetakan ke `neutral` bisa saja berisi ulasan yang sebenarnya condong positif atau negatif.
- **Evaluasi masih internal.** Hasil diukur pada test berbasis waktu dan cluster dari dataset yang sama, belum pada data eksternal atau periode yang benar-benar baru.
- **Sumber dan lisensi dataset belum tercatat.** File mentah juga tidak didistribusikan di repositori.
- **Fitur dashboard masih terbatas.** Prediksi batch hanya menerima text area satu ulasan per baris; belum ada unggah CSV atau ekspor hasil.

---

## 📈 Pengembangan Selanjutnya

Rencana berikut disusun untuk meningkatkan kualitas model dan aplikasi ke depan.

### 🔮 Rencana Fitur

1. **Peningkatan Klasifikasi Sentimen Netral** — Menambah jumlah dan keragaman ulasan netral agar model lebih mampu membedakan sentimen netral dari sentimen positif dan negatif.
2. **Evaluasi Dataset Eksternal** — Menguji performa model menggunakan ulasan Spotify dari sumber atau periode berbeda untuk mengetahui kemampuan generalisasi model.
3. **Kalibrasi Confidence** — Meningkatkan keandalan nilai confidence prediksi, terutama pada ulasan yang memiliki makna ambigu.
4. **Pengembangan Preprocessing Teks** — Menangani bahasa informal, singkatan, variasi ejaan, emoji, dan istilah sehari-hari dalam bahasa Indonesia.
5. **Riwayat Prediksi** — Menambahkan penyimpanan hasil prediksi agar pengguna dapat melihat kembali riwayat analisis.
6. **Unggah dan Ekspor CSV** — Memungkinkan pengguna mengunggah dataset ulasan dan mengunduh hasil prediksi batch.
7. **Optimasi Model** — Mengeksplorasi kompresi dan optimasi model untuk mengurangi waktu inferensi serta kebutuhan memori, khususnya pada IndoBERT.

### 🔬 Arah Penelitian

- Membandingkan berbagai model bahasa Indonesia untuk klasifikasi sentimen.
- Mengkaji strategi penanganan ketidakseimbangan kelas dan pengaruhnya terhadap performa kelas minoritas.
- Mengeksplorasi mekanisme attention dan arsitektur recurrent alternatif.
- Menguji ketahanan model terhadap teks tidak baku, bahasa informal, dan variasi ejaan.
- Membandingkan kecepatan inferensi, penggunaan memori, dan performa prediksi dari berbagai arsitektur model.

---

<a id="referensi"></a>

## 📚 Referensi

### Artefak Proyek

- Audit preprocessing: [`data/processed/audit/preprocessing_manifest.json`](data/processed/audit/preprocessing_manifest.json)
- Artefak evaluasi BiLSTM-Attention: [`models/bilstm_attention/`](models/bilstm_attention/)
- Artefak evaluasi IndoBERT: [`models/indobert/`](models/indobert/)

### Arsitektur Model

- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation. [Paper](https://doi.org/10.1162/neco.1997.9.8.1735)
- Schuster, M., & Paliwal, K. K. (1997). *Bidirectional Recurrent Neural Networks*. IEEE Transactions on Signal Processing. [Paper](https://doi.org/10.1109/78.650093)
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR. [Paper](https://arxiv.org/abs/1409.0473)
- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS. [Paper](https://arxiv.org/abs/1706.03762)
- Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT. [Paper](https://arxiv.org/abs/1810.04805)

### Model Pralatih

- IndoBenchmark. *IndoBERT Base P1*. Hugging Face. [Halaman Model](https://huggingface.co/indobenchmark/indobert-base-p1)
- Wilie, B., et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. arXiv. [Paper](https://arxiv.org/abs/2009.01299)

### Dokumentasi dan Perangkat

- [Dokumentasi TensorFlow](https://www.tensorflow.org/)
- [Dokumentasi Keras](https://keras.io/)
- [Dokumentasi PyTorch](https://pytorch.org/docs/)
- [Dokumentasi Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Dokumentasi Scikit-learn](https://scikit-learn.org/stable/)
- [Dokumentasi Streamlit](https://docs.streamlit.io/)
- [Dokumentasi Pandas](https://pandas.pydata.org/docs/)

---

## 👩‍💻 Kontributor

<a id="kontributor-dan-lisensi"></a>

### Pengembang Proyek

**Siti Miftahul Farihah** — Pengembang Machine Learning dan Aplikasi Web

- Institusi: Universitas Muhammadiyah Malang
- Mata Kuliah: Machine Learning (UAP)
- GitHub: [@siti-miftahul-farihah](https://github.com/siti-miftahul-farihah)

Tanggung jawab proyek meliputi eksplorasi dan preprocessing dataset, pengembangan serta pelatihan model BiLSTM-Attention dan IndoBERT, evaluasi model, pengembangan pipeline inferensi, pembuatan dashboard Streamlit, dan dokumentasi proyek.

---

## 📝 Lisensi

Repositori ini belum menyertakan berkas `LICENSE` resmi. Metadata `pyproject.toml` memang mencantumkan `license = "MIT"`, tetapi belum ada berkas lisensi resmi yang menegaskan ketentuan tersebut.

Dataset yang digunakan selama pengembangan tidak didistribusikan melalui repositori ini. Ketentuan lisensi dari sumber asli dataset belum dapat dipastikan.

Library pihak ketiga, model pralatih, dan sumber daya eksternal lainnya tetap mengikuti ketentuan lisensi masing-masing.

---

## 🙏 Ucapan Terima Kasih

- Mata Kuliah Machine Learning dan Laboratorium Informatika Universitas Muhammadiyah Malang.
- Pengembang TensorFlow, Keras, dan PyTorch atas penyediaan framework pembelajaran mendalam.
- IndoBenchmark atas model IndoBERT pralatih.
- Hugging Face atas penyediaan platform penyimpanan model dan library Transformers.
- Para pengembang dan komunitas Python, Pandas, NumPy, Scikit-learn, dan Streamlit.
- Komunitas open-source yang menyediakan berbagai perangkat dan sumber pembelajaran.

---

## 📞 Kontak

### Tautan Proyek

- **Repositori:** [Spotify Sentiment Analysis di GitHub](https://github.com/siti-miftahul-farihah/spotify-sentiment-analysis)
- **Demo Aplikasi:** [Spotify Sentiment Analysis di Streamlit Cloud](https://spotify-sentiment-analysis-smf.streamlit.app)
- **Pengembang:** [Siti Miftahul Farihah di GitHub](https://github.com/siti-miftahul-farihah)

---

### ⭐ Berikan Star pada repositori ini jika proyek ini bermanfaat!

Dibuat untuk Ujian Akhir Praktikum Machine Learning — Universitas Muhammadiyah Malang.

---

## 📊 Statistik Singkat

| **Metrik** | **Nilai** |
|---|---:|
| Dataset Mentah | 100.000 ulasan |
| Dataset Terpilih | 60.814 ulasan |
| Dataset Dibuang | 39.186 ulasan |
| Data Training | 32.264 |
| Data Validation | 15.209 |
| Data Testing | 13.341 |
| Jumlah Kelas Sentimen | 3 |
| Jumlah Model | 2 |
| Akurasi Test Terbaik | 83,49% (IndoBERT) |
| Macro-F1 Test Terbaik | 65,20% (IndoBERT) |
| Parameter BiLSTM-Attention | 1.587.715 |
| Parameter IndoBERT | 124.443.651 |
| Dashboard | Streamlit |

---

**Terakhir Diperbarui:** Desember 2026
