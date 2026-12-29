# Spotify Sentiment Analysis

Klasifikasi sentimen ulasan aplikasi Spotify berbahasa Indonesia ke dalam tiga kelas: `negative`, `neutral`, dan `positive`. Proyek ini membandingkan **BiLSTM-Attention** dan **IndoBERT**, mulai dari eksplorasi data, preprocessing, pelatihan, evaluasi, hingga aplikasi Streamlit untuk prediksi sentimen dan eksplorasi hasil evaluasi.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.27.0-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)

> **Ringkasan proyek:** 100.000 ulasan mentah diseleksi menjadi 60.814 ulasan, kemudian dibagi secara temporal berbasis cluster menjadi train, validation, dan test. Model terbaik pada test adalah **IndoBERT** dengan **Accuracy 83,49%** dan **Macro-F1 65,20%**.

---

## Daftar Isi

- [Pendahuluan](#pendahuluan)
- [Dataset dan Sumber](#dataset-dan-sumber)
- [Tahapan Preprocessing dan Pembagian Data](#tahapan-preprocessing-dan-pembagian-data)
- [Arsitektur dan Konfigurasi Model](#arsitektur-dan-konfigurasi-model)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Analisis Kesalahan](#analisis-kesalahan)
- [Perbandingan Model](#perbandingan-model)
- [Fitur Aplikasi Streamlit](#fitur-aplikasi-streamlit)
- [Instalasi dan Menjalankan Aplikasi](#instalasi-dan-menjalankan-aplikasi)
- [Panduan Penggunaan](#panduan-penggunaan)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Alur Notebook dan Reproduksi](#alur-notebook-dan-reproduksi)
- [Keterbatasan dan Pengembangan Selanjutnya](#keterbatasan-dan-pengembangan-selanjutnya)
- [Referensi](#referensi)
- [Kontributor dan Lisensi](#kontributor-dan-lisensi)
- [Status Repositori dan Deployment](#status-repositori-dan-deployment)
- [Quick Stats](#quick-stats)

---

## Pendahuluan

Ulasan pengguna mengandung informasi sentimen yang lebih kaya daripada rating bintang saja. Namun, ulasan Spotify memiliki tantangan berupa ketidakseimbangan kelas, duplikasi dan kemiripan teks, konflik label, serta kelas `neutral` yang jumlahnya jauh lebih sedikit. Proyek ini membangun alur klasifikasi sentimen yang terdokumentasi dan dapat direproduksi untuk menjawab tantangan tersebut.

Proyek ini disusun sebagai dokumentasi **Ujian Akhir Praktikum (UAP)** pada bidang *machine learning* dengan fokus klasifikasi sentimen teks berbahasa Indonesia. Pengembang proyek adalah **Siti Miftahul Farihah**.

### Tujuan

- Melakukan EDA pada dataset ulasan mentah untuk memahami distribusi rating, label, duplikasi, dan kualitas data.
- Menghasilkan dataset preprocessing yang bersih dan konsisten, dengan integritas cluster terjaga antar-split.
- Membandingkan model *deep learning* **BiLSTM-Attention** dan model *transformer* **IndoBERT** pada data yang sama.
- Mengevaluasi kedua model pada validation dan test menggunakan Accuracy, Macro-F1, Weighted-F1, metrik per kelas, dan confusion matrix.
- Mengintegrasikan model ke aplikasi Streamlit untuk prediksi satu ulasan, prediksi batch, dan visualisasi hasil evaluasi.

### Project Highlights

- **100.000 ulasan mentah** diseleksi menjadi **60.814 ulasan** melalui normalisasi teks, pembersihan placeholder, deduplikasi exact, dan deduplikasi near-duplicate berbasis MinHash–LSH.
- **Split temporal berbasis cluster** mencegah satu cluster ulasan yang sama muncul di lebih dari satu split.
- Dua arsitektur dibandingkan: **BiLSTM-Attention** dengan 1.587.715 parameter dan **IndoBERT** (`indobenchmark/indobert-base-p1`) dengan 124.443.651 parameter.
- Seluruh metrik, classification report, confusion matrix, prediksi, riwayat pelatihan, dan kurva training tersimpan sebagai artefak di folder `models/`.
- Aplikasi Streamlit menyediakan empat halaman: **Ringkasan**, **Prediksi Sentimen**, **Prediksi Batch**, dan **Evaluasi Model**.
- Model **IndoBERT** menjadi pilihan utama di aplikasi karena memiliki metrik test tertinggi, dengan **BiLSTM-Attention** sebagai alternatif yang lebih ringan.

---

## Dataset dan Sumber

### Informasi Dataset

| Atribut | Keterangan |
|---|---|
| Nama file | `data/raw/ulasan_com.spotify.music.csv` (tidak didistribusikan di repositori publik) |
| Jumlah baris | 100.000 ulasan |
| Jumlah kolom | 6 kolom |
| Kolom | `Nama User`, `Ulasan`, `Rating`, `Tanggal`, `Likes`, `Versi App` |
| Periode ulasan | 23 Mei 2024 – 31 Desember 2025 |
| Format | CSV |
| SHA-256 | `acf050c69826c183b727f8ff2e75dfff530fd77fba9317e756c4759a38f76752` |
| Sumber eksternal | Tidak tercatat di repositori maupun notebook; file mentah lokal berfungsi sebagai sumber data proyek |

Kolom teks yang menjadi input model adalah `Ulasan`. Label sentimen diturunkan dari kolom `Rating`, sedangkan metadata lain tidak digunakan sebagai fitur prediksi.

### Distribusi Label

Pemetaan rating ke label sentimen:

| Rating | Label | ID label | Jumlah | Proporsi |
|---:|---|---:|---:|---:|
| 1–2 | `negative` | 0 | 19.689 | 19,69% |
| 3 | `neutral` | 1 | 4.641 | 4,64% |
| 4–5 | `positive` | 2 | 75.670 | 75,67% |
| **Total** | — | — | **100.000** | **100,00%** |

Distribusi mentah sangat tidak seimbang: kelas `positive` mendominasi dengan 75,67% data, sedangkan kelas `neutral` hanya 4,64%.

### Temuan EDA

- Kolom `Versi App` memiliki **27.702 nilai hilang (27,70%)**; lima kolom lainnya tidak memiliki nilai hilang.
- Terdapat **29.845 baris duplikat teks persis**; dari 100.000 baris hanya tersedia **70.155 teks unik**.
- Panjang teks ulasan bervariasi, sehingga diperlukan batas minimum token pada preprocessing dan batas panjang sequence pada model.
- Kelas `neutral` sangat minoritas dan berpotensi sulit dipelajari; hal ini terlihat kembali pada hasil evaluasi per kelas.
- Detail EDA dan visualisasinya tersedia di [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

---

## Tahapan Preprocessing dan Pembagian Data

Pipeline preprocessing diimplementasikan di [`src/preprocessing.py`](src/preprocessing.py) dan menghasilkan artefak audit di `data/processed/audit/`. Seluruh konfigurasi dan hash keluaran tercatat di [`data/processed/audit/preprocessing_manifest.json`](data/processed/audit/preprocessing_manifest.json).

### Alur Pipeline

```text
Ulasan mentah (100.000 baris)
    ↓
Normalisasi teks: Unicode NFKC, case folding, non-alfanumerik → spasi, strip
    ↓
Pembersihan placeholder dan teks dengan < 2 token
    ↓
Pemetaan rating ke label sentimen
    ↓
Deduplikasi exact berbasis teks ternormalisasi
    ↓
Deduplikasi near-duplicate dengan MinHash–LSH (ambang Jaccard 0,85)
    ↓
Selected (60.814 baris) dan dropped (39.186 baris)
    ↓
Split temporal berbasis cluster_anchor_date (train / validation / test)
```

### Konfigurasi Utama

| Tahap | Konfigurasi |
|---|---|
| Normalisasi teks | Unicode NFKC; *case folding*; karakter di luar `[0-9a-z]` diganti spasi; spasi awal/akhir dihapus |
| Panjang minimum | 2 token setelah normalisasi |
| Placeholder | String placeholder seperti `tes`, `test`, `ok`, `ya`, `tidak`, `-`, `0`, dan nilai sejenis; daftar lengkap ada di manifest |
| Deduplikasi exact | Teks dengan bentuk normalisasi sama dikelompokkan. Grup berkonflik label dibuang seluruhnya; grup konsisten diwakili satu baris |
| Deduplikasi near-duplicate | MinHash 16 hash, shingle 5 karakter tanpa spasi, LSH 4 band × 4 baris, *single-linkage union-find*, ambang Jaccard 0,85. Cluster berkonflik label dibuang seluruhnya; cluster konsisten diwakili satu baris |
| Label mapping | `negative=0`, `neutral=1`, `positive=2` |
| Dasar split | `cluster_anchor_date` = tanggal ulasan maksimum dalam cluster; satu cluster tidak terpecah ke beberapa split |

Rincian konfigurasi MinHash–LSH: 16 fungsi hash, 4 band, 4 baris per band, dan pengujian Jaccard integer `20 × intersection ≥ 17 × union`. Implementasi tidak menggunakan `hash()` bawaan Python, melainkan hash deterministik berbasis SHA-256/BLAKE2b.

### Hasil Seleksi dan Pembagian Data

| Status | Jumlah baris | Proporsi dari data mentah |
|---|---:|---:|
| Data mentah | 100.000 | 100,00% |
| Selected | 60.814 | 60,81% |
| Dropped | 39.186 | 39,19% |

Audit membagi 39.186 baris dropped ke dalam tiga kelompok final:

- **32.335 baris** dieliminasi sebelum tahap kanonikalisasi: 3.357 placeholder, 24.022 baris dalam 474 grup konflik label exact, dan 4.956 baris dengan kurang dari 2 token.
- **6.580 baris** diringkas ke satu perwakilan: 5.639 duplikat exact dan 941 baris redundan near-duplicate pada cluster berlabel konsisten.
- **271 baris** dari 70 cluster near-duplicate campuran label dikeluarkan seluruhnya: 171 perwakilan konflik label near-duplicate dan 100 duplikat exact di dalam cluster tersebut.

Jumlah ketiga kelompok tersebut adalah **39.186 dropped**, sehingga tersisa **60.814 selected** dari 100.000 baris mentah.

Pembagian data final:

| Split | Rentang `cluster_anchor_date` | Total | Negative | Neutral | Positive | Proporsi |
|---|---|---:|---:|---:|---:|---:|
| Train | s.d. 2025-03-31 | 32.264 | 9.691 | 2.142 | 20.431 | 53,05% |
| Validation | 2025-04-01 s.d. 2025-08-31 | 15.209 | 3.547 | 907 | 10.755 | 25,01% |
| Test | mulai 2025-09-01 | 13.341 | 3.655 | 854 | 8.832 | 21,94% |
| **Total** | — | **60.814** | **16.893** | **3.903** | **40.018** | **100,00%** |

File split disimpan di `data/processed/splits/` dengan kolom `review_id`, `text`, `label`, `label_id`, dan `cluster_id`. Preprocessing dan split dibekukan sebelum training; setelah pembekuan tersebut, data test hanya digunakan untuk evaluasi akhir model.

> **Catatan metodologis:** penghapusan konflik label menggunakan label dari seluruh dataset, termasuk periode validation dan test. Karena itu, test merupakan *retrospective cluster-based holdout* setelah pembersihan global, bukan evaluasi prospektif terhadap data yang benar-benar belum pernah terlihat pada tahap pembersihan. Detailnya tercatat di `preprocessing_manifest.json`.

---

## Arsitektur dan Konfigurasi Model

Kedua model menggunakan data train, validation, dan test yang sama. Bobot kelas dihitung hanya dari train tanpa oversampling atau augmentasi tambahan.

### 1. BiLSTM-Attention

Model TensorFlow/Keras dengan **1.587.715 parameter**. Implementasi layer attention berada di [`src/attention.py`](src/attention.py).

```text
token_ids (batch, 64)
    ↓
Embedding (128 dimensi, trainable)
    ↓
SpatialDropout (0.25)
    ↓
BiLSTM (64 unit per arah, concat, dropout 0.20)
    ↓
TemporalAdditiveAttention (64 unit, padding mask eksplisit)
    ↓
Dropout (0.30)
    ↓
Dense (3 kelas, softmax)
```

| Komponen | Konfigurasi |
|---|---|
| Tokenizer | Whitespace, dilatih hanya pada train |
| Vocabulary | 11.564 token; minimum frekuensi 2; maksimum vocabulary 15.000 |
| Sequence | Maksimum 64 token; padding dan truncation di akhir (*post*) |
| Embedding | 128 dimensi; dapat dilatih; token padding dimask |
| Attention | `TemporalAdditiveAttention` 64 unit dengan padding mask dari `token_ids != 0` |
| Optimizer | Adam, `learning_rate=0.001`, `clipnorm=1.0` |
| Loss | `SparseCategoricalCrossentropy` |
| Batch size | 32 |
| Maksimum epoch | 20 |
| Early stopping | Memantau `val_macro_f1`; patience 4; `min_delta=0.002`; memulihkan bobot terbaik |
| Epoch tercatat | 5 epoch; model terbaik berasal dari **epoch 1** dengan Validation Macro-F1 **60,95%** |
| Artefak model | `models/bilstm_attention/best_model.keras` (checkpoint tidak didistribusikan di repositori publik) |
| Konfigurasi lengkap | [`models/bilstm_attention/config.json`](models/bilstm_attention/config.json) |
| Notebook | [`notebooks/03_bilstm_attention.ipynb`](notebooks/03_bilstm_attention.ipynb) |

### 2. IndoBERT

Model PyTorch/Hugging Face dengan **124.443.651 parameter**. Backbone yang digunakan adalah `indobenchmark/indobert-base-p1` dengan `AutoModelForSequenceClassification` untuk 3 kelas.

```text
Ulasan berbahasa Indonesia
    ↓
Tokenizer IndoBERT (maks. 128 token; padding dan truncation)
    ↓
IndoBERT base p1 — AutoModelForSequenceClassification (num_labels=3)
    ↓
Softmax → probabilitas negative / neutral / positive
```

| Komponen | Konfigurasi |
|---|---|
| Backbone | `indobenchmark/indobert-base-p1` |
| Arsitektur | `AutoModelForSequenceClassification` (3 label) |
| Tokenizer | `BertTokenizer`; vocabulary 30.521 token |
| Sequence | Maksimum 128 token; padding ke `max_length`; truncation aktif |
| Optimizer | AdamW; `learning_rate=2e-5`; weight decay 0.01; warmup 10%; `max_grad_norm=1.0` |
| Batch | Train 16 dengan gradient accumulation 2 (effective batch size 32); eval 32 |
| Presisi | Mixed precision fp16 saat CUDA tersedia; fp32 di CPU |
| Loss | `CrossEntropyLoss` dengan class weights |
| Maksimum epoch | 5 |
| Early stopping | Memantau `val_macro_f1`; patience 2; `min_delta=0.002`; memulihkan bobot terbaik |
| Epoch tercatat | 5 epoch; model terbaik berasal dari **epoch 4** dengan Validation Macro-F1 **65,29%** |
| Artefak model | `models/indobert/best_model/` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`; folder checkpoint tidak didistribusikan di repositori publik) |
| Konfigurasi lengkap | [`models/indobert/config.json`](models/indobert/config.json) |
| Ringkasan training | [`models/indobert/training_summary.json`](models/indobert/training_summary.json) |
| Notebook | [`notebooks/04_indobert.ipynb`](notebooks/04_indobert.ipynb) |

### Class Weights

Bobot kelas sama untuk kedua model dan dihitung hanya dari data train:

| Kelas | Bobot |
|---|---:|
| `negative` | 1,1098 |
| `neutral` | 5,0209 |
| `positive` | 0,5264 |

Bobot kelas `neutral` paling besar untuk mengompensasi jumlahnya yang jauh lebih sedikit. Detail perhitungan tersimpan di `models/bilstm_attention/class_weights.json` dan `models/indobert/class_weights.json`.

---

## Hasil Evaluasi

Sumber metrik: [`models/bilstm_attention/metrics_validation.json`](models/bilstm_attention/metrics_validation.json), [`models/bilstm_attention/metrics_test.json`](models/bilstm_attention/metrics_test.json), [`models/indobert/metrics_validation.json`](models/indobert/metrics_validation.json), dan [`models/indobert/metrics_test.json`](models/indobert/metrics_test.json).

### Metrik Utama

| Model | Split | Sampel | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| BiLSTM-Attention | Validation | 15.209 | 76,77% | 61,00% | 65,67% | 60,95% | 80,25% |
| BiLSTM-Attention | Test | 13.341 | 76,31% | 62,10% | 65,67% | 61,65% | 79,68% |
| **IndoBERT** | Validation | 15.209 | **84,52%** | **64,30%** | **66,58%** | **65,29%** | **85,13%** |
| **IndoBERT** | Test | 13.341 | **83,49%** | **64,54%** | **66,15%** | **65,20%** | **84,14%** |

Pada test, IndoBERT lebih tinggi daripada BiLSTM-Attention sebesar **+7,17 poin persentase Accuracy**, **+3,55 poin persentase Macro-F1**, dan **+4,46 poin persentase Weighted-F1**.

### Performa per Kelas (Test)

| Model | Kelas | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| BiLSTM-Attention | `negative` | 74,92% | 73,21% | 74,06% | 3.655 |
| BiLSTM-Attention | `neutral` | 16,13% | 42,97% | 23,46% | 854 |
| BiLSTM-Attention | `positive` | 95,25% | 80,82% | 87,44% | 8.832 |
| IndoBERT | `negative` | 77,07% | 79,37% | 78,20% | 3.655 |
| IndoBERT | `neutral` | 22,36% | 28,57% | 25,09% | 854 |
| IndoBERT | `positive` | 94,19% | 90,50% | 92,31% | 8.832 |

Laporan klasifikasi lengkap tersedia dalam format CSV, JSON, dan TXT:

| Model | Validation | Test |
|---|---|---|
| BiLSTM-Attention | [CSV](models/bilstm_attention/classification_report_validation.csv) · [JSON](models/bilstm_attention/classification_report_validation.json) · [TXT](models/bilstm_attention/classification_report_validation.txt) | [CSV](models/bilstm_attention/classification_report_test.csv) · [JSON](models/bilstm_attention/classification_report_test.json) · [TXT](models/bilstm_attention/classification_report_test.txt) |
| IndoBERT | [CSV](models/indobert/classification_report_validation.csv) · [JSON](models/indobert/classification_report_validation.json) · [TXT](models/indobert/classification_report_validation.txt) | [CSV](models/indobert/classification_report_test.csv) · [JSON](models/indobert/classification_report_test.json) · [TXT](models/indobert/classification_report_test.txt) |

### Kurva Training

Kurva di bawah berasal dari artefak PNG yang dihasilkan notebook pelatihan dan digunakan juga oleh halaman **Evaluasi Model**.

<details open>
<summary><strong>BiLSTM-Attention</strong> — Loss dan Validation Macro-F1 per epoch</summary>

![Kurva training BiLSTM-Attention](models/bilstm_attention/learning_curves.png)

</details>

<details>
<summary><strong>IndoBERT</strong> — Loss dan Validation Macro-F1 per epoch</summary>

![Kurva training IndoBERT](models/indobert/learning_curves.png)

</details>

### Confusion Matrix

Baris menunjukkan label aktual dan kolom menunjukkan label prediksi dengan urutan `negative`, `neutral`, `positive`.

<details open>
<summary><strong>BiLSTM-Attention — Test</strong></summary>

![Confusion matrix BiLSTM-Attention test](models/bilstm_attention/confusion_matrix_test.png)

</details>

<details>
<summary><strong>BiLSTM-Attention — Validation</strong></summary>

![Confusion matrix BiLSTM-Attention validation](models/bilstm_attention/confusion_matrix_validation.png)

</details>

<details open>
<summary><strong>IndoBERT — Test</strong></summary>

![Confusion matrix IndoBERT test](models/indobert/confusion_matrix_test.png)

</details>

<details>
<summary><strong>IndoBERT — Validation</strong></summary>

![Confusion matrix IndoBERT validation](models/indobert/confusion_matrix_validation.png)

</details>

Nilai mentah confusion matrix tersedia dalam format CSV di `models/<model>/confusion_matrix_<split>.csv` dan di dalam file `metrics_<split>.json`.

### Tafsiran Hasil

- **IndoBERT lebih tinggi pada seluruh metrik utama di validation dan test**, termasuk Accuracy, Macro-F1, Weighted-F1, Macro Precision, Macro Recall, dan F1 kelas `neutral`.
- **Macro-F1 kedua model jauh di bawah Accuracy dan Weighted-F1** karena distribusi kelas tidak seimbang dan kelas `positive` mendominasi data.
- Kelas `neutral` hanya mencakup **6,42%** data selected, **5,96%** data validation (907 dari 15.209), dan **6,40%** data test (854 dari 13.341).
- Pada test, F1 kelas `neutral` adalah **23,46%** untuk BiLSTM-Attention dan **25,09%** untuk IndoBERT. Pada validation, F1 `neutral` masing-masing **22,86%** dan **25,98%**.
- BiLSTM-Attention memiliki **recall `neutral` lebih tinggi** (42,97% vs 28,57% pada test), sedangkan IndoBERT memiliki **precision dan F1 `neutral` lebih tinggi**.

---

## Analisis Kesalahan

Jumlah prediksi benar dan salah pada test dihitung dari metrik aktual:

| Model | Prediksi benar | Prediksi salah | Total test |
|---|---:|---:|---:|
| BiLSTM-Attention | 10.181 | 3.160 | 13.341 |
| IndoBERT | 11.138 | 2.203 | 13.341 |

Rincian kesalahan off-diagonal pada test:

| Model | Neg → Neu | Neg → Pos | Neu → Neg | Neu → Pos | Pos → Neg | Pos → Neu | Total salah |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-Attention | 747 | 232 | 363 | 124 | 533 | **1.161** | 3.160 |
| IndoBERT | 465 | 289 | 406 | 204 | 457 | 382 | 2.203 |

Pola kesalahan utama:

- **BiLSTM-Attention** paling sering memprediksi ulasan `positive` sebagai `neutral` (1.161 kesalahan). Sebaliknya, hanya 367 dari 854 ulasan `neutral` yang dikenali dengan benar, sehingga recall `neutral` lebih tinggi tetapi precision-nya sangat rendah (16,13%).
- **IndoBERT** lebih seimbang dalam mengenali `neutral`: 244 dari 854 benar, dengan 406 `neutral` diprediksi `negative` dan 204 diprediksi `positive`. Precision `neutral` meningkat menjadi 22,36%, tetapi recall-nya turun menjadi 28,57%.
- Kesalahan dominan kedua model melibatkan kelas `neutral`, baik sebagai label aktual yang salah diklasifikasikan maupun sebagai label prediksi untuk ulasan non-netral.
- Keterbatasan ini konsisten dengan jumlah data `neutral` yang sedikit, batas sentimen yang ambigu, dan label `neutral` yang dipetakan dari rating 3. Class weighting membantu model memperhatikan kelas minoritas, tetapi belum cukup membuat performa `neutral` setara dengan kelas lain.

---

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
| Kekuatan utama | Lebih ringan; recall `neutral` lebih tinggi; arsitektur kustom dengan attention | Metrik keseluruhan dan F1 semua kelas lebih tinggi; precision `neutral` lebih baik |
| Kelemahan utama | Banyak `positive` diprediksi `neutral`; precision `neutral` rendah | Recall `neutral` lebih rendah; artefak jauh lebih besar dan membutuhkan stack PyTorch/Transformers |
| Penggunaan yang disarankan | Alternatif efisien atau pembanding arsitektur | **Model utama/default** untuk akurasi terbaik |

**Pemilihan model:**

- **Default aplikasi: IndoBERT**, karena mencatat Accuracy, Macro-F1, Weighted-F1, dan F1 `neutral` tertinggi pada validation dan test.
- **Alternatif ringan: BiLSTM-Attention**, karena checkpoint berukuran 19,1 MB (18,2 MiB), sekitar 26 kali lebih kecil dibandingkan checkpoint IndoBERT (497,8 MB / 474,7 MiB), dan memiliki recall `neutral` lebih tinggi.
- Kedua model masih memiliki keterbatasan pada kelas `neutral`; peningkatan kualitas data dan evaluasi tambahan tetap diperlukan sebelum penggunaan di luar dataset internal.

---

## Fitur Aplikasi Streamlit

Aplikasi utama berada di [`app/streamlit_app.py`](app/streamlit_app.py). Tampilan menggunakan konfigurasi halaman Streamlit, CSS kustom di dalam file aplikasi, serta Plotly untuk visualisasi evaluasi. Aplikasi membaca artefak proyek secara langsung dan telah diuji pada keempat halamannya.

| Halaman | Fungsi utama |
|---|---|
| **Ringkasan** | Menampilkan KPI dataset, distribusi sentimen, komposisi split, ringkasan model, dan perbandingan metrik utama |
| **Prediksi Sentimen** | Memprediksi satu ulasan dengan pilihan model IndoBERT atau BiLSTM-Attention |
| **Prediksi Batch** | Memprediksi banyak ulasan sekaligus, satu ulasan per baris |
| **Evaluasi Model** | Menampilkan tabel metrik, grafik perbandingan, classification report, confusion matrix, dan kurva training |

### Ringkasan

- Hero dan navigasi cepat ke halaman prediksi serta evaluasi.
- KPI ulasan mentah, ulasan terpilih beserta jumlah yang dieliminasi, jumlah kelas sentimen, dan jumlah model.
- Donut chart distribusi sentimen data selected dan komposisi pembagian train, validation, dan test.
- Kartu ringkasan kedua model dengan framework, panjang sequence, Test Macro-F1, dan Test Accuracy.
- Tabel perbandingan Validation Accuracy, Validation Macro-F1, Test Accuracy, Test Macro-F1, Test Weighted-F1, dan F1 `neutral` Test.

### Prediksi Sentimen

- Memilih model melalui tombol radio; **IndoBERT** menjadi pilihan default.
- Memasukkan satu ulasan pada text area, lalu menekan **Analisis sentimen**.
- Menampilkan label sentimen, tingkat keyakinan, distribusi probabilitas `negative`, `neutral`, dan `positive`, serta kutipan ulasan.
- Input kosong atau hanya whitespace ditolak dengan pesan `Ulasan belum diisi.` tanpa menampilkan traceback.
- Predictor dimuat secara *lazy* saat pertama dibutuhkan dan disimpan dalam cache registry untuk permintaan berikutnya.

### Prediksi Batch

- Memasukkan daftar ulasan pada text area dengan format **satu ulasan per baris**; pemisah koma atau unggah CSV belum didukung.
- Daftar kosong ditolak dengan pesan `Daftar ulasan masih kosong.`
- Baris kosong atau hanya spasi ditolak dengan pesan yang menyebut nomor baris terkait.
- Hasil menampilkan ringkasan jumlah total dan jumlah per sentimen, diikuti tabel berisi nomor, teks ulasan, sentimen, keyakinan, serta probabilitas ketiga kelas.
- Hasil prediksi tunggal dan batch untuk ulasan yang sama konsisten.

### Evaluasi Model

- Kartu insight untuk Macro-F1 test, Accuracy test, dan F1 `neutral` test.
- Tabel metrik validation dan test untuk kedua model.
- Dua grafik batang perbandingan IndoBERT dan BiLSTM-Attention untuk split validation dan test.
- Kontrol model (default IndoBERT) dan split evaluasi (default Test). Detail per model menampilkan classification report, confusion matrix Plotly, loss per epoch, dan Validation Macro-F1 per epoch.
- Expander **File evaluasi (PNG & CSV)** menyediakan learning curves, confusion matrix PNG, dan classification report CSV dari artefak tersimpan.

Saat ini aplikasi belum menyediakan unggah berkas, ekspor hasil prediksi, autentikasi, atau halaman pengaturan terpisah.

---

## Instalasi dan Menjalankan Aplikasi

### Prasyarat

- **Python 3.13.x** (environment pengujian menggunakan Python 3.13.17; `requires-python = "==3.13.*"`).
- **PDM** untuk instalasi berbasis `pyproject.toml` dan `pdm.lock`, atau `pip` jika memakai daftar dependency manual.
- Artefak ringan yang tersedia di repositori:
  - `data/processed/audit/preprocessing_manifest.json`
  - `models/bilstm_attention/`: `config.json`, metrik, classification report, history, `vocabulary.json`, dan gambar evaluasi
  - `models/indobert/`: `config.json`, `training_summary.json`, metrik, classification report, history, dan gambar evaluasi
- Checkpoint model yang perlu disediakan terpisah di luar Git: `models/bilstm_attention/best_model.keras` serta folder `models/indobert/best_model/` (termasuk `model.safetensors`, `tokenizer.json`, dan `tokenizer_config.json`).
- Ruang penyimpanan yang cukup untuk dependency dan checkpoint. Checkpoint IndoBERT berukuran 497,8 MB (474,7 MiB); checkpoint BiLSTM-Attention 19,1 MB (18,2 MiB).
- Koneksi internet diperlukan untuk mengunduh dependency jika belum tersedia di cache. Pelatihan ulang IndoBERT juga memerlukan model `indobenchmark/indobert-base-p1` bila belum ada di cache; inferensi lokal membaca checkpoint dari folder proyek.

### Langkah Instalasi

Jalankan perintah dari root proyek `spotify-sentiment-analysis`.

**1. Instal PDM (jika belum tersedia):**

```bash
python -m pip install pdm
```

**2. Pasang dependency dari lockfile proyek:**

```bash
pdm install
```

**3. Pastikan artefak tersedia:**

```text
data/processed/audit/preprocessing_manifest.json
models/bilstm_attention/best_model.keras
models/bilstm_attention/config.json
models/bilstm_attention/metrics_validation.json
models/bilstm_attention/metrics_test.json
models/indobert/best_model/config.json
models/indobert/best_model/model.safetensors
models/indobert/best_model/tokenizer.json
models/indobert/best_model/tokenizer_config.json
models/indobert/config.json
```

Data mentah, file split CSV, dan predictions CSV tidak dibaca langsung oleh halaman prediksi, tetapi dataset dan split tetap diperlukan untuk reproduksi pipeline dan analisis. Jika artefak model atau file evaluasi tidak lengkap, halaman terkait akan menampilkan pesan error; pada halaman prediksi, pengguna diminta memastikan folder `models/` lengkap. Saat proyek diperoleh melalui clone repositori, artefak ringan (config, metrik, laporan, history, dan gambar evaluasi) sudah tersedia, sedangkan checkpoint, dataset mentah, file split, predictions CSV, dan arsip ZIP perlu disediakan terpisah karena diabaikan oleh `.gitignore`.

**Alternatif tanpa PDM**, setelah virtual environment aktif dan modul `pip` tersedia di environment tersebut:

```bash
python -m pip install "tensorflow==2.22.1" "torch==2.16.0" "transformers==5.27.0" "pandas>=3.1.2" "scikit-learn>=1.10.0" "matplotlib>=3.11.2" "streamlit>=1.69.0" "jupyter>=1.1.1" "ipykernel>=7.4.0" "plotly>=7.3.0"
```

### Menjalankan Aplikasi

Dengan PDM:

```bash
pdm run streamlit run app/streamlit_app.py
```

Atau jika environment sudah aktif dan Streamlit tersedia langsung di PATH:

```bash
streamlit run app/streamlit_app.py
```

Buka `http://localhost:8501` pada browser. Proyek ini tidak memiliki folder `.streamlit/`; konfigurasi halaman dan tema didefinisikan di dalam `app/streamlit_app.py`.

---

## Panduan Penggunaan

### Alur Penggunaan Web

1. Buka aplikasi dan lihat halaman **Ringkasan** untuk memahami dataset, split, model, dan metrik utama.
2. Pilih **Prediksi Sentimen** di sidebar.
3. Pilih model **IndoBERT** atau **BiLSTM-Attention**, masukkan satu ulasan Spotify berbahasa Indonesia, lalu klik **Analisis sentimen**.
4. Baca label sentimen, tingkat keyakinan, dan distribusi probabilitas yang ditampilkan.
5. Untuk beberapa ulasan, buka **Prediksi Batch**, pilih model, tempel ulasan dengan format satu ulasan per baris, lalu klik **Jalankan prediksi batch**.
6. Buka **Evaluasi Model** untuk membandingkan metrik validation/test, melihat classification report, confusion matrix, dan kurva training per model.

Contoh input untuk prediksi tunggal:

```text
Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.
```

Contoh input untuk prediksi batch (setiap baris adalah satu ulasan):

```text
Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.
Aplikasi sering crash dan iklan terlalu banyak, sangat mengecewakan.
Aplikasinya biasa saja, ada kelebihan dan kekurangan.
```

### Contoh Prediksi via Python

Modul inference menyediakan registry yang dapat dipanggil langsung dari root proyek:

```python
from src.inference.registry import predict

result = predict(
    "indobert",  # atau "bilstm_attention"
    "Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.",
)

print("Label       :", result.label)
print("Label ID    :", result.label_id)
print("Confidence  :", f"{result.confidence:.2%}")
print("Probabilitas:", result.probabilities)
```

Untuk prediksi batch:

```python
from src.inference.registry import predict_batch

results = predict_batch(
    "bilstm_attention",
    [
        "Aplikasinya sangat bagus, fiturnya lengkap dan mudah digunakan.",
        "Aplikasi sering crash dan iklan terlalu banyak.",
    ],
)
for item in results:
    print(item.label, f"{item.confidence:.2%}")
```

Nama model yang tersedia adalah `bilstm_attention` dan `indobert`. Pemanggilan pertama dapat memerlukan waktu karena checkpoint dan framework dimuat; pemanggilan berikutnya menggunakan predictor yang di-cache oleh registry. Teks kosong atau hanya whitespace, daftar kosong, dan elemen teks yang kosong ditolak dengan `ValueError`; tipe yang salah, termasuk memanggil `predict_batch` dengan satu string, ditolak dengan `TypeError`.

---

## Struktur Proyek

Struktur lokal proyek (tanpa direktori cache lingkungan seperti `.venv` dan `__pycache__`):

```text
spotify-sentiment-analysis/
├── app/
│   └── streamlit_app.py                 # Aplikasi utama Streamlit
├── assets/                              # Belum berisi berkas
├── data/
│   ├── raw/
│   │   └── ulasan_com.spotify.music.csv # Dataset ulasan mentah
│   └── processed/
│       ├── audit/
│       │   ├── label_mapping.json
│       │   ├── preprocessing_manifest.json
│       │   ├── spotify_clusters.csv
│       │   ├── spotify_dropped.csv
│       │   ├── spotify_lineage.csv
│       │   └── spotify_selected.csv
│       └── splits/
│           ├── train.csv
│           ├── validation.csv
│           └── test.csv
├── models/
│   ├── bilstm_attention/
│   │   ├── best_model.keras
│   │   ├── vocabulary.json
│   │   ├── label_mapping.json
│   │   ├── class_weights.json
│   │   ├── config.json
│   │   ├── metrics_{validation,test}.json
│   │   ├── classification_report_{validation,test}.{csv,json,txt}
│   │   ├── confusion_matrix_{validation,test}.{csv,png}
│   │   ├── predictions_{validation,test}.csv
│   │   ├── history.{csv,json}
│   │   └── learning_curves.png
│   └── indobert/
│       ├── best_model/
│       │   ├── config.json
│       │   ├── model.safetensors
│       │   ├── tokenizer.json
│       │   └── tokenizer_config.json
│       ├── config.json
│       ├── training_summary.json
│       ├── label_mapping.json
│       ├── class_weights.json
│       ├── metrics_{validation,test}.json
│       ├── classification_report_{validation,test}.{csv,json,txt}
│       ├── confusion_matrix_{validation,test}.{csv,png}
│       ├── predictions_{validation,test}.csv
│       ├── history.{csv,json}
│       └── learning_curves.png
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_bilstm_attention.ipynb
│   ├── 04_indobert.ipynb
│   ├── 05_evaluation.ipynb
│   └── 03_indobert_colab_recovered_backup.ipynb  # arsip backup
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                 # Pipeline preprocessing & split
│   ├── attention.py                     # TemporalAdditiveAttention
│   └── inference/
│       ├── __init__.py
│       ├── common.py                    # Validasi input & kontrak hasil prediksi
│       ├── registry.py                  # ModelRegistry & cache predictor
│       ├── bilstm_attention.py          # Predictor BiLSTM-Attention
│       └── indobert.py                  # Predictor IndoBERT
├── indobert_artifacts.zip               # Arsip artefak IndoBERT
├── spotify-sentiment-analysis-indobert-colab.zip
├── spotify-sentiment-analysis.zip
├── .gitignore
├── pyproject.toml                       # Spesifikasi Python & dependency
├── pdm.lock                             # Lock dependency PDM
└── README.md
```

Folder `assets/` tersedia tetapi belum berisi berkas visual. Seluruh gambar evaluasi saat ini berada di dalam folder `models/` masing-masing.

Untuk publikasi GitHub, `.gitignore` mengecualikan seluruh arsip `*.zip`, dataset mentah dan CSV berisi ulasan (`data/raw/`, `data/processed/splits/`, CSV audit `spotify_*.csv`, dan predictions CSV), checkpoint model (`.keras`, `.safetensors`, dan folder `models/indobert/best_model/`), serta notebook backup `notebooks/03_indobert_colab_recovered_backup.ipynb`. Artefak evaluasi ringan di `models/` tetap disertakan sehingga gambar dan tautan evaluasi README tersedia di GitHub.

---

## Teknologi yang Digunakan

| Kategori | Teknologi | Versi terverifikasi | Keterangan |
|---|---|---:|---|
| Runtime | Python | 3.13.17 | `requires-python = "==3.13.*"` |
| Deep learning | TensorFlow | 2.22.1 | Framework BiLSTM-Attention |
| Deep learning | Keras | 3.16.0 | Layer dan pelatihan BiLSTM-Attention |
| Deep learning | PyTorch | 2.16.0 | Framework IndoBERT |
| NLP | Hugging Face Transformers | 5.27.0 | `AutoModelForSequenceClassification`, `BertTokenizer` |
| Data processing | pandas | 3.1.2 | Dependency proyek (minimal versi di `pyproject.toml`) |
| Evaluasi | scikit-learn | 1.10.0 | Metrik klasifikasi dan classification report |
| Visualisasi | Matplotlib | 3.11.2 | Kurva training dan artefak PNG |
| Visualisasi | Plotly | 7.3.0 | Grafik interaktif di Streamlit |
| Web app | Streamlit | 1.69.0 | Aplikasi prediksi dan evaluasi |
| Notebook | Jupyter | 1.1.1 | Eksperimen dan evaluasi |
| Notebook | ipykernel | 7.4.0 | Kernel notebook |
| Dependency manager | PDM | 2.29.8 | Global; instalasi berbasis `pyproject.toml` dan `pdm.lock` |
| Lingkungan pelatihan | Google Colab (GPU Tesla T4) | — | Pelatihan IndoBERT; didukung metadata notebook 04 dan environment artefak |

Dependency dideklarasikan di [`pyproject.toml`](pyproject.toml) dan dikunci di [`pdm.lock`](pdm.lock). Versi pada tabel adalah environment lokal yang terpasang dan diverifikasi saat audit. Environment pelatihan IndoBERT berbeda dan tercatat di `models/indobert/config.json` (Linux, GPU Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130, Transformers 5.24.1); notebook 04 juga memiliki metadata Google Colab GPU T4. Detail environment kedua model tersedia di file `config.json` masing-masing.

---

## Alur Notebook dan Reproduksi

| Tahap | Notebook | Isi utama |
|---:|---|---|
| 1 | [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Informasi dataset, missing value, duplikasi, distribusi rating, distribusi label, analisis panjang teks, visualisasi EDA, dan kesimpulan |
| 2 | [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Audit pipeline berbasis artefak beku: konfigurasi, normalisasi, placeholder, duplikasi dan konflik label, seleksi data, aturan split, distribusi, serta verifikasi SHA-256 |
| 3 | [`03_bilstm_attention.ipynb`](notebooks/03_bilstm_attention.ipynb) | Tokenizer dan vocabulary, class weights, arsitektur BiLSTM-Attention, uji masking attention, verifikasi atau training sesuai `RUN_TRAINING`, evaluasi, dan ekspor artefak |
| 4 | [`04_indobert.ipynb`](notebooks/04_indobert.ipynb) | Setup Colab (opsional), tokenizer dan analisis panjang token, class weights, tokenisasi dataset, arsitektur IndoBERT, verifikasi atau training sesuai `RUN_TRAINING`, evaluasi, dan ekspor ZIP opsional |
| 5 | [`05_evaluation.ipynb`](notebooks/05_evaluation.ipynb) | Memuat artefak evaluasi, membandingkan Accuracy/Macro-F1/Weighted-F1, classification report, confusion matrix, ringkasan hasil, dan kesimpulan |

Catatan reproduksi:

- Notebook 03–05 dapat dijalankan dalam mode verifikasi/evaluasi menggunakan artefak tersimpan tanpa training ulang secara default (`RUN_TRAINING=False` pada notebook 03 dan 04).
- Pelatihan IndoBERT dijalankan di **Google Colab** dengan GPU Tesla T4 (metadata notebook 04 dan environment artefak yang tercatat), lalu artefaknya diunduh ke proyek lokal. Artefak BiLSTM-Attention mencatat environment Windows 11. Detail environment pelatihan tersimpan di `models/<model>/config.json`.
- Notebook `03_indobert_colab_recovered_backup.ipynb` dipertahankan sebagai arsip backup dan bukan bagian dari alur utama.
- Reproduksi training dari nol membutuhkan dataset mentah, dependency lengkap, dan sumber daya komputasi yang memadai; hasil dapat sedikit berbeda tergantung perangkat keras dan versi framework.

---

## Keterbatasan dan Pengembangan Selanjutnya

### Keterbatasan

- **Ketidakseimbangan kelas:** kelas `neutral` hanya 6,42% data selected; F1 test kelas `neutral` kedua model masih rendah (23,46% dan 25,09%).
- **Label berbasis rating:** label sentimen diturunkan dari rating 1–5. Rating 3 yang dipetakan ke `neutral` dapat memiliki teks yang ambigu atau tidak sepenuhnya netral.
- **Cakupan evaluasi:** hasil hanya diukur pada test internal berbasis waktu dan cluster dari dataset yang sama; belum ada evaluasi pada data di luar periode atau domain dataset.
- **Metodologi split:** pembersihan konflik label dilakukan secara global sebelum split. Test bersifat *retrospective cluster-based holdout*, bukan evaluasi prospektif.
- **Sumber dataset:** URL sumber eksternal dan lisensi dataset belum tercatat di repositori; dokumentasi hanya merujuk file lokal beserta SHA-256-nya.
- **Kemampuan aplikasi:** prediksi batch masih berupa text area, belum ada unggah CSV, ekspor hasil, atau API produksi.

### Catatan Teknis

- Saat checkpoint BiLSTM-Attention dimuat, Keras dapat menampilkan peringatan non-fatal mengenai input bermask yang diteruskan ke layer recurrent. Prediksi tetap berjalan; audit inference pada sampel test menunjukkan label dan probabilitas yang konsisten dengan `predictions_test.csv`. Peringatan ini perlu ditinjau sebelum deployment.
- Beberapa file `config.json` masih menyimpan referensi nama notebook sebelum perapian (`02_bilstm_attention_colab.ipynb` dan `03_indobert_colab.ipynb`). Nama notebook aktif di repositori adalah `03_bilstm_attention.ipynb` dan `04_indobert.ipynb`.
- TensorFlow dapat mencatat pesan informasional oneDNN atau peringatan deprecation internal saat pemuatan model. Pesan tersebut tidak menghentikan aplikasi.

### Pengembangan Selanjutnya

- Melengkapi metadata sumber eksternal dan lisensi dataset, termasuk tautan sumber resmi dan ketentuan penggunaan.
- Menambah data atau teknik penanganan kelas `neutral`, misalnya peninjauan ulang kualitas label rating 3, kalibrasi probabilitas, atau eksplorasi strategi threshold.
- Melakukan evaluasi eksternal dan evaluasi prospektif pada periode atau sumber ulasan yang berbeda.
- Mengoptimalkan efisiensi inference, misalnya ekspor model atau kuantisasi, untuk mempermudah deployment.
- Menambahkan dukungan unggah CSV, ekspor hasil batch, dan API inferensi jika aplikasi akan digunakan di luar lingkungan lokal.
- Mempublikasikan repositori dan aplikasi ke hosting Streamlit setelah alamat deployment tersedia, lalu menambahkan tautan resmi di README.

---

## Referensi

### Dataset dan Artefak Internal

- Dataset ulasan Spotify lokal: `data/raw/ulasan_com.spotify.music.csv` (tidak didistribusikan di repositori publik) — SHA-256 `acf050c69826c183b727f8ff2e75dfff530fd77fba9317e756c4759a38f76752`.
- Manifest preprocessing: [`data/processed/audit/preprocessing_manifest.json`](data/processed/audit/preprocessing_manifest.json).
- Notebook evaluasi: [`notebooks/05_evaluation.ipynb`](notebooks/05_evaluation.ipynb).
- Artefak evaluasi IndoBERT: [`models/indobert/`](models/indobert) dan BiLSTM-Attention: [`models/bilstm_attention/`](models/bilstm_attention).

### Model dan Library

- [IndoBERT base p1 — IndoBenchmark](https://huggingface.co/indobenchmark/indobert-base-p1)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [PyTorch Documentation](https://pytorch.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/)
- [Plotly Python Documentation](https://plotly.com/python/)
- [PDM Documentation](https://pdm-project.org/)

---

## Kontributor dan Lisensi

### Pengembang

**Siti Miftahul Farihah**

- GitHub: [@siti-miftahul-farihah](https://github.com/siti-miftahul-farihah)
- Peran: analisis data dan preprocessing, pelatihan dan evaluasi BiLSTM-Attention serta IndoBERT, pengembangan aplikasi Streamlit, dan dokumentasi proyek.

### Lisensi

Metadata [`pyproject.toml`](pyproject.toml) mencantumkan `license = "MIT"`. Namun, repositori belum memiliki file `LICENSE` terpisah di root proyek. File lisensi resmi perlu ditambahkan sebelum publikasi atau distribusi ulang agar ketentuan lisensi tersedia secara eksplisit. Sumber dan lisensi dataset eksternal juga belum tercatat di repositori.

---

## Status Repositori dan Deployment

Status terkini (29 Desember 2026):

| Item | Status |
|---|---|
| Repository Git lokal | Branch `main`; memiliki initial commit dan remote `origin` |
| Repository GitHub | [siti-miftahul-farihah/spotify-sentiment-analysis](https://github.com/siti-miftahul-farihah/spotify-sentiment-analysis) — publik dan sudah berisi 58 file |
| Initial commit | `47375afcb0894a9b7eee51b39f4f9afafced1e03` — `Initial commit: Spotify sentiment analysis project` |
| `README.md` | Sudah berhasil dipublikasikan di branch `main` |
| Deployment Streamlit | Belum tersedia; aplikasi dijalankan secara lokal |
| Live demo | Belum tersedia |
| File `LICENSE` | Belum tersedia; metadata MIT di `pyproject.toml` bukan berarti file `LICENSE` sudah ada |

> **Catatan publikasi:** `.gitignore` mengabaikan seluruh arsip `*.zip`, dataset mentah dan CSV berisi ulasan (termasuk split, CSV audit, dan predictions CSV), checkpoint model besar (`*.keras`, `*.safetensors`, dan folder `models/indobert/best_model/`), serta notebook backup `notebooks/03_indobert_colab_recovered_backup.ipynb`. Artefak ringan di `models/`—config, metrik JSON, classification report, history, learning curves, confusion matrix, vocabulary, label mapping, class weights, dan training summary—tetap disertakan, sehingga enam gambar evaluasi yang direferensikan README tersedia di GitHub. Checkpoint BiLSTM-Attention, folder checkpoint/tokenizer IndoBERT, dan dataset perlu disediakan terpisah di luar Git (misalnya melalui GitHub Releases atau penyimpanan lain). `indobert_artifacts.zip` (±463 MB) diabaikan dan tidak akan ikut push. File `LICENSE` belum ditambahkan dan masih menunggu keputusan pemilik proyek.

---

## Quick Stats

| Metrik | Nilai |
|---|---|
| Best Test Accuracy | **83,49%** (IndoBERT) |
| Best Validation Accuracy | **84,52%** (IndoBERT) |
| Best Test Macro-F1 | **65,20%** (IndoBERT) |
| Best Validation Macro-F1 | **65,29%** (IndoBERT) |
| Best Test Weighted-F1 | **84,14%** (IndoBERT) |
| Best Test F1 `neutral` | **25,09%** (IndoBERT) |
| Model dilatih | 2 (BiLSTM-Attention, IndoBERT) |
| Kelas sentimen | 3 (`negative`, `neutral`, `positive`) |
| Ulasan mentah | 100.000 |
| Ulasan selected | 60.814 |
| Ulasan dropped | 39.186 |
| Train / Validation / Test | 32.264 / 15.209 / 13.341 |
| Model default aplikasi | IndoBERT |
| Deployment | Belum tersedia |

---

**Terakhir diperbarui:** 29 Desember 2026
