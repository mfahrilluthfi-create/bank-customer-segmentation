# Bank Customer Segmentation: Clustering + Klasifikasi

Segmentasi nasabah bank dari **2.537 baris data transaksi** menggunakan **K-Means**, lalu melatih model klasifikasi (**Decision Tree** dan **Random Forest** + GridSearchCV) untuk memetakan nasabah baru ke segmennya.

> Proyek akhir kelas *Belajar Machine Learning untuk Pemula* (Dicoding), Coding Camp powered by DBS Foundation 2026.

---

## TL;DR

| | |
|---|---|
| **Masalah** | Bank perlu mengenali kelompok nasabah dari pola transaksinya agar penawaran produk lebih tepat sasaran. |
| **Pendekatan** | Cleaning dan outlier handling → scaling dan encoding → K-Means (jumlah cluster dipilih dengan silhouette) → interpretasi di skala asli → model klasifikasi. |
| **Hasil** | 2 segmen dengan **silhouette score 0,57**, tetapi pemeriksaan ulang menunjukkan segmennya **hanya membelah nama kota menurut abjad**, jadi tidak disarankan untuk dipakai. |
| **Pelajaran utama** | Skor model yang bagus belum tentu berarti segmen yang berguna. Penyebabnya dijelaskan di bagian *Kenapa segmennya tidak berguna*. |

---

## Alur kerja

**1. Clustering (`1_clustering.ipynb`)**
- Memuat dataset transaksi bank (2.537 baris, 16 kolom: nilai transaksi, kanal, usia, pekerjaan, saldo, durasi, jumlah login, dll.)
- Exploratory Data Analysis: distribusi, korelasi, missing value, duplikat
- Preprocessing: menghapus missing value dan duplikat, handling outlier dengan metode IQR, `StandardScaler`, `LabelEncoder`, binning usia menjadi kelompok umur
- Menentukan jumlah cluster dengan **Elbow Method berbasis silhouette** (`KElbowVisualizer`, k = 2–10)
- **K-Means** (k = 2) dan versi dengan **PCA 2 komponen** untuk visualisasi
- **Inverse transform** ke skala asli agar tiap segmen bisa dibaca orang bisnis

**2. Klasifikasi (`2_klasifikasi.ipynb`)**
- Data hasil clustering (`data_clustering_inverse.csv`) dengan label `Target` = segmen
- One-hot encoding fitur kategorikal, `train_test_split` 80:20 dengan `stratify`
- **Decision Tree** sebagai baseline, **Random Forest** sebagai pembanding
- **Hyperparameter tuning** dengan `GridSearchCV` (cv = 5) pada `n_estimators`, `max_depth`, `min_samples_split`

---

## Profil segmen (skala asli)

| | Segmen 0 | Segmen 1 |
|---|---|---|
| Jumlah transaksi | 980 | 965 |
| Rata-rata usia | 45,1 tahun | 44,3 tahun |
| Rata-rata saldo | 5.142 | 5.059 |
| Rata-rata nilai transaksi | 255,5 | 258,1 |
| Pekerjaan dominan | Doctor | Student |

---

## Kenapa segmennya tidak berguna

- **Segmen 0 berisi 22 kota dari Albuquerque sampai Louisville, segmen 1 berisi 21 kota dari Memphis sampai Washington.** Batasnya tepat di antara huruf L dan M.
- **Penyebabnya ada di preprocessing.** Kolom `Location` diubah menjadi angka 0–42 menurut abjad oleh `LabelEncoder` dan tidak ikut di-scaling. Simpangan bakunya 12,3, sedangkan fitur numerik yang sudah di-scaling 1,0. Karena K-Means bekerja dengan jarak, kolom ini mendominasi hasilnya. Clustering ulang dengan kolom `Location` saja memberi pembagian yang persis sama.
- **Profil kedua segmen karena itu hampir identik.** Usia, saldo, dan nilai transaksinya nyaris tidak berbeda.
- **Akurasi klasifikasi 100% punya penyebab yang sama.** Decision Tree dan Random Forest cukup melihat nama kota untuk menebak segmennya. Angka itu tidak menunjukkan kemampuan memprediksi perilaku nasabah.

## Perbaikan untuk versi berikutnya

1. Keluarkan `Location` atau ubah dengan one-hot encoding, lalu scaling semua fitur.
2. Tambahkan fitur perilaku per akun, seperti frekuensi, nilai, dan jam transaksi.
3. Periksa profil segmen sebelum percaya pada skornya, dan bandingkan beberapa jumlah cluster.

Versi yang lebih ringkas dengan grafik ada di [studi kasus di portfolio](https://mfahrilluthfi-create.github.io/#studi-bank).

---

## Struktur repo

```
bank-customer-segmentation/
├── 1_clustering.ipynb                       # EDA, preprocessing, K-Means, PCA, interpretasi
├── 2_klasifikasi.ipynb                      # Decision Tree, Random Forest, GridSearchCV
├── data_clustering.csv                      # hasil clustering (skala ter-scale)
├── data_clustering_inverse.csv              # hasil clustering (skala asli)
├── model_clustering.h5                      # model K-Means (joblib)
├── PCA_model_clustering.h5                  # model K-Means + PCA (joblib)
├── decision_tree_model.h5                   # Decision Tree (joblib)
├── explore_RandomForest_classification.h5   # Random Forest (joblib)
├── tuning_classification.h5                 # Random Forest hasil tuning (joblib)
└── requirements.txt
```

> File model disimpan dengan `joblib.dump` (ekstensi `.h5` mengikuti ketentuan submission), muat kembali dengan `joblib.load`.

## Menjalankan

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Jalankan `1_clustering.ipynb` lalu `2_klasifikasi.ipynb`. Dataset dimuat otomatis dari URL di dalam notebook, atau buka langsung di Google Colab.

## Tools

Python · Pandas · NumPy · scikit-learn · Yellowbrick · Matplotlib · Seaborn · Joblib

## Author

**M Fahril Luthfi**, Sistem Informasi, UIN Sultan Syarif Kasim Riau
[LinkedIn](https://www.linkedin.com/in/m-fahril-luthfi-25f) · [GitHub](https://github.com/mfahrilluthfi-create) · mfahrilluthfi@gmail.com
