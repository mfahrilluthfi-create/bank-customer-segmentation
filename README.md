# Bank Customer Segmentation: Clustering + Klasifikasi

Segmentasi nasabah bank dari **2.537 baris data transaksi** menggunakan **K-Means**, lalu melatih model klasifikasi (**Decision Tree** dan **Random Forest** + GridSearchCV) untuk memetakan nasabah baru ke segmennya.

> Proyek akhir kelas *Belajar Machine Learning untuk Pemula* (Dicoding), Coding Camp powered by DBS Foundation 2026.

---

## TL;DR

| | |
|---|---|
| **Masalah** | Bank perlu mengenali kelompok nasabah dari pola transaksinya agar penawaran produk lebih tepat sasaran. |
| **Pendekatan** | Cleaning dan outlier handling → scaling dan encoding → K-Means (jumlah cluster dipilih dengan silhouette) → interpretasi di skala asli → model klasifikasi. |
| **Hasil** | 2 segmen, **silhouette score 0,57**. Data bersih 1.945 baris, terbagi hampir seimbang (980 vs 965). |
| **Pelajaran utama** | Silhouette tinggi tidak otomatis berarti segmen yang bermakna untuk bisnis (lihat bagian *Catatan jujur*). |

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
| Jumlah nasabah | 980 | 965 |
| Rata-rata usia | 45,1 tahun | 44,3 tahun |
| Rata-rata saldo | 5.142 | 5.059 |
| Rata-rata nilai transaksi | 255,6 | 258,2 |
| Pekerjaan dominan | Doctor | Student |
| Rekomendasi | Produk jangka panjang (deposito, reksa dana, asuransi) | Produk gaya hidup digital (tabungan pelajar, cashback) |

---

## Catatan jujur

- **Perbedaan antar segmen kecil.** Rata-rata usia, saldo, dan nilai transaksi kedua segmen hampir sama. Pembeda yang paling terlihat ada di kategori dominan (pekerjaan dan kelompok umur). Langkah lanjut yang ingin saya coba: memilih fitur yang lebih relevan untuk segmentasi (misalnya frekuensi dan nilai transaksi per akun, seperti RFM), membandingkan k = 3–4, dan mencoba algoritma lain seperti DBSCAN.
- **Akurasi klasifikasi 100% bukan berarti model "sempurna".** Label target berasal dari clustering atas fitur yang sama, jadi model pada dasarnya mempelajari ulang batas cluster K-Means. Ini sesuai tujuan latihan (memetakan nasabah baru ke segmen yang sudah ada), tetapi bukan ukuran kemampuan memprediksi perilaku nasabah yang sebenarnya.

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
