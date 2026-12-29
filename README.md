# Klasifikasi Citra Cuaca

Proyek ini mengembangkan aplikasi klasifikasi citra cuaca menggunakan pendekatan *deep learning*. Tiga arsitektur dibandingkan, yaitu **Convolutional Neural Network (CNN)**, **ResNet50**, dan **MobileNetV2**. Model dilatih dan dievaluasi pada dataset citra cuaca yang terdiri dari 11 kelas.

## Tautan Proyek

- **Demo aplikasi:** https://weatherrecognition.streamlit.app
- **Repository GitHub:** https://github.com/dhifasalsa/Weather-Classification
- **Dataset Kaggle:** https://www.kaggle.com/datasets/jehanbhathena/weather-dataset

## Tujuan Proyek

1. Mengembangkan model untuk mengklasifikasikan gambar ke dalam 11 kategori cuaca.
2. Menerapkan dan membandingkan model CNN, ResNet50, dan MobileNetV2.
3. Mengevaluasi performa setiap model menggunakan accuracy, precision, recall, F1-score, confusion matrix, serta waktu dan ukuran model.
4. Menyediakan aplikasi berbasis Streamlit agar model dapat dicoba melalui antarmuka web.

## Dataset

Dataset yang digunakan adalah **Weather Dataset** dari Kaggle yang disediakan oleh Jehan Bhathena.

Dataset berisi 11 kelas cuaca:

1. Dew
2. Fogsmog
3. Frost
4. Glaze
5. Hail
6. Lightning
7. Rain
8. Rainbow
9. Rime
10. Sandstorm
11. Snow

Berdasarkan proses pemeriksaan pada notebook, terdapat **6.862 gambar valid** dan tidak ditemukan gambar rusak. Gambar diubah ukurannya menjadi 224 × 224 piksel. Dataset dibagi secara stratifikasi dengan rasio 70:15:15.

| Pembagian data | Jumlah gambar | Persentase |
|---|---:|---:|
| Data latih | 4.803 | 70% |
| Data validasi | 1.029 | 15% |
| Data uji | 1.030 | 15% |
| **Total** | **6.862** | **100%** |

Dataset asli tidak disertakan dalam repository. Unduh dataset melalui tautan Kaggle di atas dan siapkan sesuai struktur folder kelas yang digunakan pada notebook.

## Metode dan Arsitektur Model

Seluruh model menerima citra berukuran 224 × 224 piksel dengan tiga kanal warna (RGB).

### 1. CNN

CNN dibangun dari awal (*custom CNN*) dengan empat blok konvolusi. Setiap blok menggunakan Conv2D, Batch Normalization, ReLU, dan Max Pooling. Fitur yang diperoleh diteruskan ke Global Average Pooling, Dense 256, Dropout, dan lapisan keluaran Softmax untuk 11 kelas.

### 2. ResNet50

ResNet50 menggunakan bobot awal hasil prapelatihan ImageNet (*transfer learning*). Pelatihan dilakukan dalam dua tahap: melatih lapisan klasifikasi terlebih dahulu, kemudian melakukan *fine-tuning* pada 30 lapisan terakhir backbone dengan *learning rate* lebih kecil.

### 3. MobileNetV2

MobileNetV2 juga menggunakan bobot awal ImageNet. Tahap pelatihannya sama dengan ResNet50, yaitu pelatihan lapisan klasifikasi dilanjutkan dengan *fine-tuning* pada 30 lapisan terakhir backbone.

### Pengaturan Pelatihan

- Ukuran masukan: 224 × 224 piksel
- Batch size: 32
- Optimizer: Adam
- Fungsi loss: Sparse Categorical Crossentropy
- Augmentasi: Random Flip, Random Rotation, Random Zoom, dan Random Contrast
- Penanganan ketidakseimbangan kelas: class weight
- Callback: Early Stopping, ReduceLROnPlateau, dan BackupAndRestore
- CNN: maksimal 40 epoch
- ResNet50 dan MobileNetV2: maksimal 12 epoch untuk pelatihan classifier dan 15 epoch untuk fine-tuning

Early Stopping dapat menghentikan pelatihan sebelum jumlah epoch maksimum tercapai.

## Hasil Evaluasi dan Perbandingan Model

Evaluasi dilakukan menggunakan **1.030 gambar pada data uji**. Berikut hasil yang tercatat pada keluaran notebook.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Ukuran model | Inferensi/gambar |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 76,50% | 77,29% | 77,28% | 76,42% | 5,60 MB | 0,7740 ms |
| ResNet50 | **90,00%** | **90,56%** | **90,87%** | **90,47%** | 210,93 MB | 3,9611 ms |
| MobileNetV2 | 86,60% | 87,43% | 88,03% | 87,42% | 22,04 MB | 1,5506 ms |

### Analisis Hasil

- **ResNet50** memperoleh hasil tertinggi pada seluruh metrik klasifikasi utama, dengan accuracy 90,00% dan F1-score macro 90,47%. Namun, model ini memiliki ukuran paling besar dan waktu inferensi terlama di antara ketiga model pada pengujian notebook.
- **MobileNetV2** memperoleh accuracy 86,60% dan F1-score macro 87,42%. Ukurannya jauh lebih kecil dibandingkan ResNet50, sehingga dapat menjadi pilihan ketika ukuran model dan waktu inferensi turut dipertimbangkan.
- **CNN** memiliki ukuran model terkecil, yaitu 5,60 MB, serta waktu inferensi terendah pada pengukuran notebook. Namun, hasil klasifikasinya masih di bawah dua model transfer learning.

Berdasarkan hasil tersebut, ResNet50 menjadi model dengan performa klasifikasi terbaik pada data uji. MobileNetV2 memberikan alternatif dengan ukuran model lebih ringkas dan performa yang tetap baik. Waktu inferensi merupakan hasil pengukuran pada lingkungan notebook saat eksperimen dan dapat berbeda pada perangkat lain.

### Grafik Hasil Pelatihan dan Evaluasi

Grafik berikut dibuat oleh notebook training. Agar tampil di halaman GitHub, unggah file gambar hasil training ke folder `results/` pada repository dengan nama file yang sama seperti di bawah ini.

#### Distribusi Data per Kelas

![Distribusi jumlah gambar pada setiap kelas cuaca](results/distribusi_kelas.png)

#### Perbandingan Metrik Evaluasi

![Perbandingan accuracy, precision, recall, dan F1-score ketiga model](results/perbandingan.png)

#### Kurva Pelatihan dan Validasi

Grafik berikut menampilkan perubahan accuracy dan loss pada data latih dan validasi selama proses pelatihan.

**CNN**

![Kurva pelatihan CNN](results/kurva_CNN.png)

**ResNet50**

![Kurva pelatihan ResNet50](results/kurva_ResNet50.png)

**MobileNetV2**

![Kurva pelatihan MobileNetV2](results/kurva_MobileNetV2.png)

#### Confusion Matrix

Confusion matrix memperlihatkan perbandingan label sebenarnya dengan hasil prediksi setiap model.

**CNN**

![Confusion matrix CNN](results/cm_CNN.png)

**ResNet50**

![Confusion matrix ResNet50](results/cm_ResNet50.png)

**MobileNetV2**

![Confusion matrix MobileNetV2](results/cm_MobileNetV2.png)

### Laporan Klasifikasi per Kelas

Laporan classification report untuk setiap model disimpan dalam berkas berikut:

- `results/report_CNN.txt`
- `results/report_ResNet50.txt`
- `results/report_MobileNetV2.txt`

## Struktur Repository

Struktur yang disarankan untuk repository:

```text
Weather-Classification/
├── README.md
├── requirements.txt
├── app.py
├── weather_classification_UAP.ipynb
├── models/
│   ├── cnn.keras
│   ├── resnet50.keras
│   └── mobilenetv2.keras
└── results/
    ├── distribusi_kelas.png
    ├── perbandingan.csv
    ├── perbandingan.png
    ├── kurva_CNN.png
    ├── kurva_ResNet50.png
    ├── kurva_MobileNetV2.png
    ├── cm_CNN.png
    ├── cm_ResNet50.png
    ├── cm_MobileNetV2.png
    ├── report_CNN.txt
    ├── report_ResNet50.txt
    ├── report_MobileNetV2.txt
    ├── class_names.json
    └── split.csv
```

Daftar tersebut merupakan susunan yang disarankan. Sesuaikan nama file aplikasi dan isi folder dengan berkas yang benar-benar ada di repository. Jangan membuat folder atau mencantumkan file kosong hanya untuk mengikuti contoh struktur.

## Instalasi dan Menjalankan Aplikasi

### 1. Salin repository

```bash
git clone https://github.com/dhifasalsa/Weather-Classification.git
cd Weather-Classification
```

### 2. Buat virtual environment

```bash
python -m venv venv
```

Aktifkan virtual environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux atau macOS**

```bash
source venv/bin/activate
```

### 3. Pasang dependensi

```bash
pip install -r requirements.txt
```

Pastikan `requirements.txt` memuat seluruh pustaka yang benar-benar digunakan aplikasi Streamlit, termasuk versi yang sesuai dengan lingkungan deployment.

### 4. Jalankan aplikasi secara lokal

Jika berkas utama Streamlit bernama `app.py`, jalankan:

```bash
streamlit run app.py
```

Jika nama berkas utama berbeda, sesuaikan perintah tersebut dengan nama file aplikasi di repository.

### 5. Gunakan aplikasi yang sudah dideploy

Aplikasi dapat diakses langsung melalui tautan berikut:

**https://weatherrecognition.streamlit.app/**

## Menjalankan Ulang Proses Training

Notebook `weather_classification_UAP.ipynb` disiapkan untuk dijalankan menggunakan Google Colab dan Google Drive.

1. Buka notebook melalui Google Colab.
2. Siapkan dataset dari Kaggle dan unggah berkas ZIP dataset ke Google Drive.
3. Sesuaikan nilai `ZIP_PATH` pada notebook dengan lokasi berkas ZIP.
4. Jalankan sel notebook secara berurutan.
5. Model dan hasil evaluasi disimpan ke folder Google Drive `weather_project/run1`.

Proses training ulang memerlukan dataset dan lingkungan komputasi yang sesuai. Notebook menggunakan GPU jika tersedia, tetapi dapat berjalan lebih lambat tanpa GPU.

## Teknologi yang Digunakan

- Python
- TensorFlow dan Keras
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- Google Colab

## Catatan

- Dataset tidak disimpan di repository. Gunakan tautan Kaggle pada bagian Dataset.
- Periksa ukuran file model sebelum mengunggahnya. Untuk file berukuran besar, gunakan Git LFS atau layanan penyimpanan model eksternal dan cantumkan tautannya di README.
- Jangan mengunggah token, kata sandi, atau kredensial pribadi.
- Grafik pada README baru akan tampil setelah gambar hasil training benar-benar diunggah ke folder `results/` dengan nama file yang sesuai.
