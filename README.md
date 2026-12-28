# Weather Classification Using CNN, ResNet50, and MobileNetV2

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan citra cuaca ke dalam 11 kelas menggunakan tiga model Deep Learning, lengkap dengan visualisasi Grad-CAM.

## Fitur

- Prediksi dari gambar yang diunggah atau foto kamera
- Pilihan model: CNN, ResNet50, atau MobileNetV2
- Probabilitas setiap kelas dan visualisasi Grad-CAM
- Unduh hasil prediksi (CSV) serta gambar dan Grad-CAM (ZIP)
- Halaman detail arsitektur dan ringkasan evaluasi model

## Dataset

[Weather Image Recognition (Kaggle)](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset), berisi 6.862 gambar dalam 11 kelas. Dataset tidak disertakan di repository ini.

| Kelas | Jumlah | Kelas | Jumlah |
|---|---:|---|---:|
| dew | 698 | rain | 526 |
| fogsmog | 851 | rainbow | 232 |
| frost | 475 | rime | 1.160 |
| glaze | 639 | sandstorm | 692 |
| hail | 591 | snow | 621 |
| lightning | 377 | | |

## Model

| Model | Pendekatan | Keterangan |
|---|---|---|
| CNN | Dilatih dari awal | 4 blok konvolusi (32, 64, 128, 256) sebagai baseline |
| ResNet50 | Transfer learning (ImageNet) | Fine-tuning 30 layer terakhir |
| MobileNetV2 | Transfer learning (ImageNet) | Fine-tuning 30 layer terakhir |

Ukuran input gambar: 224 × 224 piksel.

## Hasil Evaluasi

| Model | Accuracy | F1 Macro | Inferensi di Colab |
|---|---:|---:|---:|
| **ResNet50** | **90,00%** | **90,47%** | 3,96 ms |
| MobileNetV2 | 86,60% | 87,42% | 1,55 ms |
| CNN | 76,50% | 76,42% | 0,77 ms |

ResNet50 memiliki performa terbaik, sedangkan CNN paling cepat saat inferensi.

## Struktur Folder

```
Weather-Classification/
├── app.py              # aplikasi Streamlit
├── requirements.txt
├── assets/             # gambar background
├── models/             # model (.keras) dan class_names.json
└── results/            # hasil evaluasi
```

## Cara Menjalankan

File model disimpan dengan [Git LFS](https://git-lfs.com), jadi pasang Git LFS terlebih dahulu.

```bash
git lfs install
git clone https://github.com/dhifasalsa/Weather-Classification.git
cd Weather-Classification
pip install -r requirements.txt
streamlit run app.py
```

## Penulis

Nadhifa Fairuz Salsabila, Universitas Muhammadiyah Malang
