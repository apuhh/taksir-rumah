# TaksirRumah

Aplikasi web untuk menaksir **harga wajar rumah di Jabodetabek** menggunakan Machine Learning.
Pengguna mengisi lokasi dan spesifikasi rumah, lalu model **Random Forest Regression** memberikan estimasi harga.

Proyek ini adalah Tugas Besar mata kuliah Machine Learning.

| | |
|---|---|
| Nama | Muhammad Hafiz |
| NPM | 202343501634 |
| Kelas | R7U |

## Fitur

- Form input lokasi (kota dan kecamatan), luas tanah, luas bangunan, jumlah kamar, sertifikat, daya listrik, kondisi, dan furnishing
- Estimasi harga rumah dalam Rupiah
- Informasi performa model dan faktor yang paling berpengaruh terhadap harga

## Teknologi

- **Model**: scikit-learn (Random Forest Regression), dilatih di Google Colab
- **Backend**: Python + FastAPI
- **Frontend**: VueJS 3

## Model

Model dilatih di Google Colab menggunakan dataset
[Daftar Harga Rumah Jabodetabek](https://www.kaggle.com/datasets/nafisbarizki/daftar-harga-rumah-jabodetabek) (Kaggle).
File model hasil Colab disimpan di `model/model_rumah.pkl` dan sudah termasuk tahap preprocessing.

| Metrik (data uji) | Nilai |
|---|---|
| R² | 0,796 |
| MAE | ± Rp 677 juta |
| MAPE | 23,7% |

Model dibuat dengan scikit-learn sehingga disimpan dengan joblib dalam format `.pkl` (format `.pth` khusus untuk model PyTorch).

## Struktur folder

```
taksir-rumah/
├── app.py              # backend FastAPI: memuat model dan melayani prediksi
├── model/
│   └── model_rumah.pkl # model hasil training di Google Colab
├── data/
│   └── opsi.json       # daftar kota, kecamatan, dan pilihan form
├── static/
│   ├── index.html      # tampilan aplikasi (VueJS)
│   └── vue.global.prod.js
├── requirements.txt
└── README.md
```

## Cara menjalankan (Mac)

Butuh Python 3.11 atau lebih baru.

```bash
cd taksir-rumah
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Buka **http://127.0.0.1:8000** di browser.

## API

| Method | Endpoint | Keterangan |
|---|---|---|
| GET | `/api/opsi` | Pilihan form, info model, faktor penting |
| POST | `/api/prediksi` | Estimasi harga dari data rumah (JSON) |

Contoh request:

```json
{
  "city": "depok", "district": "beji",
  "land_size_m2": 120, "building_size_m2": 90,
  "bedrooms": 3, "bathrooms": 2, "floors": 2, "carports": 1,
  "certificate": "shm - sertifikat hak milik", "electricity": 2200
}
```
