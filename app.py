"""
TaksirRumah - aplikasi web estimasi harga rumah di Jabodetabek.

Backend FastAPI yang memuat model Random Forest (model/model_rumah.pkl)
hasil training di Google Colab, lalu melayani prediksi untuk tampilan VueJS.

Tugas Besar Machine Learning - Muhammad Hafiz (202343501634), R7U
"""
import json
import sys
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_rumah.pkl"
OPSI_PATH = BASE_DIR / "data" / "opsi.json"

# ------------------------------------------------------------------
# 1. Memuat model hasil Google Colab
# ------------------------------------------------------------------
if not MODEL_PATH.exists():
    sys.exit(
        "File model belum ada.\n"
        "Download model_rumah.pkl dari Google Colab, lalu simpan di folder: "
        f"{MODEL_PATH.parent}"
    )

model = joblib.load(MODEL_PATH)              # TransformedTargetRegressor (preprocessing + Random Forest)
pipeline = model.regressor_                   # Pipeline: prep -> model
KOLOM_FITUR = list(pipeline.feature_names_in_)  # urutan kolom saat training
OPSI = json.loads(OPSI_PATH.read_text(encoding="utf-8"))

# nama fitur dalam bahasa Indonesia untuk ditampilkan
LABEL_FITUR = {
    "building_size_m2": "Luas bangunan",
    "land_size_m2": "Luas tanah",
    "electricity": "Daya listrik",
    "bedrooms": "Kamar tidur",
    "bathrooms": "Kamar mandi",
    "floors": "Jumlah lantai",
    "carports": "Carport",
    "garages": "Garasi",
    "maid_bedrooms": "Kamar pembantu",
    "maid_bathrooms": "Kamar mandi pembantu",
    "building_age": "Umur bangunan",
    "city": "Kota",
    "district": "Kecamatan",
    "certificate": "Sertifikat",
    "property_condition": "Kondisi rumah",
    "furnishing": "Furnishing",
}


def hitung_faktor_penting(n=5):
    """Feature importance Random Forest, kolom one-hot dijumlahkan kembali ke fitur aslinya."""
    nama = [x.split("__", 1)[1] for x in pipeline.named_steps["prep"].get_feature_names_out()]
    nilai = pipeline.named_steps["model"].feature_importances_
    total = {}
    for kolom, v in zip(nama, nilai):
        asal = next((f for f in KOLOM_FITUR if kolom == f or kolom.startswith(f + "_")), kolom)
        total[asal] = total.get(asal, 0) + v
    urut = sorted(total.items(), key=lambda x: x[1], reverse=True)[:n]
    return [{"fitur": LABEL_FITUR.get(k, k), "persen": round(v * 100, 1)} for k, v in urut]


FAKTOR_PENTING = hitung_faktor_penting()

# ------------------------------------------------------------------
# 2. Format data input dari form
# ------------------------------------------------------------------
class DataRumah(BaseModel):
    city: str
    district: str
    land_size_m2: float = Field(gt=0, le=5000)
    building_size_m2: float = Field(gt=0, le=5000)
    bedrooms: int = Field(ge=1, le=10)
    bathrooms: int = Field(ge=1, le=10)
    floors: int = Field(default=1, ge=1, le=5)
    carports: int = Field(default=0, ge=0, le=10)
    garages: int = Field(default=0, ge=0, le=10)
    maid_bedrooms: int = Field(default=0, ge=0, le=5)
    maid_bathrooms: int = Field(default=0, ge=0, le=5)
    electricity: Optional[float] = None       # boleh kosong, akan diisi median oleh model
    building_age: Optional[float] = None
    certificate: Optional[str] = None
    property_condition: Optional[str] = None
    furnishing: Optional[str] = None


def format_rupiah_singkat(nilai):
    if nilai >= 1e9:
        return f"Rp {nilai / 1e9:,.2f} miliar".replace(".", ",")
    return f"Rp {nilai / 1e6:,.0f} juta".replace(",", ".")


# ------------------------------------------------------------------
# 3. API
# ------------------------------------------------------------------
app = FastAPI(title="TaksirRumah API", description="Estimasi harga rumah Jabodetabek")


@app.get("/api/opsi")
def opsi():
    """Pilihan kota, kecamatan, sertifikat, dll. untuk form, plus info model."""
    return {**OPSI, "faktor_penting": FAKTOR_PENTING}


@app.post("/api/prediksi")
def prediksi(data: DataRumah):
    baris = data.model_dump()
    for k in ["city", "district", "certificate", "property_condition", "furnishing"]:
        if baris[k] is not None:
            baris[k] = baris[k].strip().lower()   # samakan dengan format saat training
    df = pd.DataFrame([baris])[KOLOM_FITUR]
    harga = float(model.predict(df)[0])
    return {
        "estimasi_harga": round(harga, -6),       # dibulatkan ke juta terdekat
        "estimasi_teks": format_rupiah_singkat(harga),
    }


# ------------------------------------------------------------------
# 4. Tampilan (VueJS)
# ------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def halaman_utama():
    return FileResponse(BASE_DIR / "static" / "index.html")
