"""Feature engineering untuk dataset Shelter Animal Outcomes (Kaggle).
File ini dipakai bersama oleh notebook training dan aplikasi Streamlit
supaya transformasi data saat training dan saat prediksi identik."""
import numpy as np
import pandas as pd

TARGET = "OutcomeType"
CAT_COLS = ["AnimalType", "Gender", "Neutered", "BreedType",
            "BreedMain", "ColorMain", "Weekday"]
NUM_COLS = ["AgeDays", "HasName", "Hour", "Month"]
FEATURES = CAT_COLS + NUM_COLS

_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


def parse_age(value):
    """Ubah teks seperti '2 years' / '3 weeks' menjadi jumlah hari."""
    if pd.isna(value):
        return np.nan
    parts = str(value).split()
    if len(parts) != 2:
        return np.nan
    try:
        n = float(parts[0])
    except ValueError:
        return np.nan
    return n * _UNIT_DAYS.get(parts[1].rstrip("s").lower(), np.nan)


def build_features(df):
    """Terima DataFrame mentah (kolom asli Kaggle) -> DataFrame fitur."""
    out = pd.DataFrame(index=df.index)
    out["AnimalType"] = df["AnimalType"].fillna("Unknown")

    sex = df["SexuponOutcome"].fillna("Unknown").astype(str)
    out["Gender"] = np.where(sex.str.contains("Female"), "Female",
                     np.where(sex.str.contains("Male"), "Male", "Unknown"))
    out["Neutered"] = np.where(sex.str.contains("Neutered|Spayed"), "Yes",
                       np.where(sex.str.contains("Intact"), "No", "Unknown"))

    breed = df["Breed"].fillna("Unknown").astype(str)
    out["BreedType"] = np.where(breed.str.contains("Mix|/"), "Mixed", "Purebred")
    out["BreedMain"] = (breed.str.split("/").str[0]
                        .str.replace(" Mix", "", regex=False).str.strip())

    color = df["Color"].fillna("Unknown").astype(str)
    out["ColorMain"] = color.str.split("/").str[0].str.strip()

    out["AgeDays"] = df["AgeuponOutcome"].apply(parse_age)
    out["HasName"] = df["Name"].notna().astype(int)

    dt = pd.to_datetime(df["DateTime"])
    out["Hour"] = dt.dt.hour
    out["Month"] = dt.dt.month
    out["Weekday"] = dt.dt.day_name()
    return out[FEATURES]
