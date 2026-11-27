# Prediksi Hasil Akhir Hewan di Animal Shelter (Random Forest)

Aplikasi web Streamlit yang memprediksi `OutcomeType` (Adoption, Died, Euthanasia,
Return_to_owner, Transfer) dari profil hewan di Austin Animal Center.
Dataset: https://www.kaggle.com/competitions/shelter-animal-outcomes

## Menjalankan di VS Code

1. Ekstrak zip, lalu **File > Open Folder** ke folder ini.
2. Buka terminal (Ctrl+`) dan buat virtual environment:

       python -m venv .venv
       .venv\Scripts\activate          # Windows
       source .venv/bin/activate       # macOS / Linux
       pip install -r requirements.txt

3. Download `train.csv.gz` dari Kaggle (klik *Join Competition* dulu) dan taruh di `data/train.csv.gz`.
4. Latih model (hasilnya `model_rf.joblib` dan gambar evaluasi di folder `outputs/`):

       python train.py

5. Jalankan aplikasi:

       streamlit run app.py

Alternatif langkah 4: buka `Animal_Shelter_Random_Forest.ipynb` (VS Code + ekstensi Jupyter,
atau Google Colab) dan jalankan semua cell.

## Deploy
Upload semua file (termasuk `model_rf.joblib`) ke GitHub, lalu deploy di
https://share.streamlit.io dengan file utama `app.py`.

## Struktur
- `app.py` aplikasi web
- `features.py` feature engineering (dipakai training dan aplikasi)
- `train.py` training, tuning, evaluasi, simpan model
- `Animal_Shelter_Random_Forest.ipynb` versi notebook
- `.streamlit/config.toml` tema
