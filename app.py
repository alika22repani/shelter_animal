import base64
import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import build_features

st.set_page_config(page_title="Prediksi Hasil Akhir Hewan Shelter", page_icon="🐶", layout="wide")

# ----------------------------------------------------------------- tampilan
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp * { font-family: 'Manrope', system-ui, sans-serif; }
h1, .fred, .hero h1, .sec, .main, .ring-in b, .stat b, .panel h3 { font-family: 'Fredoka', 'Manrope', sans-serif !important; }
.stApp { background: #F4F1FF; color: #231A52; }
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1160px; padding: 1.6rem 2rem 3rem; }

/* hero */
.hero { position: relative; overflow: hidden; background: #5B3DF5; border-radius: 28px; padding: 2rem 2.2rem; margin-bottom: 1.3rem;
        display: flex; align-items: center; justify-content: space-between; gap: 1.5rem; }
.hero .blob { position: absolute; border-radius: 50%; }
.hero .b1 { width: 220px; height: 220px; background: #FFC93C; right: -60px; top: -90px; opacity: .95; }
.hero .b2 { width: 120px; height: 120px; background: #FF5C8A; right: 200px; bottom: -60px; opacity: .9; }
.hero .b3 { width: 46px; height: 46px; background: #17D4C0; left: 52%; top: 20px; opacity: .9; }
.hero-text { position: relative; z-index: 2; max-width: 560px; }
.hero h1 { font-size: 2.15rem; font-weight: 700; line-height: 1.15; margin: 0; color: #fff; }
.hero p { font-size: .98rem; line-height: 1.55; color: #E3DBFF; margin: .6rem 0 1.05rem; }
.hero .tags { display: flex; flex-wrap: wrap; gap: .5rem; }
.hero .tag { background: rgba(255,255,255,.2); color: #fff; border-radius: 99px; padding: .3rem .85rem; font-size: .8rem; font-weight: 700; }
.hero-pics { position: relative; z-index: 2; display: flex; flex: none; padding-right: 1rem; }
.avatar { width: 150px; height: 150px; border-radius: 50%; object-fit: cover; border: 6px solid #fff; background: #fff;
          box-shadow: 0 8px 20px rgba(35,26,82,.25); }
.hero-pics .a2 { margin-left: -34px; margin-top: 34px; }

/* form */
.st-key-form { background: #fff; border: 2px solid #E4DEFF; border-radius: 24px; padding: 1.5rem 1.6rem 1.2rem;
               box-shadow: 0 10px 28px rgba(91,61,245,.08); }
.st-key-form [data-testid="stVerticalBlock"] { gap: .9rem; }
[data-testid="stWidgetLabel"] p, label p { font-size: .82rem !important; font-weight: 700 !important; color: #231A52 !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
.stNumberInput input, .stDateInput input, .stTimeInput input {
  border-radius: 14px !important; border: 2px solid #E4DEFF !important; background: #F7F5FF !important; min-height: 44px; }
div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"] > div:focus-within {
  border-color: #5B3DF5 !important; box-shadow: 0 0 0 4px rgba(91,61,245,.14) !important; }
.sec { font-size: 1.1rem; font-weight: 600; color: #231A52; display: flex; align-items: center; gap: .55rem; margin: .1rem 0 .4rem; }
.sec::before { content: ""; width: 12px; height: 12px; border-radius: 50%; background: #FF5C8A; box-shadow: 14px 0 0 #FFC93C; margin-right: 14px; }

/* tab pil */
div[data-baseweb="tab-list"] { gap: .6rem; }
button[data-baseweb="tab"] { background: #fff; border: 2px solid #E4DEFF; border-radius: 99px; padding: .45rem 1.3rem; margin: 0; height: auto; }
button[data-baseweb="tab"] p { font-weight: 700; font-size: .93rem; }
button[data-baseweb="tab"][aria-selected="true"] { background: #5B3DF5; border-color: #5B3DF5; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #fff !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* hasil */
.result { position: relative; background: #fff; border: 2px solid #E4DEFF; border-radius: 24px; padding: 1.3rem 1.4rem 1.4rem;
          box-shadow: 0 10px 28px rgba(91,61,245,.08); }
.result .top { border-radius: 18px; padding: 1.3rem 1.4rem; display: flex; align-items: center; gap: 1.2rem; }
.ring { width: 96px; height: 96px; border-radius: 50%; display: grid; place-items: center; flex: none; }
.ring-in { width: 74px; height: 74px; border-radius: 50%; background: #fff; display: grid; place-items: center; text-align: center; line-height: 1.05; }
.ring-in b { font-size: 1.3rem; font-weight: 700; color: #231A52; display: block; }
.ring-in span { font-size: .66rem; font-weight: 700; color: #6F6A92; }
.result .kicker { font-size: .8rem; font-weight: 700; color: #4A4275; margin-bottom: .15rem; }
.result .main { font-size: 1.8rem; font-weight: 700; line-height: 1.1; }
.result .desc { font-size: .9rem; line-height: 1.55; color: #4A4275; margin: .45rem 0 0; }
.result .sub { font-size: .84rem; font-weight: 800; color: #6F6A92; margin: 1.3rem 0 .85rem; }
.pet { position: absolute; right: 22px; top: -26px; width: 68px; height: 68px; border-width: 4px; }

.bar-row { display: grid; grid-template-columns: 150px 1fr 46px; align-items: center; gap: .8rem; margin-bottom: .7rem; }
.bar-name { font-size: .9rem; font-weight: 700; color: #231A52; }
.bar-track { height: 12px; background: #EFEBFF; border-radius: 99px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; }
.bar-val { font-size: .9rem; font-weight: 800; text-align: right; color: #4A4275; font-variant-numeric: tabular-nums; }

.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1.2rem 0; }
.stat { background: #fff; border: 2px solid #E4DEFF; border-radius: 22px; padding: 1.2rem 1.4rem; }
.stat:nth-child(1) { border-bottom: 6px solid #FF5C8A; } .stat:nth-child(2) { border-bottom: 6px solid #FFC93C; } .stat:nth-child(3) { border-bottom: 6px solid #17A2D8; }
.stat b { display: block; font-size: 2.1rem; font-weight: 700; color: #5B3DF5; }
.stat span { font-size: .85rem; color: #6F6A92; font-weight: 600; }
.panel { background: #fff; border: 2px solid #E4DEFF; border-radius: 24px; padding: 1.5rem 1.7rem; margin-bottom: 1rem; }
.panel h3 { font-size: 1.15rem; font-weight: 600; margin: 0 0 1rem; color: #231A52; }
.note { font-size: .86rem; line-height: 1.6; color: #6F6A92; margin: .6rem 0 0; }
.foot { font-size: .8rem; color: #8B86AD; margin-top: 1.5rem; }

@media (max-width: 760px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .hero { padding: 1.4rem 1.2rem; } .hero h1 { font-size: 1.45rem; }
  .hero-pics { display: none; }
  .bar-row { grid-template-columns: 110px 1fr 42px; }
  .stats { grid-template-columns: 1fr; }
  .result .top { flex-direction: column; text-align: center; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ konstanta
OUTCOME = {
    "Adoption":        ("Diadopsi",            "#8B5CF6", "", "Hewan ini kemungkinan besar akan menemukan keluarga baru melalui adopsi."),
    "Return_to_owner": ("Kembali ke pemilik",  "#17A2D8", "", "Hewan ini kemungkinan besar akan dijemput kembali oleh pemilik aslinya."),
    "Transfer":        ("Dipindahkan",         "#FF9F1C", "", "Hewan ini kemungkinan besar akan dipindahkan ke shelter atau lembaga lain."),
    "Euthanasia":      ("Eutanasia",           "#E5484D", "", "Model melihat risiko hasil akhir berupa eutanasia. Kelas ini jarang muncul di data."),
    "Died":            ("Mati di shelter",     "#7B8794", "", "Model melihat risiko hewan meninggal di shelter. Kelas ini sangat jarang di data."),
}
FEATURE_LABEL = {
    "AnimalType": "Jenis hewan", "Gender": "Jenis kelamin", "Neutered": "Status steril",
    "BreedType": "Ras campuran/murni", "BreedMain": "Ras utama", "ColorMain": "Warna",
    "Weekday": "Hari keluar", "AgeDays": "Umur", "HasName": "Punya nama",
    "Hour": "Jam keluar", "Month": "Bulan keluar",
}
SEX_LABEL = {
    "Neutered Male": "Jantan, sudah steril", "Spayed Female": "Betina, sudah steril",
    "Intact Male": "Jantan, belum steril", "Intact Female": "Betina, belum steril",
    "Unknown": "Tidak diketahui",
}
UNIT_LABEL = {"day": "hari", "week": "minggu", "month": "bulan", "year": "tahun"}
ANIMAL_LABEL = {"Dog": "Anjing", "Cat": "Kucing"}


# ------------------------------------------------------------ gambar hewan
_DOG = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'><rect width='200' height='200' fill='#FFE08A'/>"
 "<ellipse cx='52' cy='92' rx='24' ry='46' fill='#8B5A2B' transform='rotate(12 52 92)'/>"
 "<ellipse cx='148' cy='92' rx='24' ry='46' fill='#8B5A2B' transform='rotate(-12 148 92)'/>"
 "<ellipse cx='100' cy='108' rx='58' ry='62' fill='#D9A066'/><ellipse cx='100' cy='132' rx='34' ry='26' fill='#F6DDB8'/>"
 "<circle cx='78' cy='98' r='8' fill='#2B2118'/><circle cx='122' cy='98' r='8' fill='#2B2118'/>"
 "<circle cx='80.5' cy='95' r='2.6' fill='#fff'/><circle cx='124.5' cy='95' r='2.6' fill='#fff'/>"
 "<ellipse cx='100' cy='120' rx='11' ry='8' fill='#2B2118'/>"
 "<path d='M92 143 q8 18 16 0 z' fill='#FF7A93'/>"
 "<path d='M100 128 v8 M100 136 q-10 10 -20 2 M100 136 q10 10 20 2' stroke='#2B2118' stroke-width='3' fill='none' stroke-linecap='round'/></svg>")
_CAT = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'><rect width='200' height='200' fill='#BFE7FF'/>"
 "<polygon points='46,70 60,22 98,52' fill='#F5A04B'/><polygon points='154,70 140,22 102,52' fill='#F5A04B'/>"
 "<polygon points='58,62 64,38 84,54' fill='#FFB8C6'/><polygon points='142,62 136,38 116,54' fill='#FFB8C6'/>"
 "<ellipse cx='100' cy='110' rx='62' ry='56' fill='#F5A04B'/>"
 "<path d='M100 56 v18 M84 60 l4 14 M116 60 l-4 14' stroke='#D9822B' stroke-width='5' stroke-linecap='round'/>"
 "<ellipse cx='100' cy='130' rx='28' ry='20' fill='#FFE7C7'/>"
 "<ellipse cx='76' cy='104' rx='8' ry='10' fill='#2B2118'/><ellipse cx='124' cy='104' rx='8' ry='10' fill='#2B2118'/>"
 "<circle cx='78.5' cy='100' r='2.8' fill='#fff'/><circle cx='126.5' cy='100' r='2.8' fill='#fff'/>"
 "<polygon points='93,120 107,120 100,129' fill='#FF7A93'/>"
 "<path d='M100 129 q-8 10 -16 4 M100 129 q8 10 16 4' stroke='#2B2118' stroke-width='3' fill='none' stroke-linecap='round'/>"
 "<path d='M70 124 l-34 -6 M70 132 l-34 6 M130 124 l34 -6 M130 132 l34 6' stroke='#2B2118' stroke-width='2.5' stroke-linecap='round'/></svg>")
_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@st.cache_data
def pet_img(animal):
    """Foto dari folder assets/ (dog.jpg / cat.jpg). Kalau tidak ada, pakai ilustrasi."""
    base = "dog" if animal == "Dog" else "cat"
    for ext, mime in _MIME.items():
        f = Path(__file__).parent / "assets" / f"{base}{ext}"
        if f.exists():
            return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
    svg = _DOG if animal == "Dog" else _CAT
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def bars(rows, fmt="{:.0%}"):
    """rows: list of (label, value 0..1, color) -> HTML bar list."""
    html = ""
    for name, v, color in rows:
        html += (f'<div class="bar-row"><span class="bar-name">{name}</span>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{max(v, 0.005) * 100:.1f}%;background:{color}"></div></div>'
                 f'<span class="bar-val">{fmt.format(v)}</span></div>')
    return html


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "model_rf.joblib")


if not (Path(__file__).parent / "model_rf.joblib").exists():
    st.error("File model_rf.joblib belum ada. Jalankan `python train.py` dulu untuk melatih model.")
    st.stop()

bundle = load_bundle()
model = bundle["pipeline"]
options = bundle["options"]

# --------------------------------------------------------------------- header
st.markdown(
    '<div class="hero"><span class="blob b1"></span><span class="blob b2"></span><span class="blob b3"></span>'
    '<div class="hero-text"><h1>Prediksi nasib hewan di shelter</h1>'
    '<p>Isi profil hewannya, lalu model memperkirakan apakah dia akan diadopsi, '
    'kembali ke pemilik, dipindahkan, atau berakhir dengan hasil lain.</p>'
    '<div class="tags"><span class="tag">Random Forest</span><span class="tag">5 kelas hasil akhir</span>'
    '<span class="tag">Data Austin Animal Center</span></div></div>'
    f'<div class="hero-pics"><img class="avatar a1" src="{pet_img("Dog")}"><img class="avatar a2" src="{pet_img("Cat")}"></div>'
    '</div>', unsafe_allow_html=True)

tab_pred, tab_info = st.tabs(["Prediksi", "Tentang model"])

# ------------------------------------------------------------------- prediksi
with tab_pred:
    left, right = st.columns([1.12, 1], gap="large")

    with left:
        with st.container(key="form"):
            st.markdown('<div class="sec">Profil hewan</div>', unsafe_allow_html=True)
            r1a, r1b = st.columns(2)
            if hasattr(st, "segmented_control"):
                pick = r1a.segmented_control("Jenis hewan", ["Dog", "Cat"], default="Dog",
                                             format_func=ANIMAL_LABEL.get)
                animal = pick or "Dog"
            else:
                animal = r1a.radio("Jenis hewan", ["Dog", "Cat"], horizontal=True, format_func=ANIMAL_LABEL.get)
            sex = r1b.selectbox("Jenis kelamin dan status steril", list(SEX_LABEL), format_func=SEX_LABEL.get)

            r2a, r2b = st.columns(2)
            age_val = r2a.number_input("Umur", min_value=1, max_value=240, value=2)
            age_unit = r2b.selectbox("Satuan umur", list(UNIT_LABEL), index=3, format_func=UNIT_LABEL.get)

            r3a, r3b = st.columns(2)
            breed = r3a.selectbox("Ras utama", options[animal]["breeds"] + ["Other"],
                                  format_func=lambda x: "Lainnya" if x == "Other" else x)
            color = r3b.selectbox("Warna utama", options[animal]["colors"] + ["Other"],
                                  format_func=lambda x: "Lainnya" if x == "Other" else x)

            r4a, r4b = st.columns(2)
            mixed = r4a.toggle("Ras campuran (mix)", value=True)
            has_name = r4b.toggle("Sudah punya nama", value=True)

            st.markdown('<div class="sec">Waktu hewan keluar</div>', unsafe_allow_html=True)

            r5a, r5b = st.columns(2)
            date = r5a.date_input("Tanggal", dt.date(2015, 6, 15))
            time = r5b.time_input("Jam", dt.time(12, 0))

    row = pd.DataFrame([{
        "AnimalType": animal,
        "Name": "x" if has_name else None,
        "DateTime": f"{date} {time}",
        "SexuponOutcome": sex,
        "AgeuponOutcome": f"{age_val} {age_unit}s",
        "Breed": breed + (" Mix" if mixed else ""),
        "Color": color,
    }])
    proba = pd.Series(model.predict_proba(build_features(row))[0], index=model.classes_)
    proba = proba.sort_values(ascending=False)
    top = proba.index[0]
    name, col, icon, desc = OUTCOME.get(top, (top, "#5B3DF5", "", ""))
    pct = proba.iloc[0] * 100

    with right:
        st.markdown(
            f'<div class="result"><img class="avatar pet" src="{pet_img(animal)}"><div class="top" style="background:{col}1A">'
            f'<div class="ring" style="background:conic-gradient({col} {pct:.0f}%, #DDE5E2 0)">'
            f'<div class="ring-in"><div><b>{pct:.0f}%</b><span>yakin</span></div></div></div>'
            f'<div><div class="kicker">Perkiraan hasil akhir</div>'
            f'<div class="main" style="color:{col}">{name}</div>'
            f'<p class="desc">{desc}</p></div></div>'
            f'<div class="sub">Peluang semua kemungkinan</div>'
            + bars([(OUTCOME.get(k, (k,))[0], v, OUTCOME.get(k, (0, "#5B3DF5"))[1]) for k, v in proba.items()])
            + '</div>', unsafe_allow_html=True)

# --------------------------------------------------------------- tentang model
with tab_info:
    m = bundle.get("metrics", {})
    n_trees = model.named_steps["rf"].n_estimators
    st.markdown(
        f'<div class="stats">'
        f'<div class="stat"><b>{m.get("accuracy", 0):.1%}</b><span>Akurasi pada data uji</span></div>'
        f'<div class="stat"><b>{m.get("macro_f1", 0):.2f}</b><span>Macro F1 (rata-rata semua kelas)</span></div>'
        f'<div class="stat"><b>{n_trees}</b><span>Pohon keputusan</span></div></div>',
        unsafe_allow_html=True)

    a, b = st.columns(2, gap="large")
    with a:
        f1 = bundle.get("per_class_f1", {})
        if f1:
            st.markdown('<div class="panel"><h3>Kemampuan model per kelas (F1)</h3>'
                        + bars([(OUTCOME.get(k, (k,))[0], v, OUTCOME.get(k, (0, "#5B3DF5"))[1])
                                for k, v in f1.items()], fmt="{:.2f}")
                        + '<p class="note">Kelas yang jarang muncul, seperti eutanasia dan mati, lebih sulit ditebak.</p></div>',
                        unsafe_allow_html=True)
    with b:
        imp = bundle.get("top_importances", {})
        if imp:
            mx = max(imp.values())
            st.markdown('<div class="panel"><h3>Fitur yang paling berpengaruh</h3>'
                        + bars([(FEATURE_LABEL.get(k, k), v / mx, "#5B3DF5") for k, v in imp.items()], fmt="")
                        + '<p class="note">Panjang bar dibandingkan dengan fitur terpenting.</p></div>',
                        unsafe_allow_html=True)

    st.markdown('<div class="panel"><h3>Tentang data</h3><p class="note">'
                'Model dilatih dari dataset Shelter Animal Outcomes (Austin Animal Center, 2013 sampai 2016) '
                'di Kaggle. Hasil prediksi adalah perkiraan statistik dan dibuat untuk keperluan akademik, '
                'bukan untuk mengambil keputusan nyata terhadap hewan.</p></div>', unsafe_allow_html=True)

st.markdown('<div class="foot">Random Forest · scikit-learn · Streamlit</div>', unsafe_allow_html=True)
