import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Valuasi Properti Surabaya",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "surabaya_house_price_model.joblib"
META_PATH = BASE_DIR / "artifacts" / "model_metadata.json"

OPT_KOSONG = "Tidak Diketahui (Otomatis Sistem)"

# ==============================================================================
# GAYA VISUAL NEO-BRUTALISM MINIMALIS
# ==============================================================================
NEO_BRUTAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
    --nb-bg: #F4F3EE;
    --nb-sidebar: #EAE8E0;
    --nb-surface: #FFFFFF;
    --nb-sage-tint: #DCE5DF;
    --nb-sand-tint: #EDE8D7;
    --nb-forest: #2F4538;
    --nb-sage: #4C6B59;
    --nb-ink: #161A17;
    --nb-muted: #4A514C;
}

html, body, .stApp {
    background-color: var(--nb-bg);
    background-image: radial-gradient(#CFCCC0 1px, transparent 1px);
    background-size: 22px 22px;
    color: var(--nb-ink);
    font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

section[data-testid="stSidebar"] {
    background-color: var(--nb-sidebar);
    border-right: 2px solid var(--nb-ink);
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 2.5rem;
    max-width: 1340px;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--nb-ink) !important;
    letter-spacing: -0.02em;
}

/* Hilangkan tombol + / - pada input angka */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stNumberInput"] button {
    display: none !important;
}

/* Styling input, selectbox, multiselect bergaya neo-brutalist tajam */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] > div > div {
    background-color: var(--nb-surface) !important;
    border: 2px solid var(--nb-ink) !important;
    border-radius: 4px !important;
    box-shadow: 2px 2px 0px var(--nb-ink) !important;
}

div[data-baseweb="select"] > div:focus-within,
div[data-testid="stNumberInput"] > div > div:focus-within {
    box-shadow: 3px 3px 0px var(--nb-forest) !important;
    border-color: var(--nb-forest) !important;
}

/* Kontainer border native Streamlit dengan hard shadow */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink) !important;
    border-radius: 6px !important;
    box-shadow: 5px 5px 0px var(--nb-ink);
    padding: 0.45rem 0.65rem;
}

/* Navigasi sidebar neo-brutalist */
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-radius: 4px;
    padding: 0.55rem 0.8rem;
    margin-bottom: 0.45rem;
    box-shadow: 3px 3px 0px var(--nb-ink);
    font-weight: 600;
    transition: transform 0.1s ease, box-shadow 0.1s ease, background-color 0.1s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: var(--nb-sand-tint);
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0px var(--nb-ink);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: var(--nb-forest) !important;
    color: #FFFFFF !important;
    box-shadow: 4px 4px 0px var(--nb-ink) !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

.nb-tag {
    display: inline-block;
    padding: 4px 12px;
    background-color: var(--nb-sand-tint);
    border: 2px solid var(--nb-ink);
    border-radius: 3px;
    box-shadow: 2px 2px 0px var(--nb-ink);
    color: var(--nb-ink);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.7rem;
}

.nb-hero {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-radius: 6px;
    box-shadow: 6px 6px 0px var(--nb-ink);
    padding: 1.85rem 2rem;
    margin-bottom: 1.4rem;
}

.nb-hero-title {
    font-size: 2.05rem;
    font-weight: 700;
    color: var(--nb-ink);
    line-height: 1.18;
    margin: 0.15rem 0 0.65rem 0;
}

.nb-hero-sub {
    font-size: 0.98rem;
    color: var(--nb-muted);
    line-height: 1.6;
    margin: 0;
    max-width: 900px;
}

.nb-kpi {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-radius: 6px;
    box-shadow: 4px 4px 0px var(--nb-ink);
    padding: 1.05rem 1.15rem;
    height: 100%;
}

.nb-kpi-tint {
    background-color: var(--nb-sage-tint);
}

.nb-kpi-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--nb-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.nb-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--nb-ink);
    margin-top: 0.35rem;
    line-height: 1.15;
}

.nb-kpi-note {
    font-size: 0.8rem;
    color: var(--nb-forest);
    margin-top: 0.35rem;
    font-weight: 600;
}

.nb-card {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-radius: 6px;
    box-shadow: 5px 5px 0px var(--nb-ink);
    padding: 1.35rem 1.45rem;
    height: 100%;
}

.nb-menu-card {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-top: 6px solid var(--nb-forest);
    border-radius: 6px;
    box-shadow: 4px 4px 0px var(--nb-ink);
    padding: 1.05rem 1.15rem;
    height: 100%;
}

.nb-valuation-box {
    background-color: var(--nb-forest);
    color: #FFFFFF;
    border: 2px solid var(--nb-ink);
    border-radius: 6px;
    box-shadow: 6px 6px 0px var(--nb-ink);
    padding: 1.45rem 1.55rem;
    margin-bottom: 1rem;
}

.nb-val-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #D5E2DA;
    font-weight: 600;
}

.nb-val-price {
    font-size: 2.45rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0.25rem 0 0.4rem 0;
    line-height: 1.08;
}

.nb-val-range {
    display: inline-block;
    background-color: var(--nb-ink);
    color: #F4F3EE;
    padding: 4px 10px;
    border-radius: 3px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
}

.nb-mini-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-bottom: 1rem;
}

.nb-mini-box {
    background-color: var(--nb-surface);
    border: 2px solid var(--nb-ink);
    border-radius: 5px;
    box-shadow: 3px 3px 0px var(--nb-ink);
    padding: 0.75rem 0.85rem;
}

.nb-mini-lbl {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.69rem;
    color: var(--nb-muted);
    text-transform: uppercase;
    font-weight: 600;
}

.nb-mini-val {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--nb-ink);
    margin-top: 0.22rem;
}

hr {
    border: none;
    border-top: 2px solid var(--nb-ink);
    margin: 0.9rem 0;
}
</style>
"""
st.markdown(NEO_BRUTAL_CSS, unsafe_allow_html=True)


# ==============================================================================
# PEMUATAN ARTEFAK & UTILITAS PREDIKSI
# ==============================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def format_rupiah(nilai: float) -> str:
    if nilai >= 1e9:
        return f"Rp {nilai / 1e9:,.2f} Miliar"
    return f"Rp {nilai / 1e6:,.0f} Juta"


def opt_or_nan(val):
    return np.nan if (val is None or val == OPT_KOSONG) else val


def style_plotly_brutal(fig, height: int = 310, x_title: str = "", y_title: str = ""):
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=24, t=28, b=14),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Space Grotesk, sans-serif", color="#161A17", size=12),
        xaxis=dict(
            title=x_title,
            showline=True,
            linewidth=2,
            linecolor="#161A17",
            gridcolor="#E5E3DC",
            zeroline=False,
        ),
        yaxis=dict(
            title=y_title,
            showline=True,
            linewidth=2,
            linecolor="#161A17",
            gridcolor="#E5E3DC",
            zeroline=False,
        ),
    )
    return fig


def build_feature_frame(raw_inputs: dict, meta: dict) -> pd.DataFrame:
    lt = float(raw_inputs["luas_tanah"])
    lb = float(raw_inputs["luas_bangunan"])
    kt = float(raw_inputs["kamar_tidur"])
    km = float(raw_inputs["kamar_mandi"])
    lantai_raw = raw_inputs.get("lantai", np.nan)
    lantai_calc = 1.0 if pd.isna(lantai_raw) else float(lantai_raw)
    lokasi_clean = str(raw_inputs["lokasi"]).strip().lower()

    kondisi_map = meta.get(
        "kondisi_map",
        {"Butuh Renovasi": 1.0, "Sudah Renovasi": 2.0, "Bagus": 3.0, "Bagus Sekali": 4.0, "Baru": 5.0},
    )
    jalan_map = meta.get(
        "lebar_jalan_map",
        {"1 Mobil": 1.0, "2 Mobil": 2.0, "3 Mobil": 3.0, "4 Mobil": 4.0},
    )

    row = dict(raw_inputs)
    row["lokasi"] = lokasi_clean
    row.setdefault("kondisi_perabotan", "Unfurnished")
    row["wilayah"] = meta.get("wilayah_map", {}).get(lokasi_clean, "lainnya")
    row["skor_kondisi"] = kondisi_map.get(raw_inputs.get("kondisi_properti"), np.nan)
    row["lebar_jalan_mobil"] = jalan_map.get(raw_inputs.get("lebar_jalan"), np.nan)
    row["rasio_bangunan_tanah"] = lb / lt if lt > 0 else np.nan
    row["sisa_lahan"] = max(0.0, lt - lb)
    row["total_kamar"] = kt + km
    row["luas_per_kamar"] = lb / (kt + km) if (kt + km) > 0 else lb
    row["luas_per_lantai"] = lb / lantai_calc if lantai_calc > 0 else lb
    row["log_luas_tanah"] = float(np.log1p(lt))
    row["log_luas_bangunan"] = float(np.log1p(lb))
    row["interaksi_luas"] = float(np.log1p(lt * lb))
    row["efisiensi_ruang"] = lb + 0.5 * lt

    ordered = {col: row.get(col, np.nan) for col in meta["feature_order"]}
    df_out = pd.DataFrame([ordered])
    for c_cat in meta.get("fitur_kategorikal", []):
        if c_cat in df_out.columns:
            df_out[c_cat] = df_out[c_cat].astype("object")
    return df_out


def predict_price(raw_inputs: dict, model, meta: dict) -> float:
    df_in = build_feature_frame(raw_inputs, meta)
    pred_log = model.predict(df_in)[0]
    return float(np.expm1(pred_log))


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Artefak model belum ditemukan di folder artifacts/. "
        "Jalankan notebook terlebih dahulu untuk menghasilkan model dan metadata."
    )
    st.stop()

model = load_model()
meta = load_metadata()
ev = meta["evaluation"]
kec_stats = meta["kecamatan_stats"]
opsi = meta["kategori_opsi"]
daftar_kecamatan = opsi.get(
    "lokasi_terurut",
    sorted(kec_stats.keys(), key=lambda k: kec_stats[k]["median_juta"], reverse=True),
)


# ==============================================================================
# NAVIGASI SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="nb-tag">SURABAYA VALUATION</div>', unsafe_allow_html=True)
    st.markdown("### Navigasi Menu")
    halaman = st.radio(
        "Pilih Halaman",
        [
            "Tentang Aplikasi",
            "Wawasan Pasar Surabaya",
            "Simulasi What-If",
            "Prediksi Harga Rumah",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="nb-card" style="padding: 1rem 1.05rem; background-color: #FFFFFF;">
            <div class="nb-kpi-label" style="margin-bottom: 0.45rem;">Ringkasan Basis Data</div>
            <div style="font-size: 0.86rem; color: #161A17; line-height: 1.7; font-weight: 500;">
                Sampel Bersih: <b>{meta["dataset_rows_clean"]:,} unit</b><br>
                Lokasi: <b>{len(kec_stats)} Kecamatan</b><br>
                Wilayah: <b>5 Zona Kota</b><br>
                Skor R2: <b>{ev["r2_log"]:.2f}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 1: TENTANG APLIKASI
# ==============================================================================
if halaman == "Tentang Aplikasi":
    st.markdown(
        """
        <div class="nb-hero">
            <div class="nb-tag">DATA SCIENCE DECISION SUPPORT</div>
            <h1 class="nb-hero-title">Sistem Valuasi Harga Rumah Kota Surabaya</h1>
            <p class="nb-hero-sub">
                Platform estimasi nilai pasar wajar hunian residensial di Kota Surabaya berbasis pemodelan prediktif Data Science.
                Membantu pembeli, pemilik properti, maupun analis kredit memperoleh tolok ukur harga yang objektif berdasarkan
                lokasi kecamatan, ukuran lahan serta bangunan, kondisi fisik, legalitas, dan akses jalan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="nb-kpi">
                <div class="nb-kpi-label">Basis Data Properti</div>
                <div class="nb-kpi-value">{meta["dataset_rows_clean"]:,} Unit</div>
                <div class="nb-kpi-note">Listing pasar Surabaya terverifikasi</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="nb-kpi nb-kpi-tint">
                <div class="nb-kpi-label">Cakupan Wilayah</div>
                <div class="nb-kpi-value">{len(kec_stats)} Kecamatan</div>
                <div class="nb-kpi-note">Pusat, Barat, Timur, Selatan, Utara</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="nb-kpi">
                <div class="nb-kpi-label">Toleransi Kewajaran</div>
                <div class="nb-kpi-value">+/- {ev["mape_pct"]:.1f}%</div>
                <div class="nb-kpi-note">Rentang patokan negosiasi harga</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="nb-kpi nb-kpi-tint">
                <div class="nb-kpi-label">Daya Jelaskan Fitur</div>
                <div class="nb-kpi-value">{ev["r2_log"]*100:.1f}%</div>
                <div class="nb-kpi-note">Variasi harga tertangkap model</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.1, 1.0], gap="large")
    with c_left:
        st.markdown(
            """
            <div class="nb-card">
                <div class="nb-kpi-label" style="margin-bottom: 0.45rem;">Latar Belakang Masalah</div>
                <h3 style="margin: 0 0 0.7rem 0; font-size: 1.18rem;">Mengatasi Penaksiran Harga Subjektif</h3>
                <p style="color: #161A17; line-height: 1.65; margin-bottom: 0.8rem;">
                    Pada pasar sekunder properti Surabaya, dua rumah dengan luas tanah dan bangunan serupa kerap dipasarkan dengan selisih
                    ratusan juta Rupiah karena penetapan harga masih didominasi perkiraan subjektif.
                </p>
                <p style="color: #161A17; line-height: 1.65; margin: 0;">
                    Dengan mempelajari ribuan data penawaran nyata di Surabaya, sistem ini memberi acuan nilai pasar objektif, batas wajar
                    negosiasi, serta perbandingan langsung terhadap tingkat harga di kecamatan bersangkutan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            """
            <div class="nb-card" style="background-color: #EDE8D7;">
                <div class="nb-kpi-label" style="margin-bottom: 0.45rem;">Fleksibilitas Pengisian</div>
                <h3 style="margin: 0 0 0.7rem 0; font-size: 1.18rem;">Input Inti & Atribut Opsional</h3>
                <p style="color: #161A17; line-height: 1.65; margin-bottom: 0.8rem;">
                    Kalkulator hanya mewajibkan lima informasi utama: <b>kecamatan, luas tanah, luas bangunan, kamar tidur, dan kamar mandi</b>.
                </p>
                <p style="color: #161A17; line-height: 1.65; margin: 0;">
                    Atribut tambahan seperti lebar jalan, daya listrik, jumlah lantai, kondisi bangunan, atau sertifikat dapat dikosongkan
                    lewat pilihan <b>Tidak Diketahui (Otomatis Sistem)</b> apabila detail rumah belum tersedia.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            """
            <div class="nb-menu-card">
                <div class="nb-kpi-label">02 / Eksplorasi</div>
                <div style="font-size: 1.05rem; font-weight: 700; margin: 0.3rem 0 0.45rem 0;">Wawasan Pasar Surabaya</div>
                <div style="font-size: 0.86rem; color: #4A514C; line-height: 1.55;">
                    Bandingkan median harga, kuartil Q1-Q3, serta harga per m2 di 27 kecamatan dan faktor penggerak nilai rumah.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="nb-menu-card">
                <div class="nb-kpi-label">03 / Eksperimen</div>
                <div style="font-size: 1.05rem; font-weight: 700; margin: 0.3rem 0 0.45rem 0;">Simulasi What-If</div>
                <div style="font-size: 0.86rem; color: #4A514C; line-height: 1.55;">
                    Ukur proyeksi kenaikan harga akibat renovasi perluasan bangunan serta bandingkan properti identik lintas kecamatan.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="nb-menu-card">
                <div class="nb-kpi-label">04 / Valuasi</div>
                <div style="font-size: 1.05rem; font-weight: 700; margin: 0.3rem 0 0.45rem 0;">Prediksi Harga Rumah</div>
                <div style="font-size: 0.86rem; color: #4A514C; line-height: 1.55;">
                    Hitung estimasi harga wajar properti Anda beserta rentang kewajaran pasar dan posisinya di kecamatan terpilih.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# HALAMAN 2: WAWASAN PASAR SURABAYA
# ==============================================================================
elif halaman == "Wawasan Pasar Surabaya":
    st.markdown("## Wawasan Pasar & Faktor Penggerak Harga Surabaya")
    st.caption("Peta variasi harga residensial pada 5 wilayah dan 27 kecamatan Surabaya beserta faktor paling menentukan nilai rumah.")

    w_col1, w_col2 = st.columns([1.0, 1.0], gap="large")
    df_w = pd.DataFrame.from_dict(kec_stats, orient="index").reset_index().rename(columns={"index": "Kecamatan"})
    df_w["Kecamatan"] = df_w["Kecamatan"].str.title()

    with w_col1:
        with st.container(border=True):
            st.markdown("#### Median Harga per Wilayah")
            wil_sum = df_w.groupby("wilayah", as_index=False).agg(
                Jumlah_Unit=("count", "sum"),
                Median_Juta=("median_juta", "median"),
            ).sort_values("Median_Juta", ascending=True)
            fig_w = px.bar(
                wil_sum,
                x="Median_Juta",
                y="wilayah",
                orientation="h",
                text=wil_sum["Median_Juta"].map(lambda v: f"Rp {v/1000:.2f} M"),
                color_discrete_sequence=["#2F4538"],
            )
            fig_w.update_traces(
                textposition="outside",
                marker_line_color="#161A17",
                marker_line_width=1.5,
            )
            style_plotly_brutal(fig_w, height=320, x_title="Median Harga Kecamatan (Juta Rp)")
            st.plotly_chart(fig_w, use_container_width=True)

    with w_col2:
        with st.container(border=True):
            st.markdown("#### Faktor Paling Mempengaruhi Harga")
            imp_df = pd.DataFrame(meta["top_features"]).sort_values("importance", ascending=True)
            label_ramah = {
                "efisiensi_ruang": "Kombinasi Luas Bangunan & Tanah",
                "interaksi_luas": "Skala Interaksi Lahan x Bangunan",
                "lokasi": "Lokasi Kecamatan",
                "luas_tanah": "Luas Tanah (m2)",
                "kamar_mandi": "Jumlah Kamar Mandi",
                "daya_listrik": "Kapasitas Daya Listrik",
                "luas_per_lantai": "Luas Bangunan per Lantai",
                "rasio_bangunan_tanah": "Rasio Bangunan / Tanah",
                "luas_per_kamar": "Rata-rata Luas per Kamar",
                "luas_bangunan": "Luas Bangunan (m2)",
                "total_kamar": "Total Kamar (Tidur + Mandi)",
                "kamar_tidur": "Jumlah Kamar Tidur",
                "lantai": "Jumlah Lantai",
                "kondisi_properti": "Kondisi Bangunan",
                "lebar_jalan": "Akses Lebar Jalan",
                "sertifikat": "Legalitas Sertifikat",
                "sumber_air": "Sumber Air",
                "hadap": "Arah Hadap",
                "hook": "Posisi Hook",
                "skor_kondisi": "Kondisi Bangunan",
                "lebar_jalan_mobil": "Akses Lebar Jalan",
            }
            imp_df["Faktor"] = imp_df["fitur"].map(lambda f: label_ramah.get(f, f.replace("_", " ").title()))
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="Faktor",
                orientation="h",
                color_discrete_sequence=["#7E9987"],
            )
            fig_imp.update_traces(marker_line_color="#161A17", marker_line_width=1.5)
            style_plotly_brutal(fig_imp, height=320, x_title="Kontribusi Relatif Penentu Harga")
            st.plotly_chart(fig_imp, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Statistik Harga Pasar Per Kecamatan")
        wilayah_list = ["Semua Wilayah"] + sorted(df_w["wilayah"].unique().tolist())
        wil_filter = st.selectbox("Filter Wilayah Surabaya", options=wilayah_list, index=0)
        df_view = df_w if wil_filter == "Semua Wilayah" else df_w[df_w["wilayah"] == wil_filter]
        df_view = df_view.sort_values("median_juta", ascending=False)

        k_col1, k_col2 = st.columns([1.15, 1.0], gap="large")
        with k_col1:
            top_v = df_view.head(15).sort_values("median_juta", ascending=True)
            fig_kec = px.bar(
                top_v,
                x="median_juta",
                y="Kecamatan",
                color="wilayah",
                orientation="h",
                text=top_v["median_juta"].map(lambda v: f"Rp {v/1000:.2f} M"),
                color_discrete_sequence=["#2F4538", "#4C6B59", "#7E9987", "#C5D2C8", "#DFD7C2"],
            )
            fig_kec.update_traces(
                textposition="outside",
                marker_line_color="#161A17",
                marker_line_width=1.2,
            )
            style_plotly_brutal(fig_kec, height=420, x_title="Median Harga (Juta Rp)")
            fig_kec.update_layout(legend_title="Wilayah")
            st.plotly_chart(fig_kec, use_container_width=True)

        with k_col2:
            tabel_kec = df_view[["Kecamatan", "wilayah", "count", "q1_juta", "median_juta", "q3_juta", "median_m2_juta"]].rename(
                columns={
                    "wilayah": "Wilayah",
                    "count": "Sampel",
                    "q1_juta": "Q1 (Jt)",
                    "median_juta": "Median (Jt)",
                    "q3_juta": "Q3 (Jt)",
                    "median_m2_juta": "Median Rp/m2 (Jt)",
                }
            )
            st.dataframe(tabel_kec, use_container_width=True, height=420, hide_index=True)


# ==============================================================================
# HALAMAN 3: SIMULASI WHAT-IF
# ==============================================================================
elif halaman == "Simulasi What-If":
    st.markdown("## Simulasi What-If: Sensitivitas Luas & Lokasi")
    st.caption(
        "Uji proyeksi perubahan nilai rumah ketika luas bangunan ditambah atau ketika spesifikasi identik dibandingkan antar-kecamatan."
    )

    base_p = st.session_state.get(
        "last_profile",
        {
            "lokasi": "rungkut", "kamar_tidur": 3, "kamar_mandi": 2,
            "luas_tanah": 120, "luas_bangunan": 110, "sertifikat": "SHM - Sertifikat Hak Milik",
            "daya_listrik": 2200.0, "ruang_makan": "Ya", "ruang_tamu": "Ya",
            "lantai": 2.0, "hadap": "Utara", "terjangkau_internet": "Ya",
            "lebar_jalan": "2 Mobil", "sumber_air": "PAM atau PDAM",
            "hook": "Tidak", "kondisi_properti": "Bagus",
        },
    )

    sim_c1, sim_c2 = st.columns([1.0, 1.0], gap="large")

    with sim_c1:
        with st.container(border=True):
            st.markdown("#### Simulasi Penambahan Luas Bangunan")
            maks_ekspansi = st.slider("Rentang Ekspansi Bangunan (+m2)", 20, 160, 100, step=20)
            kec_sim = st.selectbox(
                "Kecamatan Referensi",
                options=daftar_kecamatan,
                index=daftar_kecamatan.index(base_p["lokasi"]) if base_p["lokasi"] in daftar_kecamatan else 0,
                format_func=lambda k: f"{k.title()} ({kec_stats[k]['wilayah']})",
            )

            tambahan = list(range(0, maks_ekspansi + 1, 20))
            harga_kurva = []
            lt_base = float(base_p["luas_tanah"])
            lb_base = float(base_p["luas_bangunan"])
            lantai_base = 1.0 if pd.isna(base_p.get("lantai", 2.0)) else float(base_p["lantai"])
            for delta in tambahan:
                lb_baru = lb_base + delta
                lantai_baru = max(lantai_base, 2.0 if lb_baru > lt_base * 1.1 else 1.0)
                p_var = dict(base_p, lokasi=kec_sim, luas_bangunan=lb_baru, lantai=lantai_baru)
                harga_kurva.append(predict_price(p_var, model, meta) / 1e9)

            df_kurva = pd.DataFrame({
                "Luas_Bangunan": [int(lb_base + d) for d in tambahan],
                "Estimasi_Miliar": harga_kurva,
            })
            kenaikan_total_jt = (harga_kurva[-1] - harga_kurva[0]) * 1000

            fig_k = px.line(
                df_kurva,
                x="Luas_Bangunan",
                y="Estimasi_Miliar",
                markers=True,
                color_discrete_sequence=["#2F4538"],
            )
            fig_k.update_traces(
                line=dict(width=3),
                marker=dict(size=9, color="#DFD7C2", line=dict(width=2, color="#161A17")),
            )
            style_plotly_brutal(fig_k, height=310, x_title="Total Luas Bangunan (m2)", y_title="Estimasi Nilai (Miliar Rp)")
            st.plotly_chart(fig_k, use_container_width=True)
            st.markdown(
                f"""
                <div class="nb-card" style="padding: 0.75rem 0.95rem; background-color: #DCE5DF; box-shadow: 3px 3px 0px #161A17;">
                    Ekspansi <b>+{maks_ekspansi} m2</b> di <b>{kec_sim.title()}</b> (dari {int(lb_base)} m2 ke {int(lb_base + maks_ekspansi)} m2)
                    memproyeksikan kenaikan nilai sekitar <b>+Rp {kenaikan_total_jt:,.0f} Juta</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with sim_c2:
        with st.container(border=True):
            st.markdown("#### Komparasi Nilai Lintas Kecamatan")
            default_pilihan = [k for k in ["dukuh pakis", "wiyung", "mulyorejo", "rungkut", "benowo"] if k in daftar_kecamatan]
            kec_banding = st.multiselect(
                "Pilih Kecamatan Pembanding (Spesifikasi Identik)",
                options=daftar_kecamatan,
                default=default_pilihan,
                format_func=lambda k: k.title(),
            )
            if not kec_banding:
                kec_banding = default_pilihan[:3]

            rows_cmp = []
            for kc in kec_banding:
                h_est = predict_price(dict(base_p, lokasi=kc), model, meta)
                rows_cmp.append({
                    "Kecamatan": kc.title(),
                    "Wilayah": kec_stats[kc]["wilayah"],
                    "Estimasi_Miliar": h_est / 1e9,
                })
            df_cmp = pd.DataFrame(rows_cmp).sort_values("Estimasi_Miliar", ascending=True)

            fig_cmp = px.bar(
                df_cmp,
                x="Estimasi_Miliar",
                y="Kecamatan",
                color="Wilayah",
                orientation="h",
                text=df_cmp["Estimasi_Miliar"].map(lambda v: f"Rp {v:,.2f} M"),
                color_discrete_sequence=["#2F4538", "#4C6B59", "#7E9987", "#C5D2C8", "#DFD7C2"],
            )
            fig_cmp.update_traces(
                textposition="outside",
                marker_line_color="#161A17",
                marker_line_width=1.4,
            )
            style_plotly_brutal(fig_cmp, height=310, x_title="Taksiran Harga (Miliar Rp)")
            fig_cmp.update_layout(legend_title="Wilayah")
            st.plotly_chart(fig_cmp, use_container_width=True)
            st.caption(
                f"Profil seragam: LT {int(lt_base)} m2, LB {int(lb_base)} m2, {int(base_p['kamar_tidur'])} KT, {int(lantai_base)} lantai."
            )


# ==============================================================================
# HALAMAN 4 (TERAKHIR): PREDIKSI HARGA RUMAH
# ==============================================================================
else:
    st.markdown("## Prediksi Harga Wajar Rumah Surabaya")
    st.caption(
        "Dropdown diurutkan dari dampak kenaikan harga tertinggi ke terendah. Atribut opsional boleh dikosongkan melalui opsi 'Tidak Diketahui (Otomatis Sistem)'."
    )

    col_inp, col_out = st.columns([1.22, 1.0], gap="large")

    with col_inp:
        with st.container(border=True):
            st.markdown("#### 1. Spesifikasi Inti (Wajib Diisi)")
            default_kec_idx = daftar_kecamatan.index("rungkut") if "rungkut" in daftar_kecamatan else 0
            kec_pilih = st.selectbox(
                "Kecamatan Lokasi (Urut Median Harga Tertinggi - Terendah)",
                options=daftar_kecamatan,
                index=default_kec_idx,
                format_func=lambda k: f"{k.title()} - Surabaya {kec_stats[k]['wilayah']} (Median Rp {kec_stats[k]['median_juta']/1000:.2f} M)",
            )

            w1, w2, w3, w4 = st.columns(4)
            luas_tanah = w1.number_input("Luas Tanah (m2)", min_value=26, max_value=850, value=120, step=1)
            luas_bangunan = w2.number_input("Luas Bangunan (m2)", min_value=32, max_value=850, value=110, step=1)
            kamar_tidur = w3.number_input("Kamar Tidur", min_value=1, max_value=12, value=3, step=1)
            kamar_mandi = w4.number_input("Kamar Mandi", min_value=1, max_value=10, value=2, step=1)

            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("#### 2. Spesifikasi Pelengkap (Opsional - Boleh Kosong)")

            def opsi_dropdown(key_name, fallback):
                base_list = opsi.get(key_name, fallback)
                return list(base_list) + [OPT_KOSONG]

            o1, o2, o3 = st.columns(3)
            urutan_kondisi = ["Baru", "Bagus Sekali", "Bagus", "Sudah Renovasi", "Butuh Renovasi"]
            kondisi_ada = opsi.get("kondisi_properti", urutan_kondisi)
            kondisi_list = [k for k in urutan_kondisi if k in kondisi_ada] + [k for k in kondisi_ada if k not in urutan_kondisi] + [OPT_KOSONG]
            kondisi_pilih = o1.selectbox(
                "Kondisi Bangunan",
                options=kondisi_list,
                index=kondisi_list.index("Bagus") if "Bagus" in kondisi_list else 0,
            )

            jalan_list = opsi_dropdown("lebar_jalan", ["4 Mobil", "3 Mobil", "2 Mobil", "1 Mobil"])
            jalan_pilih = o2.selectbox(
                "Lebar Akses Jalan",
                options=jalan_list,
                index=jalan_list.index("2 Mobil") if "2 Mobil" in jalan_list else 0,
            )

            sertifikat_list = opsi_dropdown("sertifikat", ["SHM - Sertifikat Hak Milik"])
            sertifikat_pilih = o3.selectbox(
                "Legalitas Sertifikat",
                options=sertifikat_list,
                index=sertifikat_list.index("SHM - Sertifikat Hak Milik") if "SHM - Sertifikat Hak Milik" in sertifikat_list else 0,
            )

            o4, o5, o6 = st.columns(3)
            daya_opsi = [11000.0, 6600.0, 5500.0, 4400.0, 3500.0, 2200.0, 1300.0, 900.0, OPT_KOSONG]
            daya_pilih = o4.selectbox(
                "Daya Listrik (VA)",
                options=daya_opsi,
                index=daya_opsi.index(2200.0),
                format_func=lambda x: x if x == OPT_KOSONG else f"{int(x):,} VA",
            )

            lantai_opsi = [4.0, 3.0, 2.0, 1.0, OPT_KOSONG]
            lantai_pilih = o5.selectbox(
                "Jumlah Lantai",
                options=lantai_opsi,
                index=lantai_opsi.index(2.0),
                format_func=lambda x: x if x == OPT_KOSONG else f"{int(x)} Lantai",
            )

            air_list = opsi_dropdown("sumber_air", ["PAM atau PDAM"])
            air_pilih = o6.selectbox(
                "Sumber Air",
                options=air_list,
                index=air_list.index("PAM atau PDAM") if "PAM atau PDAM" in air_list else 0,
            )

            o7, o8, o9 = st.columns(3)
            hadap_list = opsi_dropdown("hadap", ["Utara", "Selatan", "Timur", "Barat"])
            hadap_pilih = o7.selectbox("Arah Hadap", options=hadap_list, index=0)

            hook_list = opsi_dropdown("hook", ["Ya", "Tidak"])
            hook_pilih = o8.selectbox("Posisi Hook", options=hook_list, index=hook_list.index("Tidak") if "Tidak" in hook_list else 0)

            tamu_list = opsi_dropdown("ruang_tamu", ["Ya", "Tidak"])
            tamu_pilih = o9.selectbox("Ruang Tamu", options=tamu_list, index=0)

            o10, o11 = st.columns(2)
            makan_list = opsi_dropdown("ruang_makan", ["Ya", "Tidak"])
            makan_pilih = o10.selectbox("Ruang Makan", options=makan_list, index=0)

            net_list = opsi_dropdown("terjangkau_internet", ["Ya", "Tidak"])
            net_pilih = o11.selectbox("Akses Internet", options=net_list, index=0)

            st.caption(
                "Pengisian otomatis untuk opsi 'Tidak Diketahui (Otomatis Sistem)': atribut numerik (daya listrik, jumlah lantai) "
                "diisi memakai nilai median pasar Surabaya, sedangkan atribut kategori diisi memakai kategori terbanyak (modus)."
            )

        profil_aktif = {
            "lokasi": kec_pilih,
            "kamar_tidur": kamar_tidur,
            "kamar_mandi": kamar_mandi,
            "luas_tanah": luas_tanah,
            "luas_bangunan": luas_bangunan,
            "sertifikat": opt_or_nan(sertifikat_pilih),
            "daya_listrik": opt_or_nan(daya_pilih),
            "ruang_makan": opt_or_nan(makan_pilih),
            "ruang_tamu": opt_or_nan(tamu_pilih),
            "lantai": opt_or_nan(lantai_pilih),
            "hadap": opt_or_nan(hadap_pilih),
            "terjangkau_internet": opt_or_nan(net_pilih),
            "lebar_jalan": opt_or_nan(jalan_pilih),
            "sumber_air": opt_or_nan(air_pilih),
            "hook": opt_or_nan(hook_pilih),
            "kondisi_properti": opt_or_nan(kondisi_pilih),
        }
        st.session_state["last_profile"] = profil_aktif

    with col_out:
        pred_rp = predict_price(profil_aktif, model, meta)
        mape_dec = ev["mape_pct"] / 100.0
        bawah_rp = pred_rp * (1 - mape_dec)
        atas_rp = pred_rp * (1 + mape_dec)
        harga_m2_bg = pred_rp / max(1.0, float(luas_bangunan))

        info_k = kec_stats[kec_pilih]
        median_kec_rp = info_k["median_juta"] * 1e6
        q1_kec_rp = info_k["q1_juta"] * 1e6
        q3_kec_rp = info_k["q3_juta"] * 1e6
        diff_pct = (pred_rp - median_kec_rp) / median_kec_rp * 100

        st.markdown(
            f"""
            <div class="nb-valuation-box">
                <div class="nb-val-tag">Taksiran Nilai Pasar Wajar - {kec_pilih.title()} ({info_k["wilayah"]})</div>
                <div class="nb-val-price">{format_rupiah(pred_rp)}</div>
                <div class="nb-val-range">
                    Rentang Wajar (+/-{ev["mape_pct"]:.1f}%): {format_rupiah(bawah_rp)} - {format_rupiah(atas_rp)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="nb-mini-grid">
                <div class="nb-mini-box">
                    <div class="nb-mini-lbl">Harga / m2</div>
                    <div class="nb-mini-val">Rp {harga_m2_bg/1e6:,.1f} jt</div>
                </div>
                <div class="nb-mini-box">
                    <div class="nb-mini-lbl">Median {kec_pilih.title()}</div>
                    <div class="nb-mini-val">{format_rupiah(median_kec_rp)}</div>
                </div>
                <div class="nb-mini-box">
                    <div class="nb-mini-lbl">vs Median</div>
                    <div class="nb-mini-val">{diff_pct:+.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            bench_df = pd.DataFrame({
                "Kategori": ["Kuartil Bawah (Q1)", "Median Kecamatan", "Kuartil Atas (Q3)", "Taksiran Unit Ini"],
                "Nilai_Miliar": [q1_kec_rp / 1e9, median_kec_rp / 1e9, q3_kec_rp / 1e9, pred_rp / 1e9],
                "Warna": ["#DFD7C2", "#AFC1B3", "#7E9987", "#2F4538"],
            })
            fig_b = px.bar(
                bench_df,
                x="Kategori",
                y="Nilai_Miliar",
                color="Kategori",
                color_discrete_map={r["Kategori"]: r["Warna"] for _, r in bench_df.iterrows()},
                text=bench_df["Nilai_Miliar"].map(lambda v: f"Rp {v:,.2f} M"),
            )
            fig_b.update_traces(
                textposition="outside",
                marker_line_color="#161A17",
                marker_line_width=1.5,
            )
            style_plotly_brutal(fig_b, height=275, y_title="Harga (Miliar Rp)")
            fig_b.update_layout(
                showlegend=False,
                title=dict(
                    text=f"Posisi Terhadap Pasar {kec_pilih.title()} (n={info_k['count']} unit)",
                    font=dict(size=13, color="#161A17"),
                ),
            )
            st.plotly_chart(fig_b, use_container_width=True)

            rasio_bt = luas_bangunan / max(1, luas_tanah)
            catatan_pos = (
                "segmen premium (di atas kuartil atas Q3)"
                if pred_rp > q3_kec_rp
                else "rentang inti (Q1 - Q3)"
                if pred_rp >= q1_kec_rp
                else "segmen terjangkau (di bawah kuartil bawah Q1)"
            )
            st.markdown(
                f"Rasio kepadatan bangunan **{rasio_bt:.2f}x** ({luas_bangunan} m2 / {luas_tanah} m2 tanah) "
                f"dengan estimasi **Rp {harga_m2_bg/1e6:,.1f} jt/m2** (median kecamatan Rp {info_k['median_m2_juta']:,.1f} jt/m2), "
                f"menempatkan unit ini pada **{catatan_pos}** di {kec_pilih.title()}."
            )
