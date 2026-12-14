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
# GAYA VISUAL MINIMALIS ARSITEKTURAL (Warm Stone #E6E5DF + Forest Green #2F4538)
# ==============================================================================
CUSTOM_CSS = """
<style>
:root {
    --bg-stone: #E6E5DF;
    --bg-ivory: #F2F1EC;
    --card-white: #FAF9F6;
    --forest-dark: #2F4538;
    --sage-mid: #4C6B59;
    --sage-soft: #7E9987;
    --sage-pale: #AFC1B3;
    --ink-dark: #2B302C;
    --ink-muted: #5A625C;
    --hairline: #C9CCC4;
}

.stApp {
    background-color: var(--bg-stone);
    color: var(--ink-dark);
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-ivory);
    border-right: 1px solid var(--hairline);
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Hilangkan tombol + / - pada seluruh input angka */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stNumberInput"] button {
    display: none !important;
}

/* Styling kontainer Streamlit native agar rapi tanpa kotak HTML terpisah */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--card-white);
    border: 1px solid var(--hairline) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.5rem;
}

.ppt-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    border: 1px solid var(--sage-mid);
    color: var(--forest-dark);
    background-color: var(--card-white);
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}

.hero-banner {
    background: linear-gradient(135deg, #FAF9F6 0%, #EFECE3 100%);
    border: 1px solid var(--hairline);
    border-radius: 18px;
    padding: 1.9rem 2.1rem;
    margin-bottom: 1.25rem;
}

.hero-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--forest-dark);
    line-height: 1.24;
    margin: 0.25rem 0 0.6rem 0;
}

.hero-sub {
    font-size: 0.97rem;
    color: var(--ink-muted);
    line-height: 1.6;
    margin: 0;
}

.kpi-card {
    background-color: var(--card-white);
    border: 1px solid var(--hairline);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    height: 100%;
}

.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--forest-dark);
    margin-top: 0.35rem;
    line-height: 1.15;
}

.kpi-note {
    font-size: 0.8rem;
    color: var(--sage-mid);
    margin-top: 0.3rem;
    font-weight: 500;
}

.info-card {
    background-color: var(--card-white);
    border: 1px solid var(--hairline);
    border-radius: 16px;
    padding: 1.35rem 1.45rem;
    height: 100%;
}

.valuation-hero {
    background-color: var(--forest-dark);
    color: #FAF9F6;
    border-radius: 16px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 0.95rem;
}

.valuation-label {
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #AFC1B3;
    font-weight: 600;
}

.valuation-price {
    font-size: 2.35rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0.25rem 0 0.35rem 0;
    line-height: 1.1;
}

.valuation-range {
    font-size: 0.88rem;
    color: #E6E5DF;
}

.mini-stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.65rem;
    margin-bottom: 0.95rem;
}

.mini-stat {
    background-color: var(--card-white);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
}

.mini-stat-lbl {
    font-size: 0.74rem;
    color: var(--ink-muted);
    font-weight: 600;
}

.mini-stat-val {
    font-size: 1.04rem;
    font-weight: 700;
    color: var(--forest-dark);
    margin-top: 0.2rem;
}

.feature-pill-box {
    background-color: var(--card-white);
    border: 1px solid var(--hairline);
    border-top: 4px solid var(--forest-dark);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    height: 100%;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 0.45rem 0.75rem;
    margin-bottom: 0.25rem;
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: #E7E9E3;
    border-color: #C8CCC4;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
    return pd.DataFrame([ordered])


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
daftar_kecamatan = opsi.get("lokasi_terurut", sorted(kec_stats.keys(), key=lambda k: kec_stats[k]["median_juta"], reverse=True))


# ==============================================================================
# NAVIGASI SIDEBAR (Penjelasan & Wawasan -> Simulasi -> Prediksi Terakhir)
# ==============================================================================
with st.sidebar:
    st.markdown('<div class="ppt-pill">Surabaya Property Valuation</div>', unsafe_allow_html=True)
    st.markdown("### Menu Aplikasi")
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

    st.markdown("---")
    st.markdown(
        f"""
        <div class="info-card" style="padding: 1rem 1.05rem;">
            <div style="font-size: 0.74rem; font-weight: 700; color: #4C6B59; text-transform: uppercase;">
                Cakupan Data Aplikasi
            </div>
            <div style="font-size: 0.84rem; color: #2B302C; line-height: 1.65; margin-top: 0.4rem;">
                Basis Data: <b>{meta["dataset_rows_clean"]:,} unit</b> rumah<br>
                Cakupan Lokasi: <b>{len(kec_stats)} kecamatan</b><br>
                Pembagian Area: <b>5 wilayah kota</b><br>
                Tingkat Akurasi (R2): <b>{ev["r2_log"]:.2f}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 1: TENTANG APLIKASI (KONTEKS DATA SCIENCE & SOLUSI BISNIS)
# ==============================================================================
if halaman == "Tentang Aplikasi":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="ppt-pill">Sistem Pendukung Keputusan Berbasis Data Science</div>
            <h1 class="hero-title">Valuasi Harga Pasar Rumah Kota Surabaya</h1>
            <p class="hero-sub">
                Aplikasi analitik properti untuk menaksir harga pasar wajar rumah residensial di Kota Surabaya secara objektif
                berdasarkan lokasi kecamatan, dimensi fisik bangunan dan tanah, kondisi hunian, legalitas, serta akses lingkungan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Basis Data Properti</div>
                <div class="kpi-value">{meta["dataset_rows_clean"]:,} unit</div>
                <div class="kpi-note">Listing rumah terverifikasi di Surabaya</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Cakupan Wilayah</div>
                <div class="kpi-value">{len(kec_stats)} Kecamatan</div>
                <div class="kpi-note">Pusat, Barat, Timur, Selatan, Utara</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Toleransi Kewajaran Pasar</div>
                <div class="kpi-value">+/- {ev["mape_pct"]:.1f}%</div>
                <div class="kpi-note">Rentang patokan negosiasi harga</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Daya Jelaskan Model</div>
                <div class="kpi-value">{ev["r2_log"]*100:.1f}%</div>
                <div class="kpi-note">Variasi harga dijelaskan oleh fitur rumah</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.15, 1.0], gap="large")
    with c_left:
        st.markdown(
            """
            <div class="info-card">
                <h3 style="margin: 0 0 0.7rem 0; color: #2F4538; font-size: 1.15rem;">
                    Masalah yang Diselesaikan Aplikasi Ini
                </h3>
                <p style="color: #2B302C; line-height: 1.65; margin-bottom: 0.8rem;">
                    Di pasar properti sekunder Kota Surabaya, harga penawaran dua rumah dengan ukuran bangunan dan luas tanah yang mirip
                    kerap berbeda ratusan juta Rupiah karena penaksiran penjual atau perantara sering kali bersifat subjektif.
                </p>
                <p style="color: #2B302C; line-height: 1.65; margin: 0;">
                    Sistem ini memanfaatkan pemodelan <b>Data Science (Supervised Regression)</b> untuk mempelajari pola harga dari ribuan listing
                    historis di Surabaya, sehingga calon pembeli, pemilik rumah, maupun analis properti memiliki acuan nilai pasar yang terukur,
                    rentang batas wajar negosiasi, serta pembanding posisi harga terhadap kondisi pasar kecamatan terkait.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            """
            <div class="info-card">
                <h3 style="margin: 0 0 0.7rem 0; color: #2F4538; font-size: 1.15rem;">
                    Cakupan Fitur dan Input Fleksibel
                </h3>
                <p style="color: #2B302C; line-height: 1.65; margin-bottom: 0.8rem;">
                    Estimasi dihitung dari kombinasi <b>spesifikasi inti properti</b> (kecamatan, luas tanah, luas bangunan, kamar tidur, kamar mandi)
                    serta <b>atribut pelengkap</b> seperti kondisi bangunan, lebar akses jalan, sertifikat, daya listrik, lantai, sumber air, arah hadap, dan hook.
                </p>
                <p style="color: #2B302C; line-height: 1.65; margin: 0;">
                    Apabila informasi atribut pelengkap belum diketahui, pengguna tetap dapat mengosongkannya dengan memilih
                    <b>Tidak Diketahui (Otomatis Sistem)</b>; sistem akan menanganinya otomatis menggunakan nilai tipikal pasar Surabaya.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            """
            <div class="feature-pill-box">
                <div style="font-size: 0.75rem; font-weight: 700; color: #4C6B59; text-transform: uppercase;">Menu 2</div>
                <div style="font-size: 1.02rem; font-weight: 700; color: #2F4538; margin: 0.25rem 0 0.4rem 0;">Wawasan Pasar Surabaya</div>
                <div style="font-size: 0.85rem; color: #5A625C; line-height: 1.5;">
                    Jelajahi perbedaan harga median, rentang kuartil, serta harga per meter persegi di seluruh 27 kecamatan dan 5 wilayah Surabaya.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="feature-pill-box">
                <div style="font-size: 0.75rem; font-weight: 700; color: #4C6B59; text-transform: uppercase;">Menu 3</div>
                <div style="font-size: 1.02rem; font-weight: 700; color: #2F4538; margin: 0.25rem 0 0.4rem 0;">Simulasi What-If</div>
                <div style="font-size: 0.85rem; color: #5A625C; line-height: 1.5;">
                    Uji dampak perluasan luas bangunan terhadap kenaikan nilai properti serta bandingkan estimasi unit identik antar-kecamatan.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="feature-pill-box">
                <div style="font-size: 0.75rem; font-weight: 700; color: #4C6B59; text-transform: uppercase;">Menu 4</div>
                <div style="font-size: 1.02rem; font-weight: 700; color: #2F4538; margin: 0.25rem 0 0.4rem 0;">Prediksi Harga Rumah</div>
                <div style="font-size: 0.85rem; color: #5A625C; line-height: 1.5;">
                    Masukkan karakteristik rumah secara langsung untuk memperoleh estimasi harga pasar wajar dan perbandingan terhadap pasar lokalnya.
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
    st.caption("Gambaran struktur harga properti di 5 wilayah dan 27 kecamatan Surabaya beserta faktor dominan penentu nilai hunian.")

    w_col1, w_col2 = st.columns([1.0, 1.0], gap="large")
    df_w = pd.DataFrame.from_dict(kec_stats, orient="index").reset_index().rename(columns={"index": "Kecamatan"})
    df_w["Kecamatan"] = df_w["Kecamatan"].str.title()

    with w_col1:
        with st.container(border=True):
            st.markdown("#### Median Harga per Wilayah Surabaya")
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
            fig_w.update_layout(
                height=320,
                margin=dict(l=10, r=25, t=10, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                xaxis_title="Median Harga Kecamatan (Juta Rp)",
                yaxis_title="",
            )
            fig_w.update_traces(textposition="outside")
            st.plotly_chart(fig_w, use_container_width=True)

    with w_col2:
        with st.container(border=True):
            st.markdown("#### Faktor Paling Berpengaruh Terhadap Harga")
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
                "skor_kondisi": "Kondisi Bangunan",
                "lebar_jalan_mobil": "Akses Lebar Jalan",
            }
            imp_df["Faktor"] = imp_df["fitur"].map(lambda f: label_ramah.get(f, f.replace("_", " ").title()))
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="Faktor",
                orientation="h",
                color_discrete_sequence=["#4C6B59"],
            )
            fig_imp.update_layout(
                height=320,
                margin=dict(l=10, r=20, t=10, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                xaxis_title="Kontribusi Relatif Penentu Harga",
                yaxis_title="",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Statistik Harga Pasar Per Kecamatan")
        wilayah_list = ["Semua Wilayah"] + sorted(df_w["wilayah"].unique().tolist())
        wil_filter = st.selectbox("Filter Wilayah Kota Surabaya", options=wilayah_list, index=0)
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
                color_discrete_sequence=["#2F4538", "#4C6B59", "#7E9987", "#AFC1B3", "#5A625C"],
            )
            fig_kec.update_layout(
                height=420,
                margin=dict(l=10, r=25, t=10, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                xaxis_title="Median Harga (Juta Rp)",
                yaxis_title="",
                legend_title="Wilayah",
            )
            fig_kec.update_traces(textposition="outside")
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
        "Uji dampak perluasan luas bangunan terhadap kenaikan nilai properti serta bandingkan estimasi rumah identik di beberapa kecamatan."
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
            fig_k.update_traces(line=dict(width=3), marker=dict(size=8, color="#4C6B59"))
            fig_k.update_layout(
                height=310,
                margin=dict(l=15, r=15, t=20, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                xaxis_title="Total Luas Bangunan (m2)",
                yaxis_title="Estimasi Nilai (Miliar Rp)",
            )
            st.plotly_chart(fig_k, use_container_width=True)
            st.info(
                f"Ekspansi +{maks_ekspansi} m2 di {kec_sim.title()} (dari {int(lb_base)} m2 ke {int(lb_base + maks_ekspansi)} m2) "
                f"memproyeksikan kenaikan nilai sekitar +Rp {kenaikan_total_jt:,.0f} Juta."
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
                color_discrete_sequence=["#2F4538", "#4C6B59", "#7E9987", "#AFC1B3", "#5A625C"],
            )
            fig_cmp.update_layout(
                height=310,
                margin=dict(l=15, r=25, t=20, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                xaxis_title="Taksiran Harga (Miliar Rp)",
                yaxis_title="",
                legend_title="Wilayah",
            )
            fig_cmp.update_traces(textposition="outside")
            st.plotly_chart(fig_cmp, use_container_width=True)
            st.caption(
                f"Seluruh kecamatan dibandingkan pada profil seragam: LT {int(lt_base)} m2, LB {int(lb_base)} m2, {int(base_p['kamar_tidur'])} KT, {int(lantai_base)} lantai."
            )


# ==============================================================================
# HALAMAN 4 (TERAKHIR): PREDIKSI HARGA RUMAH (SEMUA INPUT LANGSUNG + OPSIONAL KOSONG)
# ==============================================================================
else:
    st.markdown("## Prediksi Harga Wajar Rumah Surabaya")
    st.caption(
        "Seluruh dropdown diurutkan dari dampak kenaikan harga tertinggi ke terendah. Atribut opsional boleh dikosongkan dengan memilih 'Tidak Diketahui (Otomatis Sistem)'."
    )

    col_inp, col_out = st.columns([1.22, 1.0], gap="large")

    with col_inp:
        with st.container(border=True):
            st.markdown("#### Spesifikasi Inti (Wajib Diisi)")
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

            st.markdown("---")
            st.markdown("#### Spesifikasi Pelengkap (Opsional - Bisa Dikosongkan)")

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

            makan_net_col1, makan_net_col2 = st.columns(2)
            makan_list = opsi_dropdown("ruang_makan", ["Ya", "Tidak"])
            makan_pilih = makan_net_col1.selectbox("Ruang Makan", options=makan_list, index=0)

            net_list = opsi_dropdown("terjangkau_internet", ["Ya", "Tidak"])
            net_pilih = makan_net_col2.selectbox("Akses Internet", options=net_list, index=0)

            st.caption(
                "Catatan imputasi otomatis: jika atribut opsional dipilih 'Tidak Diketahui (Otomatis Sistem)', "
                "fitur numerik (daya listrik, jumlah lantai) otomatis diisi dengan nilai median pasar Surabaya, "
                "sedangkan atribut kategori diisi otomatis menggunakan nilai yang paling umum (modus) di pasar."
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
            <div class="valuation-hero">
                <div class="valuation-label">Taksiran Nilai Pasar Wajar - {kec_pilih.title()} ({info_k["wilayah"]})</div>
                <div class="valuation-price">{format_rupiah(pred_rp)}</div>
                <div class="valuation-range">
                    Rentang Kewajaran Pasar (+/-{ev["mape_pct"]:.1f}%): <b>{format_rupiah(bawah_rp)} - {format_rupiah(atas_rp)}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="mini-stat-grid">
                <div class="mini-stat">
                    <div class="mini-stat-lbl">Estimasi Harga / m2</div>
                    <div class="mini-stat-val">Rp {harga_m2_bg/1e6:,.1f} jt</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-lbl">Median {kec_pilih.title()}</div>
                    <div class="mini-stat-val">{format_rupiah(median_kec_rp)}</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-lbl">Selisih vs Median</div>
                    <div class="mini-stat-val">{diff_pct:+.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            bench_df = pd.DataFrame({
                "Kategori": ["Kuartil Bawah (Q1)", "Median Kecamatan", "Kuartil Atas (Q3)", "Taksiran Unit Ini"],
                "Nilai_Miliar": [q1_kec_rp / 1e9, median_kec_rp / 1e9, q3_kec_rp / 1e9, pred_rp / 1e9],
                "Warna": ["#AFC1B3", "#7E9987", "#4C6B59", "#2F4538"],
            })
            fig_b = px.bar(
                bench_df,
                x="Kategori",
                y="Nilai_Miliar",
                color="Kategori",
                color_discrete_map={r["Kategori"]: r["Warna"] for _, r in bench_df.iterrows()},
                text=bench_df["Nilai_Miliar"].map(lambda v: f"Rp {v:,.2f} M"),
            )
            fig_b.update_layout(
                showlegend=False,
                height=265,
                margin=dict(l=15, r=15, t=28, b=10),
                paper_bgcolor="#FAF9F6",
                plot_bgcolor="#FAF9F6",
                yaxis_title="Harga (Miliar Rp)",
                xaxis_title="",
                title=dict(
                    text=f"Posisi Valuasi Terhadap Pasar {kec_pilih.title()} (n={info_k['count']} unit)",
                    font=dict(size=13, color="#2F4538"),
                ),
            )
            fig_b.update_traces(textposition="outside")
            st.plotly_chart(fig_b, use_container_width=True)

            rasio_bt = luas_bangunan / max(1, luas_tanah)
            catatan_pos = (
                "berada pada segmen premium (di atas kuartil atas Q3) di kecamatan ini"
                if pred_rp > q3_kec_rp
                else "berada pada rentang inti (Q1 - Q3) pasar di kecamatan ini"
                if pred_rp >= q1_kec_rp
                else "berada di segmen terjangkau (di bawah kuartil bawah Q1) di kecamatan ini"
            )
            st.markdown(
                f"Dengan rasio kepadatan bangunan **{rasio_bt:.2f}x** ({luas_bangunan} m2 bangunan di atas {luas_tanah} m2 tanah) "
                f"dan taksiran **Rp {harga_m2_bg/1e6:,.1f} jt/m2** (median kecamatan Rp {info_k['median_m2_juta']:,.1f} jt/m2), "
                f"valuasi rumah ini **{catatan_pos}**."
            )
