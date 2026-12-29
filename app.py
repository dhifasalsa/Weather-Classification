import os
import json
import base64
import io
import zipfile
import html
import textwrap
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from PIL import Image, ImageOps
from matplotlib import colormaps


# ============================================================
# 1. KONFIGURASI DASAR
# ============================================================

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
RESULT_DIR = os.path.join(HERE, "results")
ASSET_DIR = os.path.join(HERE, "assets")

FILES = {
    "ResNet50": "resnet50.keras",
    "MobileNetV2": "mobilenetv2.keras",
    "CNN": "cnn.keras"
}

METRICS = pd.DataFrame(
    {
        "Accuracy": [0.9000, 0.8660, 0.7650],
        "F1 macro": [0.9047, 0.8742, 0.7642],
        "Inferensi Colab (ms)": [3.96, 1.55, 0.77]
    },
    index=list(FILES)
)

CLASS_INFO = {
    "dew": ("Dew", "Tetesan air yang terbentuk pada permukaan akibat kondensasi."),
    "fogsmog": ("Fog/Smog", "Kondisi atmosfer berkabut atau tercemar asap."),
    "frost": ("Frost", "Lapisan kristal es yang terbentuk pada permukaan dingin."),
    "glaze": ("Glaze", "Lapisan es halus yang terbentuk dari air yang membeku."),
    "hail": ("Hail", "Presipitasi berupa butiran atau bongkahan es."),
    "lightning": ("Lightning", "Pelepasan listrik di atmosfer yang menghasilkan kilatan cahaya."),
    "rain": ("Rain", "Jatuhnya titik-titik air dari awan ke permukaan bumi."),
    "rainbow": ("Rainbow", "Fenomena optik berupa spektrum warna akibat pembiasan cahaya."),
    "rime": ("Rime", "Endapan kristal es akibat tetesan kabut yang membeku."),
    "sandstorm": ("Sandstorm", "Angin kencang yang membawa pasir dan debu."),
    "snow": ("Snow", "Presipitasi berupa kristal es yang jatuh dari atmosfer.")
}

CLASS_ICONS = {
    "dew": "water_drop", "fogsmog": "foggy", "frost": "ac_unit",
    "glaze": "severe_cold", "hail": "weather_hail", "lightning": "bolt",
    "rain": "rainy", "rainbow": "looks", "rime": "mode_cool",
    "sandstorm": "air", "snow": "weather_snowy"
}

CLASS_COLORS = [
    "#286A9C", "#55A9D8", "#83C5E8", "#F2B84B",
    "#5B8DB8", "#78B7A5", "#E69A75", "#8B9DC3",
    "#A6B8C8", "#D2A65A", "#6F9EAF"
]


# ============================================================
# 2. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Weather Classification",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CSS DESAIN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input {
    font-family: 'Plus Jakarta Sans', Arial, sans-serif !important;
}

.stApp { background: #F8FAFC; color: #263F56; }
[data-testid="stHeader"], [data-testid="stMain"] { background: transparent; }
.block-container { max-width: 1240px; padding: 3.2rem 2.5rem 2rem; }
.lead, .def, .class-item { background: rgba(255,255,255,.62); border-radius: 12px; padding: 14px 18px !important; }
.class-item { margin-bottom: 12px; }
.def { margin-bottom: 12px; }
[data-testid="stHeaderActionElements"] { display: none; }
h1, h2, h3, h4 { color: #163B65 !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: #405970; }
footer { visibility: hidden; }
hr { border-color: #DCE7F0 !important; }

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102E50 0%, #163B65 65%, #24577E 100%);
}
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] * { color: #F5FAFF; }
[data-testid="stSidebar"] div.stButton > button p { color: #F4F9FF !important; font-size: 14px; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .45rem; }

.brand { display: flex; align-items: center; gap: 12px; padding: 0 4px 22px;
    border-bottom: 1px solid rgba(255,255,255,.12); }
.brand-mark { width: 40px; height: 40px; flex: 0 0 40px; border-radius: 12px 12px 12px 3px;
    background: linear-gradient(135deg, #55A9D8, #286A9C); display: flex;
    align-items: center; justify-content: center; font-weight: 800; font-size: 14px; }
.brand-name { font-size: 15px; font-weight: 800; line-height: 1.3; }
.brand-sub { font-size: 11px; color: #AFCDE5 !important; }
.sidebar-label { font-size: 11px; color: #AFCDE5 !important; font-weight: 600; margin: 14px 4px 10px; }

/* ---------- MENU: tab menyambung + keterangan ---------- */
[data-testid="stSidebar"] div.stButton > button {
    width: calc(100% + 1.5rem + 6px); min-height: 64px; padding: 10px 14px; position: relative;
    border: none; border-radius: 16px 0 0 16px; text-align: left;
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] { background: transparent; }
[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] div.stButton > button { justify-content: flex-start !important; padding-left: 12px !important; }
[data-testid="stSidebar"] div.stButton > button p br { display: none; }
[data-testid="stSidebar"] div.stButton > button span:has(> [data-testid="stIconMaterial"]) { width: 38px !important; height: 38px !important; flex: 0 0 38px; margin-right: 6px; }
[data-testid="stSidebar"] div.stButton > button div,
[data-testid="stSidebar"] div.stButton > button > span { justify-content: flex-start !important; }
[data-testid="stSidebar"] div.stButton > button [data-testid="stIconMaterial"] {
    width: 38px; height: 38px; flex: 0 0 38px; border-radius: 11px; font-size: 20px;
    display: flex; align-items: center; justify-content: center;
    background: rgba(255,255,255,.10); margin: 0;
}
[data-testid="stSidebar"] div.stButton > button p { line-height: 1.35; text-align: left; font-size: 11px; color: #AFCDE5 !important; }
[data-testid="stSidebar"] div.stButton > button p strong { display: block; font-size: 14px; color: #F5FAFF !important; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"] { background: #F8FAFC; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"] p { color: #61788D !important; font-weight: 500; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"] p strong { color: #163B65 !important; font-weight: 800; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"] [data-testid="stIconMaterial"] {
    background: #163B65; color: #F2B84B !important; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"]::before,
[data-testid="stSidebar"] div.stButton > button[kind="primary"]::after {
    content: ""; position: absolute; right: 0; width: 16px; height: 16px; pointer-events: none;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"]::before {
    top: -16px; background: radial-gradient(circle at 0 0, transparent 16px, #F8FAFC 16.5px); }
[data-testid="stSidebar"] div.stButton > button[kind="primary"]::after {
    bottom: -16px; background: radial-gradient(circle at 0 100%, transparent 16px, #F8FAFC 16.5px); }

.side-models { margin-top: 26px; padding: 16px 4px 0; border-top: 1px solid rgba(255,255,255,.12); }
.side-row { display: flex; justify-content: space-between; font-size: 12px; padding: 5px 0; }
.side-row span:last-child { color: #C5DDF0 !important; font-variant-numeric: tabular-nums; }
.side-note { font-size: 10px; color: #AFCDE5 !important; margin-top: 8px; }

/* ---------- KEPALA HALAMAN ---------- */
.page-head { border-bottom: 1px solid #DCE7F0; padding-bottom: 22px; margin-bottom: 26px; }
.page-crumb { font-size: 12px; color: #64798D; margin-bottom: 8px; }
.page-crumb b { color: #286A9C; }
.page-head h1 { font-size: 34px; font-weight: 800; letter-spacing: -1px; margin: 0 0 4px; padding: 0; }
.page-head p { font-size: 14px; margin: 0; max-width: 680px; line-height: 1.7; color: #61788D !important; }

.hero { border-radius: 20px 20px 20px 4px; padding: 40px 40px 34px; margin-bottom: 34px;
    background: linear-gradient(115deg, #102F52 0%, #1D5682 55%, #388AB8 100%); }
.hero h1 { color: #FFFFFF !important; font-size: 40px; line-height: 1.15; letter-spacing: -1.4px;
    font-weight: 800; max-width: 620px; margin: 0 0 14px; padding: 0; }
.hero p { color: #E0F0FB !important; font-size: 14px; line-height: 1.8; max-width: 640px; margin: 0; }
.hero-facts { display: flex; flex-wrap: wrap; gap: 44px; margin-top: 30px; padding-top: 22px;
    border-top: 1px solid rgba(255,255,255,.18); }
.hero-facts strong { display: block; color: #FFFFFF; font-size: 24px; font-weight: 800; }
.hero-facts span { color: #D6EDFC; font-size: 12px; }

/* ---------- HEADER OVERVIEW ---------- */
.intro { display: grid; grid-template-columns: 1.15fr 1fr; gap: 40px; align-items: center;
    background: rgba(255,255,255,.72); border: 1px solid #FFFFFF; border-radius: 24px;
    padding: 36px; margin-bottom: 30px; box-shadow: 0 14px 36px rgba(31,69,101,.10); }
.intro-title { color: #163B65; font-size: 48px; line-height: 1.08; letter-spacing: -1.8px; font-weight: 800; }
.intro-title em { font-style: normal; color: #286A9C; box-shadow: inset 0 -12px 0 rgba(242,184,75,.55); }
.intro-text { color: #405970; font-size: 14px; line-height: 1.8; margin: 20px 0 24px; }
.intro-facts { display: flex; flex-wrap: wrap; row-gap: 14px; }
.intro-facts div { padding: 0 20px; border-left: 2px solid #DCE7F0; }
.intro-facts div:first-child { padding-left: 0; border-left: none; }
.intro-facts strong { display: block; color: #163B65; font-size: 23px; font-weight: 800; }
.intro-facts span { color: #5A7187; font-size: 11px; }
.acc-card { background: #163B65; border-radius: 18px; padding: 26px 28px; }
.acc-title { color: #FFFFFF; font-size: 14px; font-weight: 800; margin-bottom: 8px; }
.acc-row { margin-top: 16px; }
.acc-row > div:first-child { display: flex; justify-content: space-between; margin-bottom: 7px; }
.acc-row span { color: #C5DDF0; font-size: 13px; }
.acc-row b { color: #FFFFFF; font-size: 13px; }
.acc-track { height: 6px; border-radius: 6px; background: rgba(255,255,255,.14); overflow: hidden; }
.acc-track i { display: block; height: 100%; background: #55A9D8; }
.acc-title + .acc-row .acc-track i { background: #F2B84B; }

/* ---------- SECTION ---------- */
.section-title { color: #163B65; font-size: 19px; font-weight: 800; letter-spacing: -.3px; margin: 28px 0 4px; }
.section-description { color: #526C83; font-size: 13px; margin-bottom: 14px; }
.small-note { color: #5A7187; font-size: 12px; line-height: 1.7; }

/* ---------- DAFTAR DAN ANGKA ---------- */
.lead { font-size: 16px; line-height: 1.9; color: #263F56; }
.def { border-top: 1px solid #DCE7F0; padding: 14px 0; }
.def h4 { font-size: 13px; font-weight: 800; margin: 0 0 4px; padding: 0; }
.def p { font-size: 13px; line-height: 1.7; margin: 0; color: #536B80 !important; }

.stat-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    background: #FFFFFF; border: 1px solid #DCE7F0; border-radius: 14px; margin: 10px 0 14px; }
.stat { padding: 18px 22px; border-right: 1px solid #E8EFF5; }
.stat:last-child { border-right: none; }
.metric-label { color: #5A7187; font-size: 12px; font-weight: 600; }
.metric-value { color: #163B65; font-size: 28px; font-weight: 800; }

.split-bar { display: flex; height: 10px; border-radius: 10px; overflow: hidden; background: #EAF4FC; }
.split-legend { display: flex; flex-wrap: wrap; gap: 22px; margin-top: 10px; font-size: 12px; color: #40576C; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 7px; }

.class-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); column-gap: 34px; }
.class-item { border-top: 1px solid #DCE7F0; padding: 14px 0; }
.class-item h4 { font-size: 14px; font-weight: 800; margin: 0 0 4px; padding: 0; }
.class-icon { font-family: 'Material Symbols Rounded' !important; font-size: 20px; font-weight: 400; vertical-align: -4px; margin-right: 8px; }
.class-item p { font-size: 12px; line-height: 1.65; margin: 0 0 0 28px; color: #536B80 !important; }

/* ---------- HALAMAN PREDIKSI ---------- */
.st-key-input_panel, .st-key-result_panel {
    background: #FFFFFF; border: 1px solid #DCE7F0 !important; border-radius: 16px;
    padding: 22px; box-shadow: 0 8px 24px rgba(31,69,101,.06);
}
.upload-panel-title { color: #163B65; font-size: 17px; font-weight: 800; }
.upload-panel-caption { color: #61788D; font-size: 12px; line-height: 1.6; margin-bottom: 8px; }
.empty-state { border: 1px dashed #B8CBDC; border-radius: 12px; background: #F7FAFD; padding: 30px 26px; }
.empty-state h4 { font-size: 15px; margin: 0 0 12px; padding: 0; color: #286A9C; }
.empty-step { display: flex; gap: 12px; font-size: 13px; color: #40576C; padding: 9px 0; border-top: 1px solid #E2ECF4; }
.empty-step b { color: #286A9C; }

.result-card { background: linear-gradient(115deg, #102F52, #1D5682 60%, #388AB8);
    border-radius: 14px; padding: 22px 24px; }
.result-model { color: #D6EDFC; font-size: 12px; }
.result-class { color: #FFFFFF; font-size: 34px; font-weight: 800; line-height: 1.25; overflow-wrap: anywhere; }
.result-row { display: flex; justify-content: space-between; color: #E0F0FB; font-size: 12px; margin: 16px 0 7px; }
.result-row b { color: #FFFFFF; font-size: 16px; }
.result-track { height: 7px; border-radius: 7px; background: rgba(255,255,255,.2); overflow: hidden; }
.result-fill { height: 100%; background: #F2B84B; }
.image-label { font-weight: 700; color: #163B65; font-size: 13px; margin-bottom: 8px; }
[data-testid="stImage"] img { border-radius: 10px; }

/* ---------- UPLOADER DAN KAMERA ---------- */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: #F5FAFE !important; border: 1px dashed #A9C5DA !important; border-radius: 10px !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] label { color: #405B72 !important; }
[data-testid="stFileUploader"] button {
    background: #EAF4FC !important; border: 1px solid #B8D1E4 !important; border-radius: 8px !important;
}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {
    color: #163B65 !important; -webkit-text-fill-color: #163B65 !important;
}
[data-testid="stCameraInput"] img, [data-testid="stCameraInput"] video {
    width: 100% !important; height: auto !important; object-fit: contain !important; border-radius: 8px !important;
}
[data-testid="stCameraInput"] button {
    background: linear-gradient(110deg, #286A9C, #55A9D8) !important; border: none !important; font-weight: 700 !important;
}
[data-testid="stCameraInput"] button, [data-testid="stCameraInput"] button * {
    color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
}

/* ---------- TOMBOL ---------- */
[data-testid="stMain"] div.stButton > button,
div.stDownloadButton > button { border-radius: 9px; min-height: 42px; font-weight: 700; }
[data-testid="stMain"] div.stButton > button {
    background: linear-gradient(110deg, #286A9C, #55A9D8); border: 1px solid #286A9C;
}
[data-testid="stMain"] div.stButton > button * { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; }
[data-testid="stMain"] div.stButton > button:hover { background: linear-gradient(110deg, #163B65, #286A9C); }
[data-testid="stMain"] div.stButton > button:disabled { opacity: .5; }

/* tombol pemilih sumber gambar (gaya segmented) */
.st-key-source_switch { background: #EAF4FC; border-radius: 11px; padding: 5px; }
[data-testid="stMain"] .st-key-source_switch div.stButton > button { background: transparent; border: none; min-height: 36px; }
[data-testid="stMain"] .st-key-source_switch div.stButton > button * {
    color: #163B65 !important; -webkit-text-fill-color: #163B65 !important; }
[data-testid="stMain"] .st-key-source_switch div.stButton > button[kind="primary"] {
    background: #FFFFFF; box-shadow: 0 2px 8px rgba(22,59,101,.12); }

[data-testid="stMain"] .st-key-delete_image div.stButton > button { background: #FFFFFF; border: 1px solid #B8CBDC; }
[data-testid="stMain"] .st-key-delete_image div.stButton > button * {
    color: #163B65 !important; -webkit-text-fill-color: #163B65 !important; }

div.stDownloadButton > button { background: #FFFFFF; border: 1px solid #B8CBDC; }
div.stDownloadButton > button * { color: #163B65 !important; -webkit-text-fill-color: #163B65 !important; }
div.stDownloadButton > button:hover { background: #DCEFFC; border-color: #286A9C; }

/* ---------- SELECTBOX ---------- */
[data-testid="stSelectbox"] label { color: #314A60 !important; font-weight: 700 !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #FFFFFF !important; border-color: #C9DCEB !important; border-radius: 9px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] * {
    color: #163B65 !important; -webkit-text-fill-color: #163B65 !important; fill: #163B65;
}
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"],
[role="listbox"], [role="option"] { background-color: #FFFFFF !important; }
[role="listbox"] *, [role="option"] * { color: #163B65 !important; -webkit-text-fill-color: #163B65 !important; }
[role="option"]:hover { background-color: #EAF4FC !important; }

/* ---------- MODELS DETAIL ---------- */
.model-row { display: grid; grid-template-columns: 210px 1fr 1.25fr; gap: 30px; background: #FFFFFF;
    border: 1px solid #DCE7F0; border-left: 5px solid #286A9C; border-radius: 4px 16px 16px 4px;
    padding: 24px 26px; margin-bottom: 14px; }
.model-name { color: #163B65; font-size: 22px; font-weight: 800; }
.model-detail-tag { display: inline-block; margin-top: 10px; padding: 5px 10px; border-radius: 20px;
    background: #EAF4FC; color: #286A9C; font-size: 10px; font-weight: 800; }
.model-detail-section { color: #286A9C; font-size: 12px; font-weight: 800; margin-bottom: 5px; }
.model-detail-text { color: #4B6378; font-size: 13px; line-height: 1.75; margin-bottom: 14px; }

/* ---------- TABEL ---------- */
.table-wrapper, .classification-table-wrap { width: 100%; overflow-x: auto; background: #FFFFFF;
    border: 1px solid #DCE7F0; border-radius: 12px; margin: 8px 0 18px; }
.styled-table, .classification-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.styled-table th, .styled-table td, .classification-table th, .classification-table td {
    padding: 12px 16px; border: none !important; border-bottom: 1px solid #E8EFF5 !important;
    text-align: left; color: #40576C; }
.styled-table th { background: #EAF4FC; color: #163B65; font-weight: 800; }
.classification-table th { background: linear-gradient(110deg, #163B65, #286A9C); color: #FFFFFF; font-weight: 800; }
.classification-table th:not(:first-child), .classification-table td:not(:first-child) {
    text-align: right; font-variant-numeric: tabular-nums; }
.classification-table td:first-child, .styled-table td:first-child { color: #163B65; font-weight: 700; }
.classification-table tr.report-summary td { background: #EAF4FC; color: #163B65; font-weight: 800; }
.classification-report-heading { color: #163B65; font-size: 15px; font-weight: 800; margin: 18px 0 6px; }

.best-model { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 20px;
    border-radius: 16px; padding: 24px 28px; margin-bottom: 18px;
    background: linear-gradient(115deg, #102F52, #1D5682 60%, #388AB8); }
.best-model span { color: #D6EDFC; font-size: 12px; display: block; }
.best-model strong { color: #FFFFFF; font-size: 28px; font-weight: 800; }

/* ---------- TAB ---------- */
[data-baseweb="tab-list"] { gap: 26px; }
[data-baseweb="tab"] p, [data-testid="stTab"] p { font-weight: 700; color: #64798D !important; }
[aria-selected="true"] p { color: #163B65 !important; }
[data-baseweb="tab-highlight"], .react-aria-SelectionIndicator { background-color: #286A9C !important; }

/* ---------- RESPONSIVE ---------- */
@media (max-width: 800px) {
    .block-container { padding: 3rem 1rem 1.5rem; }
    .hero { padding: 28px 22px; }
    .hero h1 { font-size: 28px; }
    .intro { grid-template-columns: 1fr; padding: 24px; }
    .intro-title { font-size: 34px; }
    .hero-facts { gap: 22px; }
    .model-row { grid-template-columns: 1fr; gap: 14px; }
    .stat { border-right: none; border-bottom: 1px solid #E8EFF5; }
}
</style>
""", unsafe_allow_html=True)


# BACKGROUND: aktif jika file assets/background.jpg tersedia
bg_path = os.path.join(ASSET_DIR, "background.jpg")

if os.path.exists(bg_path):
    with open(bg_path, "rb") as f:
        bg = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background:
            linear-gradient(rgba(248,250,252,.38), rgba(234,244,252,.48)),
            url("data:image/jpeg;base64,{bg}") center / cover fixed;
    }}
    </style>
    """, unsafe_allow_html=True)


# ============================================================
# 4. PERAPIAN HTML MULTILINE
# ============================================================

# st.markdown asli disimpan di session agar tidak dibungkus berulang saat rerun
_original_markdown = getattr(st.markdown, "_original", st.markdown)

def markdown_safe(body, *args, **kwargs):
    if isinstance(body, str):
        body = textwrap.dedent(body).strip()
    return _original_markdown(body, *args, **kwargs)

markdown_safe._original = _original_markdown
st.markdown = markdown_safe


# ============================================================
# 5. FUNGSI INTI MODEL
# ============================================================

@st.cache_resource(show_spinner="Memuat model...")
def load_model(name):
    return keras.models.load_model(
        os.path.join(MODEL_DIR, FILES[name]),
        compile=False
    )


@st.cache_data
def load_classes():
    with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
        return json.load(f)


def cam_layer(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model) and not isinstance(layer, keras.Sequential):
            return layer

    return [
        l for l in model.layers
        if isinstance(l, keras.layers.ReLU)
    ][-1]


def predict_with_gradcam(model, batch):
    target = cam_layer(model)
    x = tf.convert_to_tensor(batch)

    with tf.GradientTape() as tape:
        for layer in model.layers[1:]:
            x = layer(x, training=False)

            if layer is target:
                feature = x
                tape.watch(feature)

        idx = int(tf.argmax(x[0]))
        score = x[:, idx]

    grads = tape.gradient(score, feature)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)

    cam = tf.nn.relu(
        tf.reduce_sum(weights * feature, axis=-1)
    )[0]

    cam = cam / (tf.reduce_max(cam) + 1e-8)

    return x[0].numpy(), cam.numpy()


def overlay(image, cam):
    heat = Image.fromarray(
        np.uint8(cam * 255)
    ).resize(image.size, Image.BILINEAR)

    color = colormaps["jet"](
        np.array(heat) / 255.0
    )[..., :3] * 255

    return Image.blend(
        image,
        Image.fromarray(color.astype(np.uint8)),
        0.4
    )


# ============================================================
# 5B. PEMERIKSA FOTO KAMERA (CLIP)
# ============================================================

# Deskripsi foto yang boleh dianalisis
TEKS_CUACA = [
    "a photo of an outdoor landscape or the sky",
    "a photo of dew drops on leaves or grass",
    "a photo of fog or smog",
    "a photo of frost, ice or rime on a surface or branches",
    "a photo of hailstones",
    "a photo of lightning in the sky",
    "a photo of rain or raindrops",
    "a photo of a rainbow",
    "a photo of a sandstorm",
    "a photo of snow"
]

# Deskripsi foto yang ditolak
TEKS_BUKAN_CUACA = [
    "a selfie or a photo of a person's face",
    "a photo of people indoors",
    "a photo of a hand",
    "a photo of an indoor room, wall or ceiling",
    "a photo of an object on a table",
    "a photo of a laptop, phone or electronic device",
    "a photo of food or drink",
    "a photo of an animal or pet",
    "a photo of a document or text",
    "a dark or blank photo"
]

# Makin besar angkanya, makin longgar (foto lebih mudah lolos)
BATAS_TOLAK = 0.5


@st.cache_resource(show_spinner="Memuat pemeriksa foto...")
def load_pemeriksa():
    from fastembed import ImageEmbedding, TextEmbedding

    vision = ImageEmbedding("Qdrant/clip-ViT-B-32-vision")
    text = TextEmbedding("Qdrant/clip-ViT-B-32-text")
    vectors = np.array(list(text.embed(TEKS_CUACA + TEKS_BUKAN_CUACA)))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    return vision, vectors


@st.cache_data(show_spinner="Memeriksa foto...")
def skor_bukan_cuaca(image_bytes):
    vision, text_vectors = load_pemeriksa()
    image = ImageOps.exif_transpose(
        Image.open(io.BytesIO(image_bytes))
    ).convert("RGB")

    vector = next(iter(vision.embed([image])))
    vector = vector / np.linalg.norm(vector)

    logits = 100 * text_vectors @ vector
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    return float(probs[len(TEKS_CUACA):].sum())


# ============================================================
# 6. FUNGSI PENDUKUNG
# ============================================================

def section_header(title, description=None):
    st.markdown(
        f'<div class="section-title">{html.escape(str(title))}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.markdown(
            f'<div class="section-description">{html.escape(str(description))}</div>',
            unsafe_allow_html=True
        )


def stat_strip(items):
    cells = "".join(
        f'<div class="stat"><div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="stat-strip">{cells}</div>', unsafe_allow_html=True)


def show_header(title, subtitle):
    st.markdown(
        f'<div class="page-head"><div class="page-crumb">Weather Classification / '
        f'<b>{html.escape(str(title))}</b></div>'
        f'<h1>{html.escape(str(title))}</h1>'
        f'<p>{html.escape(str(subtitle))}</p></div>',
        unsafe_allow_html=True
    )


def clear_prediction_state():
    st.session_state.input_image_bytes = None
    st.session_state.prediction_results = None
    st.session_state.prediction_gradcams = None
    st.session_state.prediction_classes = None
    st.session_state.prediction_image_bytes = None


def find_result_file(filename):
    if not os.path.isdir(RESULT_DIR):
        return None

    for root, dirs, files in os.walk(RESULT_DIR):
        if filename in files:
            return os.path.join(root, filename)

    return None


def get_split_data():
    path = find_result_file("split.csv")

    if path is None:
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def identify_column(df, candidates):
    normalized_candidates = set(candidates)

    for col in df.columns:
        normalized = str(col).lower().replace(" ", "").replace("_", "")

        if normalized in normalized_candidates:
            return col

    return None


def get_dataset_information():
    df = get_split_data()

    if df is None or df.empty:
        return None

    class_col = identify_column(
        df, ["class", "label", "classname", "weather", "category"]
    )

    split_col = identify_column(
        df, ["split", "subset", "set", "partition", "datatype"]
    )

    if class_col is None:
        return None

    counts = df[class_col].astype(str).value_counts()
    split_counts = {}

    if split_col:
        split_values = df[split_col].astype(str).str.lower().str.strip()

        split_counts["train"] = int(
            split_values.isin(["train", "training"]).sum()
        )

        split_counts["val"] = int(
            split_values.isin(["val", "valid", "validation"]).sum()
        )

        split_counts["test"] = int(
            split_values.isin(["test", "testing"]).sum()
        )

    return {
        "total": len(df),
        "classes": counts,
        "split_counts": split_counts
    }


def make_prediction_csv(results, classes):
    rows = []

    for model_name, result in results.items():
        row = {
            "Model": model_name,
            "Predicted Class": result["class"],
            "Confidence": result["confidence"]
        }

        for class_name, probability in zip(
            classes,
            result["probabilities"]
        ):
            row[f"Probability_{class_name}"] = float(probability)

        rows.append(row)

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def make_gradcam_zip(original, gradcams):
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        original_buffer = io.BytesIO()
        original.save(original_buffer, format="PNG")

        archive.writestr(
            "gambar_asli.png",
            original_buffer.getvalue()
        )

        for name, image in gradcams.items():
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")

            archive.writestr(
                f"gradcam_{name.lower()}.png",
                image_buffer.getvalue()
            )

    buffer.seek(0)
    return buffer


def render_html_table(df):
    table_html = df.to_html(
        index=False,
        escape=True,
        border=0,
        classes="styled-table"
    )

    st.markdown(
        f'<div class="table-wrapper">{table_html}</div>',
        unsafe_allow_html=True
    )


def render_report(report_text, model_name):
    """Mengubah classification report sklearn menjadi tabel HTML yang rapi."""
    rows = []

    for raw_line in str(report_text).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()

        # Baris accuracy pada sklearn hanya memiliki accuracy dan support.
        if len(parts) == 3 and parts[0] == "accuracy":
            try:
                accuracy = float(parts[-2])
                support = float(parts[-1])
            except ValueError:
                continue
            rows.append({
                "Kelas": "Accuracy",
                "Precision": None,
                "Recall": None,
                "F1-score": accuracy,
                "Support": int(support) if support.is_integer() else support,
                "summary": True
            })
            continue

        if len(parts) < 5:
            continue

        # Baris metrik standar: label + precision + recall + f1 + support.
        try:
            precision = float(parts[-4])
            recall = float(parts[-3])
            f1_score = float(parts[-2])
            support = float(parts[-1])
        except ValueError:
            continue

        label = " ".join(parts[:-4])
        rows.append({
            "Kelas": label,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1_score,
            "Support": int(support) if support.is_integer() else support,
            "summary": label in {"macro avg", "weighted avg", "micro avg"}
        })

    st.markdown(
        f'<div class="classification-report-heading">'
        f'Classification Report — {html.escape(str(model_name))}</div>',
        unsafe_allow_html=True
    )

    if not rows:
        st.warning(
            f"Format report {model_name} belum dapat dibaca. "
            "Pastikan file berisi classification report dari scikit-learn."
        )
        return

    headers = ["Kelas", "Precision", "Recall", "F1-score", "Support"]
    table_parts = [
        '<table class="classification-table"><thead><tr>',
        ''.join(f'<th>{header}</th>' for header in headers),
        '</tr></thead><tbody>'
    ]

    for row in rows:
        row_class = ' class="report-summary"' if row["summary"] else ""
        precision = "-" if row["Precision"] is None else f'{row["Precision"]:.4f}'
        recall = "-" if row["Recall"] is None else f'{row["Recall"]:.4f}'
        values = [
            html.escape(str(row["Kelas"])),
            precision,
            recall,
            f'{row["F1-score"]:.4f}',
            f'{row["Support"]:,}'
        ]
        table_parts.append(
            f'<tr{row_class}>' +
            ''.join(f'<td>{value}</td>' for value in values) +
            '</tr>'
        )

    table_parts.append('</tbody></table>')

    st.markdown(
        f'<div class="classification-table-wrap">{"".join(table_parts)}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 7. FUNGSI GRAFIK
# ============================================================

def style_axes(fig, ax, title, grid_axis):
    ax.set_title(title, loc="left", color="#163B65",
                 fontsize=13, fontweight="bold", pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DCE7F0")
    ax.tick_params(axis="both", colors="#52677C", labelsize=9, length=0)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_class_distribution(series):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    values = series.sort_values(ascending=True)
    colors = [CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(len(values))]

    bars = ax.barh(values.index.astype(str), values.values, color=colors, height=0.68)
    ax.set_xlabel("Jumlah gambar", color="#52677C", fontsize=10)

    for bar, value in zip(bars, values.values):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f" {int(value):,}",
                va="center", color="#314A60", fontsize=9)

    style_axes(fig, ax, "Distribusi Gambar per Kelas", "x")


def plot_metric_comparison():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(METRICS.index))
    width = 0.34

    bars1 = ax.bar(x - width / 2, METRICS["Accuracy"].values * 100, width,
                   label="Accuracy", color="#286A9C")
    bars2 = ax.bar(x + width / 2, METRICS["F1 macro"].values * 100, width,
                   label="F1 Macro", color="#F2B84B")

    ax.set_xticks(x)
    ax.set_xticklabels(METRICS.index)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Skor (%)", color="#52677C")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom",
                    fontsize=8, color="#314A60")

    style_axes(fig, ax, "Perbandingan Performa Model", "y")


def plot_probabilities(probability_data):
    values = (
        probability_data.iloc[:, 0]
        .astype(float)
        .sort_values(ascending=True) * 100
    )

    fig, ax = plt.subplots(figsize=(8, max(4.5, len(values) * 0.43)))
    colors = ["#286A9C" if v == values.max() else "#83C5E8" for v in values.values]

    bars = ax.barh(values.index.astype(str), values.values, color=colors, height=0.65)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilitas (%)", color="#52677C", fontsize=10)

    for bar, value in zip(bars, values.values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%",
                va="center", color="#314A60", fontsize=8, fontweight="bold")

    style_axes(fig, ax, "Probabilitas Prediksi Setiap Kelas", "x")


# ============================================================
# 8. SIDEBAR NAVIGASI
# ============================================================

if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

with st.sidebar:

    logo_path = os.path.join(ASSET_DIR, "logo.png")

    if os.path.exists(logo_path):
        st.image(logo_path, width=90)

    st.markdown(
        '<div class="brand"><div class="brand-mark">WC</div><div>'
        '<div class="brand-name">Weather Classification</div>'
        '<div class="brand-sub">Deep Learning Dashboard</div></div></div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-label">Menu</div>', unsafe_allow_html=True)

    page_menu = {
        "Overview": ("dashboard", "Tentang proyek"),
        "Prediksi": ("image_search", "Uji gambar cuaca"),
        "Models Detail": ("hub", "Arsitektur model"),
        "Ringkasan": ("bar_chart", "Hasil evaluasi")
    }

    for page_name, (icon_name, description) in page_menu.items():

        if st.button(
            f"**{page_name}**  \n{description}",
            key=f"nav_{page_name}",
            icon=f":material/{icon_name}:",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.active_page == page_name
                else "secondary"
            )
        ):
            st.session_state.active_page = page_name
            st.rerun()

    st.markdown(
        '<div class="side-models"><div class="side-note">Deep Learning Project<br>CNN · ResNet50 · MobileNetV2</div></div>',
        unsafe_allow_html=True
    )

page = st.session_state.active_page


# ============================================================
# 9. HALAMAN OVERVIEW
# ============================================================

if page == "Overview":

    info = get_dataset_information()

    facts = [("11", "kelas cuaca"), (len(FILES), "arsitektur model")]
    if info:
        facts.insert(0, (f"{info['total']:,}", "total gambar"))

    facts_html = "".join(
        f"<div><strong>{value}</strong><span>{label}</span></div>"
        for value, label in facts
    )

    bars = "".join(
        f'<div class="acc-row"><div><span>{name}</span><b>{acc:.1%}</b></div>'
        f'<div class="acc-track"><i style="width:{acc:.1%}"></i></div></div>'
        for name, acc in METRICS["Accuracy"].sort_values(ascending=False).items()
    )

    st.markdown(
        '<div class="intro"><div>'
        '<div class="intro-title">Weather Image<br><em>Classification</em></div>'
        '<div class="intro-text">Klasifikasi citra cuaca menggunakan CNN, ResNet50, dan MobileNetV2.</div>'
        f'<div class="intro-facts">{facts_html}</div></div>'
        f'<div class="acc-card"><div class="acc-title">Akurasi pengujian</div>{bars}</div></div>',
        unsafe_allow_html=True
    )

    about_col, detail_col = st.columns([1.15, 1], gap="large")

    with about_col:
        section_header("Tentang Proyek")
        st.markdown(
            '<div class="lead">Proyek ini mengembangkan sistem klasifikasi gambar cuaca menggunakan '
            'tiga arsitektur Deep Learning, yaitu CNN, ResNet50, dan MobileNetV2. Sistem mengenali '
            'karakteristik visual pada gambar dan membandingkan kemampuan masing-masing model '
            'berdasarkan hasil pengujian.</div>',
            unsafe_allow_html=True
        )

    with detail_col:
        st.markdown("""
        <div class="def">
            <h4>Tujuan Penelitian</h4>
            <p>Mengembangkan sistem klasifikasi citra cuaca dan membandingkan performa tiga arsitektur model berdasarkan hasil pengujian.</p>
        </div>
        <div class="def">
            <h4>Metode</h4>
            <p>Menggunakan pendekatan Deep Learning dengan CNN, ResNet50, dan MobileNetV2 untuk mengenali pola visual pada citra cuaca.</p>
        </div>
        """, unsafe_allow_html=True)

    section_header("Informasi Dataset")

    if info:

        stat_strip([
            ("Total Gambar", f"{info['total']:,}"),
            ("Jumlah Kelas", len(info["classes"])),
            ("Jumlah Model", len(FILES))
        ])

        if info["split_counts"]:

            parts = [
                ("Data Training", info["split_counts"]["train"], "#286A9C"),
                ("Data Validation", info["split_counts"]["val"], "#F2B84B"),
                ("Data Testing", info["split_counts"]["test"], "#83C5E8")
            ]
            total = sum(n for _, n, _ in parts) or 1
            bar = "".join(
                f'<div style="width:{n / total:.2%};background:{c}"></div>'
                for _, n, c in parts
            )
            legend = "".join(
                f'<div><span class="dot" style="background:{c}"></span>{label}: <b>{n:,}</b></div>'
                for label, n, c in parts
            )
            st.markdown(
                f'<div class="split-bar">{bar}</div><div class="split-legend">{legend}</div>',
                unsafe_allow_html=True
            )

        section_header("Distribusi Kelas")
        plot_class_distribution(info["classes"])

    else:

        st.info(
            "Statistik dataset belum dapat dibaca. Pastikan results/split.csv "
            "tersedia dan memiliki kolom kelas serta split."
        )

    section_header("11 Kelas Cuaca")

    try:

        items = []

        for i, class_name in enumerate(load_classes()):

            display_name, description = CLASS_INFO.get(
                str(class_name).lower(),
                (str(class_name), "Kelas cuaca dalam dataset.")
            )

            items.append(
                f'<div class="class-item"><h4><span class="class-icon" style="color:{CLASS_COLORS[i % len(CLASS_COLORS)]}">{CLASS_ICONS.get(str(class_name).lower(), "cloud")}</span>'
                f'{html.escape(display_name)}</h4><p>{html.escape(description)}</p></div>'
            )

        st.markdown(
            f'<div class="class-grid">{"".join(items)}</div>',
            unsafe_allow_html=True
        )

    except Exception as e:
        st.warning(f"Daftar kelas belum dapat dimuat: {e}")

    section_header("Mengapa Menggunakan Tiga Model?")

    st.markdown(
        '<div class="lead">CNN digunakan sebagai model dasar untuk mempelajari pola citra. ResNet50 '
        'memanfaatkan residual learning untuk membantu pembelajaran jaringan yang lebih dalam. '
        'MobileNetV2 dirancang dengan arsitektur yang efisien sehingga dapat dibandingkan dari sisi '
        'performa dan kebutuhan komputasi.</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 10. HALAMAN PREDIKSI
# ============================================================

elif page == "Prediksi":

    show_header(
        "Prediksi Cuaca",
        "Unggah gambar atau gunakan kamera untuk mengenali kondisi cuaca melalui model Deep Learning."
    )

    # SESSION STATE

    defaults = {
        "image_source": "Upload Gambar",
        "input_image_bytes": None,
        "prediction_results": None,
        "prediction_gradcams": None,
        "prediction_classes": None,
        "prediction_image_bytes": None,
        "selected_model": "ResNet50",
        "upload_widget_version": 0,
        "camera_widget_version": 0
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    input_column, result_column = st.columns([1, 1.25], gap="large")

    with input_column, st.container(key="input_panel"):

        st.markdown('<div class="upload-panel-title">Input Gambar</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="upload-panel-caption">Pilih model, kemudian unggah gambar atau ambil foto menggunakan kamera.</div>',
            unsafe_allow_html=True
        )

        # PILIH MODEL

        selected_model = st.selectbox(
            "Pilih Model",
            options=list(FILES.keys()),
            index=list(FILES.keys()).index(st.session_state.selected_model),
            key="model_selector"
        )

        if selected_model != st.session_state.selected_model:

            st.session_state.selected_model = selected_model
            st.session_state.prediction_results = None
            st.session_state.prediction_gradcams = None
            st.session_state.prediction_classes = None
            st.session_state.prediction_image_bytes = None

        st.markdown(
            '<div class="small-note">Hanya model yang dipilih yang akan digunakan untuk melakukan prediksi.</div>',
            unsafe_allow_html=True
        )

        # PILIH SUMBER GAMBAR

        with st.container(key="source_switch"):

            source_columns = st.columns(2, gap="small")

            for col, source, key in zip(
                source_columns,
                ["Upload Gambar", "Kamera"],
                ["source_upload", "source_camera"]
            ):
                with col:
                    if st.button(
                        source,
                        key=key,
                        icon=":material/upload:" if source == "Upload Gambar" else ":material/photo_camera:",
                        use_container_width=True,
                        type=(
                            "primary"
                            if st.session_state.image_source == source
                            else "secondary"
                        )
                    ):
                        if st.session_state.image_source != source:

                            st.session_state.image_source = source
                            clear_prediction_state()

                            st.session_state.upload_widget_version += 1
                            st.session_state.camera_widget_version += 1

                            st.rerun()

        if st.session_state.image_source == "Upload Gambar":

            uploaded_file = st.file_uploader(
                "Upload Gambar",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key=f"weather_uploader_{st.session_state.upload_widget_version}"
            )

        else:

            uploaded_file = st.camera_input(
                "Ambil foto",
                key=f"weather_camera_{st.session_state.camera_widget_version}"
            )

        # AMBIL BYTE GAMBAR

        if uploaded_file is not None:

            new_image_bytes = uploaded_file.getvalue()

            if new_image_bytes != st.session_state.input_image_bytes:

                st.session_state.input_image_bytes = new_image_bytes
                st.session_state.prediction_results = None
                st.session_state.prediction_gradcams = None
                st.session_state.prediction_classes = None
                st.session_state.prediction_image_bytes = None

        # BACA GAMBAR

        image = None
        image_bytes = st.session_state.input_image_bytes

        if image_bytes:

            try:
                image = ImageOps.exif_transpose(
                    Image.open(io.BytesIO(image_bytes))
                ).convert("RGB")

            except Exception as e:
                st.error(f"Gambar tidak dapat dibaca: {e}")

        if image is not None:

            if st.session_state.image_source == "Upload Gambar":
                st.image(image, caption="Gambar yang akan dianalisis", use_container_width=True)

            st.markdown(
                f'<div class="small-note">Resolusi gambar: {image.width} × {image.height} px</div>',
                unsafe_allow_html=True
            )

        # PERIKSA FOTO KAMERA SEBELUM BOLEH DIANALISIS

        foto_ditolak = False

        if image is not None and st.session_state.image_source == "Kamera":

            try:
                foto_ditolak = skor_bukan_cuaca(image_bytes) > BATAS_TOLAK
            except Exception as e:
                st.info(f"Pemeriksa foto tidak bisa dijalankan: {e}")

            if foto_ditolak:
                st.warning(
                    "Ini bukan objek cuaca. Arahkan kamera ke pemandangan "
                    "atau kondisi cuaca, lalu ambil foto ulang."
                )

        # TOMBOL ANALISIS DAN HAPUS

        analyze_col, delete_col = st.columns([1.15, 1])

        with analyze_col:

            analyze_clicked = st.button(
                "Analisis Gambar",
                key="analyze_image",
                icon=":material/search:",
                use_container_width=True,
                disabled=(image is None or foto_ditolak)
            )

        with delete_col:

            delete_clicked = st.button(
                "Hapus Gambar",
                key="delete_image",
                icon=":material/delete:",
                use_container_width=True,
                disabled=(image is None)
            )

        if delete_clicked:

            clear_prediction_state()

            if st.session_state.image_source == "Upload Gambar":
                st.session_state.upload_widget_version += 1
            else:
                st.session_state.camera_widget_version += 1

            st.rerun()

        # PROSES PREDIKSI

        if analyze_clicked and image is not None:

            try:

                # PREPROCESSING ASLI DIPERTAHANKAN

                batch = tf.cast(
                    tf.image.resize(np.array(image), (224, 224)),
                    tf.uint8
                )

                batch = tf.cast(batch, tf.float32)[None]

                classes = load_classes()
                name = st.session_state.selected_model

                with st.spinner(f"Menganalisis gambar menggunakan {name}..."):

                    model = load_model(name)
                    p, cam = predict_with_gradcam(model, batch)

                    predicted_index = int(p.argmax())

                    results = {
                        name: {
                            "class": classes[predicted_index],
                            "confidence": float(p.max()),
                            "probabilities": p
                        }
                    }

                    gradcams = {name: overlay(image, cam)}

                st.session_state.prediction_results = results
                st.session_state.prediction_gradcams = gradcams
                st.session_state.prediction_classes = classes
                st.session_state.prediction_image_bytes = image_bytes

                st.rerun()

            except Exception as e:
                st.error(f"Analisis gagal dijalankan: {e}")

    # PANEL KANAN: HASIL PREDIKSI

    with result_column, st.container(key="result_panel"):

        st.markdown('<div class="upload-panel-title">Hasil Prediksi</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="upload-panel-caption">Hasil klasifikasi dari model yang dipilih.</div>',
            unsafe_allow_html=True
        )

        if st.session_state.prediction_results:

            results = st.session_state.prediction_results
            classes = st.session_state.prediction_classes

            name = st.session_state.selected_model
            result = results[name]

            st.markdown(
                f'<div class="result-card"><div class="result-model">Model: {html.escape(name)}</div>'
                f'<div class="result-class">{html.escape(str(result["class"]))}</div>'
                f'<div class="result-row"><span>Confidence</span><b>{result["confidence"]:.2%}</b></div>'
                f'<div class="result-track"><div class="result-fill" style="width:{result["confidence"]:.2%}"></div></div></div>',
                unsafe_allow_html=True
            )

            if result["confidence"] < 0.40:

                st.warning(
                    "Prediksi model memiliki tingkat keyakinan rendah. "
                    "Periksa kembali gambar dan gunakan citra cuaca yang lebih jelas. "
                    "Peringatan ini tidak memastikan bahwa gambar bukan gambar cuaca."
                )

            section_header("Probabilitas Setiap Kelas")
            plot_probabilities(pd.DataFrame({name: result["probabilities"]}, index=classes))

        else:

            st.markdown("""
            <div class="empty-state">
                <h4>Belum Ada Hasil Prediksi</h4>
                <div class="empty-step"><b>1</b>Pilih model yang ingin digunakan</div>
                <div class="empty-step"><b>2</b>Unggah gambar atau ambil foto</div>
                <div class="empty-step"><b>3</b>Tekan tombol Analisis Gambar</div>
            </div>
            """, unsafe_allow_html=True)

    # VISUALISASI GRAD-CAM

    if st.session_state.prediction_results:

        results = st.session_state.prediction_results
        gradcams = st.session_state.prediction_gradcams
        classes = st.session_state.prediction_classes
        name = st.session_state.selected_model

        section_header(
            "Visualisasi Grad-CAM",
            "Area berwarna menunjukkan bagian gambar yang berkontribusi terhadap keputusan model."
        )

        original = Image.open(io.BytesIO(st.session_state.prediction_image_bytes))
        original = ImageOps.exif_transpose(original).convert("RGB")

        original_col, gradcam_col = st.columns(2, gap="large")

        with original_col:
            st.markdown('<div class="image-label">Gambar Asli</div>', unsafe_allow_html=True)
            st.image(original, use_container_width=True)

        with gradcam_col:
            st.markdown(f'<div class="image-label">Grad-CAM {html.escape(name)}</div>', unsafe_allow_html=True)
            st.image(gradcams[name], use_container_width=True)

        st.markdown(
            '<div class="small-note">Grad-CAM membantu memperlihatkan area citra yang berpengaruh '
            'terhadap prediksi model. Visualisasi ini bukan bukti bahwa area tersebut merupakan '
            'satu-satunya penyebab keputusan.</div>',
            unsafe_allow_html=True
        )

        section_header("Download Hasil Analisis")

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                "Download Hasil Prediksi (CSV)",
                data=make_prediction_csv(results, classes),
                file_name="hasil_prediksi_cuaca.csv",
                mime="text/csv",
                icon=":material/download:",
                use_container_width=True
            )

        with download_col2:
            st.download_button(
                "Download Gambar dan Grad-CAM (ZIP)",
                data=make_gradcam_zip(original, gradcams),
                file_name="hasil_gradcam.zip",
                mime="application/zip",
                icon=":material/folder_zip:",
                use_container_width=True
            )


# ============================================================
# 11. HALAMAN MODELS DETAIL
# ============================================================

elif page == "Models Detail":

    show_header(
        "Models Detail",
        "Mengenal arsitektur, karakteristik, dan proses pelatihan model yang digunakan dalam klasifikasi citra cuaca."
    )

    model_details = [
        {
            "name": "CNN",
            "intro": (
                "Custom Convolutional Neural Network yang mempelajari "
                "fitur visual langsung dari data gambar."
            ),
            "architecture": (
                "Empat blok konvolusi dengan filter 32, 64, 128, dan 256. "
                "Setiap blok menggunakan Batch Normalization, ReLU, dan "
                "Max Pooling. Bagian akhir menggunakan Global Average "
                "Pooling, Dense 256, Dropout 0.4, dan Softmax 11 kelas."
            ),
            "training": "Dilatih dari awal sebagai model dasar pembanding.",
            "tag": "BASELINE MODEL"
        },
        {
            "name": "ResNet50",
            "intro": (
                "Arsitektur CNN yang menggunakan residual learning "
                "dan koneksi shortcut untuk membantu pelatihan jaringan yang dalam."
            ),
            "architecture": (
                "Menggunakan ResNet50 pretrained ImageNet. Classifier "
                "diganti dengan Global Average Pooling, Dropout 0.3, "
                "dan Dense Softmax untuk 11 kelas."
            ),
            "training": "Pelatihan classifier dilanjutkan fine-tuning pada 30 layer terakhir.",
            "tag": "TRANSFER LEARNING"
        },
        {
            "name": "MobileNetV2",
            "intro": (
                "Arsitektur CNN ringan yang dirancang untuk efisiensi "
                "komputasi dengan inverted residual dan depthwise separable convolution."
            ),
            "architecture": (
                "Menggunakan MobileNetV2 pretrained ImageNet tanpa top "
                "classifier. Bagian akhir menggunakan Global Average "
                "Pooling, Dropout 0.3, dan Dense Softmax untuk 11 kelas."
            ),
            "training": "Pelatihan classifier dilanjutkan fine-tuning pada 30 layer terakhir.",
            "tag": "LIGHTWEIGHT MODEL"
        }
    ]

    for detail, accent in zip(model_details, ["#286A9C", "#55A9D8", "#F2B84B"]):
        st.markdown(
            f'<div class="model-row" style="border-left-color:{accent}">'
            f'<div><div class="model-name">{detail["name"]}</div>'
            f'<div class="model-detail-tag">{detail["tag"]}</div></div>'
            f'<div><div class="model-detail-section">Gambaran Model</div>'
            f'<div class="model-detail-text">{detail["intro"]}</div>'
            f'<div class="model-detail-section">Proses Training</div>'
            f'<div class="model-detail-text">{detail["training"]}</div></div>'
            f'<div><div class="model-detail-section">Arsitektur</div>'
            f'<div class="model-detail-text">{detail["architecture"]}</div></div></div>',
            unsafe_allow_html=True
        )

    section_header("Perbandingan Karakteristik Arsitektur")

    comparison = pd.DataFrame({
        "Karakteristik": [
            "Jenis pendekatan",
            "Bobot awal",
            "Karakteristik utama",
            "Classifier",
            "Peran dalam penelitian"
        ],
        "CNN": [
            "Custom CNN",
            "Inisialisasi dari awal",
            "Ekstraksi fitur konvolusi",
            "GAP, Dense 256, Dropout 0.4, Softmax",
            "Model dasar (baseline)"
        ],
        "ResNet50": [
            "Transfer Learning",
            "ImageNet",
            "Residual Learning",
            "GAP, Dropout 0.3, Softmax",
            "Model dengan jaringan lebih dalam"
        ],
        "MobileNetV2": [
            "Transfer Learning",
            "ImageNet",
            "Efisiensi komputasi",
            "GAP, Dropout 0.3, Softmax",
            "Model ringan sebagai pembanding"
        ]
    })

    render_html_table(comparison)


# ============================================================
# 12. HALAMAN RINGKASAN
# ============================================================

elif page == "Ringkasan":

    show_header(
        "Ringkasan Evaluasi",
        "Perbandingan performa dan hasil evaluasi tiga model klasifikasi cuaca."
    )

    best = METRICS["Accuracy"].idxmax()

    st.markdown(
        f'<div class="best-model"><div><span>Model dengan akurasi tertinggi</span><strong>{best}</strong></div>'
        f'<div><span>Accuracy</span><strong>{METRICS.loc[best, "Accuracy"]:.2%}</strong></div>'
        f'<div><span>F1 Macro</span><strong>{METRICS.loc[best, "F1 macro"]:.2%}</strong></div>'
        f'<div><span>Inferensi Colab</span><strong>{METRICS.loc[best, "Inferensi Colab (ms)"]:.2f} ms</strong></div></div>',
        unsafe_allow_html=True
    )

    tab_perf, tab_cm, tab_report, tab_data = st.tabs(
        ["Performa", "Confusion Matrix", "Classification Report", "Data Eksperimen"]
    )

    with tab_perf:

        section_header("Perbandingan Performa Model")

        display_metrics = METRICS.copy().reset_index()
        display_metrics = display_metrics.rename(columns={"index": "Model"})

        for column in ["Accuracy", "F1 macro"]:
            display_metrics[column] = display_metrics[column].map(lambda x: f"{x:.2%}")

        display_metrics["Inferensi Colab (ms)"] = display_metrics[
            "Inferensi Colab (ms)"
        ].map(lambda x: f"{x:.2f}")

        render_html_table(display_metrics)

        st.markdown(
            '<div class="small-note">Waktu inferensi merupakan hasil pengukuran pada eksperimen '
            'di Google Colab. Angka Accuracy dan F1 Macro mengikuti nilai yang tercantum pada '
            'kode proyek saat ini.</div>',
            unsafe_allow_html=True
        )

        plot_metric_comparison()

    with tab_cm:

        section_header(
            "Confusion Matrix Ketiga Model",
            "Ditampilkan dari file evaluasi yang tersedia pada folder results."
        )

        cm_columns = st.columns(3)

        for col, model_name in zip(cm_columns, ["CNN", "ResNet50", "MobileNetV2"]):

            with col:

                st.markdown(f"**{model_name}**")
                cm_path = find_result_file(f"cm_{model_name}.png")

                if cm_path:
                    st.image(cm_path, use_container_width=True)
                else:
                    st.info(f"File cm_{model_name}.png belum ditemukan.")

    with tab_report:

        for model_name in ["CNN", "ResNet50", "MobileNetV2"]:

            report_path = find_result_file(f"report_{model_name}.txt")

            if report_path:

                try:
                    with open(report_path, "r", encoding="utf-8") as f:
                        report_text = f.read()

                    render_report(report_text, model_name)

                except Exception as e:
                    st.error(f"Gagal membaca report {model_name}: {e}")

            else:

                st.info(f"File report_{model_name}.txt belum tersedia.")

    with tab_data:

        section_header("Data Perbandingan Eksperimen")

        comparison_path = find_result_file("perbandingan.csv")

        if comparison_path:

            try:
                render_html_table(pd.read_csv(comparison_path))

            except Exception as e:
                st.error(f"Gagal membaca perbandingan.csv: {e}")

        else:

            st.info(
                "File perbandingan.csv belum ditemukan. Tabel performa di tab Performa "
                "tetap menggunakan angka evaluasi yang tercantum pada kode awal."
            )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown(
    '<div class="small-note" style="text-align:center">'
    'Weather Classification Using CNN, ResNet50, and MobileNetV2 · Deep Learning Project</div>',
    unsafe_allow_html=True
)