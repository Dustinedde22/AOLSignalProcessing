import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import signal, stats

st.set_page_config(
    page_title="Klasifikasi Sinyal Seismik",
    page_icon="🌋",
    layout="wide",
)

# --- CUSTOM CSS: DARK SLATE GRAY BOX & ORANGE VOLCANO THEME ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Background luar abu-abu gelap */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #334155 !important;
        color: #0F172A !important;
    }

    [data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* Kotak utama (Main Box) */
    .block-container {
        max-width: 1080px !important;
        margin: 1.5rem auto 2.5rem auto !important;
        background-color: #CBD5E1 !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 24px !important;
        padding: 1.8rem 2rem 2.2rem 2rem !important;
        box-shadow: 0 22px 48px rgba(15, 23, 42, 0.35) !important;
    }

    @media (max-width: 768px) {
        .block-container {
            margin: 0.75rem 0.5rem 1.8rem 0.5rem !important;
            padding: 1.15rem 1rem 1.4rem 1rem !important;
            border-radius: 18px !important;
        }
    }

    /* Panel dalam (kiri & kanan) */
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > div:first-child .sg-panel-anchor),
    [data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > div:first-child .sg-panel-anchor) {
        background-color: #E2E8F0 !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 16px !important;
        padding: 1.3rem 1.4rem !important;
        box-shadow: none !important;
    }

    @media (max-width: 768px) {
        [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > div:first-child .sg-panel-anchor),
        [data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > div:first-child .sg-panel-anchor) {
            padding: 1rem 0.95rem !important;
        }
    }

    .sg-panel-anchor {
        display: none;
    }

    /* Cegah tag code & caption menjadi gelap/pudar di dark mode */
    code {
        background-color: #F1F5F9 !important;
        color: #1E293B !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        padding: 0.1rem 0.35rem !important;
        font-size: 0.8rem !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: #334155 !important;
    }

    /* Kontras kotak peringatan (st.warning / st.error) agar terbaca jelas */
    [data-testid="stAlert"],
    [data-testid="stAlertContainer"],
    div[role="alert"] {
        background-color: #FEF3C7 !important;
        border: 1px solid #D97706 !important;
        border-radius: 12px !important;
        color: #78350F !important;
    }

    [data-testid="stAlert"] *,
    [data-testid="stAlertContainer"] *,
    div[role="alert"] * {
        color: #78350F !important;
        font-weight: 600 !important;
    }

    [data-testid="stAlert"] svg,
    [data-testid="stAlertContainer"] svg,
    div[role="alert"] svg {
        fill: #B45309 !important;
        color: #B45309 !important;
    }

    /* Header Aplikasi */
    .sg-header-wrap {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }

    .sg-logo-box {
        width: 46px;
        height: 46px;
        border-radius: 13px;
        background-color: #FFF7ED;
        border: 1.5px solid #FB923C;
        color: #EA580C;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    .sg-app-title {
        color: #0F172A !important;
        font-size: 1.45rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.2 !important;
        margin: 0 !important;
    }

    .sg-app-sub {
        color: #334155 !important;
        font-size: 0.86rem !important;
        margin: 0.2rem 0 0 0 !important;
    }

    .sg-spec-wrap {
        text-align: right;
    }

    @media (max-width: 768px) {
        .sg-spec-wrap {
            text-align: left !important;
            margin-top: 0.35rem;
        }
        .sg-app-title {
            font-size: 1.2rem !important;
        }
    }

    .sg-spec-chip {
        display: inline-block;
        background-color: #E2E8F0;
        border: 1px solid #94A3B8;
        color: #1E293B !important;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
    }

    .sg-divider {
        border: none;
        border-top: 1px solid #94A3B8;
        margin: 1.25rem 0 1.35rem 0;
    }

    /* Typography Panel */
    .sg-kicker-orange {
        color: #C2410C !important;
        font-size: 0.72rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        margin-bottom: 0.3rem !important;
    }

    .sg-panel-title {
        color: #0F172A !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.25rem 0 !important;
    }

    .sg-panel-sub {
        color: #334155 !important;
        font-size: 0.83rem !important;
        margin: 0 !important;
        line-height: 1.5 !important;
    }

    .sg-col-list {
        color: #0F172A !important;
        font-weight: 600 !important;
    }

    /* Radio Pill Mode (Abu-abu & Oranye saat aktif) */
    div[data-testid="stRadio"] > div {
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    div[data-testid="stRadio"] label {
        background-color: #E2E8F0 !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 10px !important;
        padding: 0.4rem 0.9rem !important;
        cursor: pointer !important;
        transition: all 0.15s ease !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background-color: #FFF7ED !important;
        border-color: #EA580C !important;
    }
    div[data-testid="stRadio"] label p {
        color: #1E293B !important;
        font-size: 0.83rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) p {
        color: #C2410C !important;
    }
    div[data-testid="stRadio"] input {
        accent-color: #EA580C !important;
    }

    /* Input angka & text input search kontras tinggi */
    [data-testid="stNumberInputContainer"],
    [data-testid="stNumberInputContainer"] > div,
    [data-testid="stTextInputRootElement"],
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        box-shadow: none !important;
    }

    [data-testid="stNumberInputContainer"],
    [data-testid="stTextInputRootElement"] {
        border: 1px solid #94A3B8 !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }

    [data-testid="stNumberInputContainer"]:focus-within,
    [data-testid="stTextInputRootElement"]:focus-within {
        border-color: #EA580C !important;
        box-shadow: 0 0 0 2px rgba(234, 88, 12, 0.2) !important;
    }

    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        border: none !important;
        border-radius: 0 !important;
    }

    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInputField"],
    [data-testid="stTextInput"] input,
    div[data-baseweb="input"] input {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        opacity: 1 !important;
        caret-color: #EA580C !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        padding-left: 0.7rem !important;
    }

    [data-testid="stNumberInput"] input::placeholder,
    [data-testid="stNumberInputField"]::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    div[data-baseweb="input"] input::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
        font-weight: 400 !important;
    }

    [data-testid="stNumberInput"] button {
        background-color: #F1F5F9 !important;
        color: #334155 !important;
        border: none !important;
        border-left: 1px solid #CBD5E1 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }

    [data-testid="stNumberInput"] button:hover {
        background-color: #FFF7ED !important;
        color: #EA580C !important;
    }

    [data-testid="stNumberInput"] button svg {
        fill: currentColor !important;
    }

    label[data-testid="stWidgetLabel"] p {
        font-size: 0.8rem !important;
        font-weight: 700 !important;
        color: #1E293B !important;
        white-space: nowrap !important;
    }

    /* File Uploader & Tombol Browse Files terang */
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 1.5px dashed #94A3B8 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] div {
        color: #334155 !important;
    }

    [data-testid="stFileUploaderDropzone"] svg {
        fill: #475569 !important;
        color: #475569 !important;
    }

    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        padding: 0.38rem 0.85rem !important;
        box-shadow: none !important;
    }

    [data-testid="stFileUploader"] button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #FFF7ED !important;
        color: #EA580C !important;
        border-color: #EA580C !important;
    }

    [data-testid="stFileUploaderFile"] {
        background-color: #F8FAFC !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.7rem !important;
    }

    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFile"] small {
        color: #0F172A !important;
    }

    /* Tabel Contoh & Hasil dengan Horizontal + Vertical Slide Bar */
    .sg-csv-example-box {
        margin-top: 1rem;
        background-color: #F8FAFC;
        border: 1px solid #94A3B8;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
    }

    .sg-csv-example-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.5rem;
    }

    .sg-csv-example-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #0F172A;
    }

    .sg-csv-scroll-hint {
        font-size: 0.72rem;
        font-weight: 700;
        color: #C2410C;
        white-space: nowrap;
    }

    .sg-table-scroll {
        width: 100%;
        max-height: 240px;
        overflow-x: auto;
        overflow-y: auto;
        -webkit-overflow-scrolling: touch;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        background-color: #FFFFFF;
    }

    .sg-table-scroll::-webkit-scrollbar,
    .sg-batch-list::-webkit-scrollbar {
        width: 7px;
        height: 8px;
    }

    .sg-table-scroll::-webkit-scrollbar-track,
    .sg-batch-list::-webkit-scrollbar-track {
        background: #E2E8F0;
        border-radius: 8px;
    }

    .sg-table-scroll::-webkit-scrollbar-thumb,
    .sg-batch-list::-webkit-scrollbar-thumb {
        background: #94A3B8;
        border-radius: 999px;
    }

    .sg-table-scroll::-webkit-scrollbar-thumb:hover,
    .sg-batch-list::-webkit-scrollbar-thumb:hover {
        background: #EA580C;
    }

    .sg-sample-table {
        width: max-content;
        border-collapse: collapse;
        font-size: 0.76rem;
        color: #0F172A;
    }

    .sg-sample-table th {
        position: sticky;
        top: 0;
        z-index: 2;
        background-color: #E2E8F0;
        color: #0F172A;
        font-weight: 700;
        text-align: left;
        padding: 0.48rem 0.7rem;
        border-bottom: 1px solid #CBD5E1;
        white-space: nowrap;
    }

    .sg-sample-table td {
        padding: 0.42rem 0.7rem;
        border-bottom: 1px solid #E2E8F0;
        color: #334155;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }

    .sg-sample-table tr:last-child td {
        border-bottom: none;
    }

    /* Kartu ringkasan prediksi batch per sampel dengan vertical scroll & mobile-safe wrap */
    .sg-batch-list {
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
        max-height: 250px;
        overflow-y: auto;
        -webkit-overflow-scrolling: touch;
        padding-right: 0.25rem;
        margin-bottom: 0.9rem;
    }

    .sg-batch-card {
        background-color: #F8FAFC;
        border: 1px solid #94A3B8;
        border-radius: 12px;
        padding: 0.68rem 0.85rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.55rem;
    }

    .sg-batch-left {
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        min-width: 0;
        flex: 1 1 200px;
    }

    .sg-batch-idx {
        font-size: 0.76rem;
        font-weight: 700;
        color: #334155;
        background-color: #E2E8F0;
        padding: 0.22rem 0.5rem;
        border-radius: 6px;
        flex-shrink: 0;
    }

    .sg-batch-pred {
        font-size: 0.92rem;
        font-weight: 800;
        color: #0F172A;
    }

    .sg-batch-probs {
        font-size: 0.75rem;
        color: #475569;
        margin-top: 0.14rem;
        word-break: break-word;
    }

    /* Tombol Sekunder (Abu-abu) & Utama (Oranye) */
    .stButton > button,
    [data-testid="stDownloadButton"] > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        padding: 0.48rem 0.95rem !important;
        border: 1px solid #94A3B8 !important;
        background-color: #F8FAFC !important;
        color: #1E293B !important;
        white-space: nowrap !important;
        transition: all 0.15s ease !important;
    }

    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        border-color: #EA580C !important;
        color: #EA580C !important;
        background-color: #FFF7ED !important;
    }

    .stButton > button[kind="primary"] {
        background-color: #EA580C !important;
        border-color: #EA580C !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #C2410C !important;
        border-color: #C2410C !important;
    }

    /* Area Empty State di dalam kotak kanan */
    .sg-empty-zone {
        min-height: 360px;
        background-color: #F8FAFC;
        border: 1.5px dashed #94A3B8;
        border-radius: 12px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 2rem 1.25rem;
    }

    .sg-empty-icon {
        width: 50px;
        height: 50px;
        border-radius: 13px;
        background-color: #FFF7ED;
        border: 1px solid #FB923C;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.9rem;
        color: #EA580C;
    }

    /* Badge confidence oranye */
    .sg-conf-badge {
        display: inline-block;
        white-space: nowrap;
        background: #FFF7ED;
        color: #C2410C !important;
        border: 1px solid #FB923C;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* Progress bar hasil probabilitas */
    .sg-prob-row {
        margin-bottom: 1rem;
    }
    .sg-prob-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 0.35rem;
    }
    .sg-prob-track {
        width: 100%;
        height: 10px;
        background-color: #CBD5E1;
        border-radius: 999px;
        overflow: hidden;
    }
    .sg-prob-fill-top {
        height: 100%;
        background-color: #EA580C;
        border-radius: 999px;
    }
    .sg-prob-fill-other {
        height: 100%;
        background-color: #64748B;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load("seismic_rf.joblib")


bundle = load_bundle()
rf = bundle["model"]
FEATURE_COLS = bundle["features"]
SETTINGS = bundle["settings"]

CLASS_DESC = {
    "LP": "Long Period — Resonansi fluida magmatik",
    "TC": "Tornillo / Hybrid — Sinyal berekor panjang",
    "TR": "Tremor — Getaran vulkanik kontinu",
    "VT": "Volcano-Tectonic — Rekahan batuan tektonik",
}

PRESET_TC = {
    "rms": 0.1200, "kurtosis": 4.5000, "zcr": 0.0800,
    "dom_freq": 3.2000, "centroid": 4.1000, "bandwith": 2.3000,
    "entropy": 0.7400, "band_low": 0.4500, "band_mid": 0.4000, "band_high": 0.1500,
}

SAMPLE_CSV_DF = pd.DataFrame(
    [
        PRESET_TC,
        {
            "rms": 0.0950, "kurtosis": 3.1000, "zcr": 0.0450,
            "dom_freq": 1.8000, "centroid": 2.3500, "bandwith": 1.1500,
            "entropy": 0.5800, "band_low": 0.7800, "band_mid": 0.1800, "band_high": 0.0400,
        },
        {
            "rms": 0.2400, "kurtosis": 8.2000, "zcr": 0.1950,
            "dom_freq": 7.4000, "centroid": 6.8500, "bandwith": 2.9000,
            "entropy": 0.8600, "band_low": 0.1200, "band_mid": 0.3100, "band_high": 0.5700,
        },
    ]
)[FEATURE_COLS]

for feat in FEATURE_COLS:
    if f"inp_{feat}" not in st.session_state:
        st.session_state[f"inp_{feat}"] = None

if "result" not in st.session_state:
    st.session_state.result = None
if "batch_sample_search" not in st.session_state:
    st.session_state.batch_sample_search = ""


def fill_preset_tc():
    for feat, val in PRESET_TC.items():
        st.session_state[f"inp_{feat}"] = float(val)


def reset_all():
    st.session_state.result = None
    st.session_state.batch_sample_search = ""
    for feat in FEATURE_COLS:
        st.session_state[f"inp_{feat}"] = None


def parse_sample_search(query: str, total_rows: int):
    """Mengembalikan daftar indeks 0-based berdasarkan pencarian nomor sampel (mis. '15', '1, 5, 10', atau '10-25')."""
    cleaned = query.strip()
    if not cleaned:
        return list(range(total_rows)), None

    selected = set()
    parts = [p.strip().lstrip("#") for p in cleaned.split(",") if p.strip()]
    for part in parts:
        if "-" in part:
            bounds = [b.strip().lstrip("#") for b in part.split("-", 1)]
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                start_idx, end_idx = int(bounds[0]), int(bounds[1])
                if start_idx > end_idx:
                    start_idx, end_idx = end_idx, start_idx
                for s in range(start_idx, end_idx + 1):
                    if 1 <= s <= total_rows:
                        selected.add(s - 1)
            else:
                return [], f"Format pencarian tidak valid. Gunakan angka sampel (1–{total_rows}), contoh: 15 atau 10-25."
        elif part.isdigit():
            s = int(part)
            if 1 <= s <= total_rows:
                selected.add(s - 1)
        else:
            return [], f"Format pencarian tidak valid. Gunakan angka sampel (1–{total_rows}), contoh: 15 atau 10-25."

    if not selected:
        return [], f"Sampel tidak ditemukan. Masukkan nomor sampel antara 1 sampai {total_rows}."

    return sorted(selected), None


def extract_features_from_signal(raw_sig: np.ndarray) -> dict:
    """Ekstraksi 10 fitur dengan pemotongan peak-window (argmax) dan normalisasi amplitudo."""
    fs = SETTINGS["FS"]
    win = SETTINGS["WIN"]
    lowcut, highcut = SETTINGS["band"]

    sig = np.asarray(raw_sig, dtype=float).flatten()
    sig = signal.detrend(sig)
    sos = signal.butter(4, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, sig)

    if len(x) > win:
        peak = int(np.argmax(np.abs(x)))
        start = max(0, min(peak - win // 2, len(x) - win))
        x = x[start : start + win]
    elif len(x) < win:
        x = np.pad(x, (0, win - len(x)))

    x = x / (np.max(np.abs(x)) + 1e-12)

    rms = float(np.sqrt(np.mean(x ** 2)))
    kurt = float(stats.kurtosis(x))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    freqs, psd = signal.welch(x, fs=fs, nperseg=min(256, len(x)))
    psd_norm = psd / (np.sum(psd) + 1e-12)
    dom_freq = float(freqs[np.argmax(psd)])
    centroid = float(np.sum(freqs * psd_norm))
    bandwith = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd_norm)))
    entropy = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12)) / np.log2(len(psd_norm)))

    total_e = np.sum(psd[(freqs >= 1) & (freqs <= 10)]) + 1e-12
    band_low = float(np.sum(psd[(freqs >= 1) & (freqs < 3)]) / total_e)
    band_mid = float(np.sum(psd[(freqs >= 3) & (freqs < 6)]) / total_e)
    band_high = float(np.sum(psd[(freqs >= 6) & (freqs <= 10)]) / total_e)

    return {
        "rms": rms, "kurtosis": kurt, "zcr": zcr,
        "dom_freq": dom_freq, "centroid": centroid, "bandwith": bandwith,
        "entropy": entropy, "band_low": band_low, "band_mid": band_mid, "band_high": band_high,
    }


def run_inference(df_input: pd.DataFrame):
    X = df_input[FEATURE_COLS]
    preds = rf.predict(X)
    probas = rf.predict_proba(X)
    st.session_state.batch_sample_search = ""
    st.session_state.result = {
        "df": df_input.copy(),
        "preds": preds,
        "probas": probas,
    }


def render_scrollable_table(df_show: pd.DataFrame):
    headers_html = "".join(f"<th>{col}</th>" for col in df_show.columns)
    rows_html = ""
    for _, row in df_show.iterrows():
        cells = "".join(
            f"<td><b>{val}</b></td>" if col == "Prediksi"
            else (f"<td>{val:.4f}</td>" if isinstance(val, (float, np.floating)) else f"<td>{val}</td>")
            for col, val in row.items()
        )
        rows_html += f"<tr>{cells}</tr>"
    return (
        f'<div class="sg-table-scroll">'
        f'<table class="sg-sample-table"><thead><tr>{headers_html}</tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div>"
    )


# --- HEADER UTAMA (IKON VOLCANO + JUDUL KLASIFIKASI SINYAL SEISMIK) ---
h_left, h_right = st.columns([2.2, 1.3], vertical_alignment="center")
with h_left:
    st.markdown(
        """
        <div class="sg-header-wrap">
            <div class="sg-logo-box">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 20h18L15.5 10h-7L3 20z"></path>
                    <path d="M9.5 10l1.5 2.5L13 10.5l1.5 1.5"></path>
                    <path d="M12 7V4"></path>
                    <path d="M9 7.5L7.5 5.5"></path>
                    <path d="M15 7.5l1.5-2"></path>
                </svg>
            </div>
            <div>
                <p class="sg-app-title">Klasifikasi Sinyal Seismik</p>
                <p class="sg-app-sub">Identifikasi 4 kelas kejadian vulkanik (LP, TC, TR, VT) berbasis Random Forest</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_right:
    st.markdown(
        f'<div class="sg-spec-wrap"><span class="sg-spec-chip">{SETTINGS["FS"]} Hz · {SETTINGS["WIN"]} Sampel · {SETTINGS["band"][0]}–{SETTINGS["band"][1]} Hz</span></div>',
        unsafe_allow_html=True,
    )

st.markdown('<hr class="sg-divider">', unsafe_allow_html=True)

# --- TOOLBAR KONTROL RINGKAS ---
tb_left, tb_right = st.columns([2.2, 1.2], vertical_alignment="center")
with tb_left:
    input_mode = st.radio(
        "Mode Input",
        ["Input Manual", "Upload CSV"],
        horizontal=True,
        label_visibility="collapsed",
    )
with tb_right:
    if input_mode == "Input Manual":
        b_ex, b_rs = st.columns([1.2, 0.9], gap="small")
        with b_ex:
            st.button("Contoh TC", on_click=fill_preset_tc, use_container_width=True)
        with b_rs:
            st.button("Reset", on_click=reset_all, use_container_width=True)
    else:
        _, b_rs = st.columns([1.2, 0.9], gap="small")
        with b_rs:
            st.button("Reset", on_click=reset_all, use_container_width=True)

st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

# --- AREA KERJA 2 KOLOM DI DALAM KOTAK UTAMA ---
col_left, col_right = st.columns([1.2, 1.6], gap="large")

with col_left:
    with st.container(border=True):
        st.markdown('<div class="sg-panel-anchor"></div>', unsafe_allow_html=True)
        if input_mode == "Input Manual":
            st.markdown('<p class="sg-panel-title">Parameter sinyal</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="sg-panel-sub" style="margin-bottom: 1rem;">Isi 10 fitur hasil ekstraksi sinyal seismik.</p>',
                unsafe_allow_html=True,
            )

            f_col1, f_col2 = st.columns(2, gap="medium")
            for idx, feat in enumerate(FEATURE_COLS):
                target = f_col1 if idx < 5 else f_col2
                target.number_input(
                    feat,
                    value=st.session_state[f"inp_{feat}"],
                    placeholder="Isi nilai...",
                    format="%.4f",
                    key=f"inp_{feat}",
                )

            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            if st.button("Prediksi Sekarang", type="primary", use_container_width=True):
                current_vals = {feat: st.session_state[f"inp_{feat}"] for feat in FEATURE_COLS}
                missing = [feat for feat, val in current_vals.items() if val is None]
                if missing:
                    st.warning(f"Lengkapi semua 10 parameter terlebih dahulu ({len(missing)} belum diisi).")
                else:
                    run_inference(pd.DataFrame([current_vals])[FEATURE_COLS])
        else:
            col_names_str = ", ".join(FEATURE_COLS)
            st.markdown('<p class="sg-panel-title">Unggah berkas CSV</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="sg-panel-sub" style="margin-bottom: 0.9rem;">Mendukung tabel 10 fitur (<span class="sg-col-list">{col_names_str}</span>) atau sinyal mentah 1 kolom (1000–6000 sampel).</p>',
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader("Pilih file CSV", type=["csv"], label_visibility="collapsed")
            if uploaded is not None:
                df_up = pd.read_csv(uploaded)
                st.caption(f"Berkas terbaca: {df_up.shape[0]} baris × {df_up.shape[1]} kolom")
                if set(FEATURE_COLS).issubset(df_up.columns):
                    if st.button("Prediksi Berkas CSV", type="primary", use_container_width=True):
                        run_inference(df_up)
                elif df_up.shape[1] == 1:
                    if st.button("Ekstrak & Prediksi Sinyal", type="primary", use_container_width=True):
                        feats = extract_features_from_signal(df_up.iloc[:, 0].values)
                        run_inference(pd.DataFrame([feats]))
                else:
                    st.error(f"Kolom CSV tidak sesuai. Pastikan memuat: ({col_names_str})")

            # Kotak Contoh CSV dengan Horizontal Slide Bar
            table_html = render_scrollable_table(SAMPLE_CSV_DF)
            st.markdown(
                f"""
                <div class="sg-csv-example-box">
                    <div class="sg-csv-example-head">
                        <span class="sg-csv-example-title">Contoh format CSV (3 sampel)</span>
                        <span class="sg-csv-scroll-hint">Geser ke samping →</span>
                    </div>
                    {table_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh Contoh CSV",
                data=SAMPLE_CSV_DF.to_csv(index=False).encode("utf-8"),
                file_name="contoh_seismik_10fitur.csv",
                mime="text/csv",
                use_container_width=True,
            )

with col_right:
    with st.container(border=True):
        st.markdown('<div class="sg-panel-anchor"></div>', unsafe_allow_html=True)
        res = st.session_state.result
        if res is None:
            st.markdown(
                """
                <div class="sg-empty-zone">
                    <div class="sg-empty-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M3 20h18L15.5 10h-7L3 20z"></path>
                            <path d="M9.5 10l1.5 2.5L13 10.5l1.5 1.5"></path>
                            <path d="M12 7V4"></path>
                            <path d="M9 7.5L7.5 5.5"></path>
                            <path d="M15 7.5l1.5-2"></path>
                        </svg>
                    </div>
                    <p class="sg-panel-title" style="margin-bottom: 0.3rem;">Belum ada hasil prediksi</p>
                    <p class="sg-panel-sub" style="max-width: 360px;">
                        Hasil klasifikasi dan distribusi probabilitas tampil di area ini setelah parameter dijalankan.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            preds = res["preds"]
            probas = res["probas"]

            if len(preds) == 1:
                pred_cls = str(preds[0])
                prob_row = probas[0]
                top_conf = float(np.max(prob_row)) * 100

                st.markdown('<div class="sg-kicker-orange">HASIL KLASIFIKASI</div>', unsafe_allow_html=True)
                h_l, h_r = st.columns([2.2, 1], vertical_alignment="center")
                with h_l:
                    st.markdown(
                        f'<p style="margin:0; font-size:1.75rem; font-weight:800; color:#0F172A !important;">Kelas {pred_cls}</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<p class="sg-panel-sub" style="margin-top:0.2rem;">{CLASS_DESC.get(pred_cls, "")}</p>',
                        unsafe_allow_html=True,
                    )
                with h_r:
                    st.markdown(
                        f'<div style="text-align:right;"><span class="sg-conf-badge">Confidence {top_conf:.2f}%</span></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<hr style='border:none; border-top:1px solid #94A3B8; margin:1.2rem 0;'>", unsafe_allow_html=True)

                paired = sorted(zip(rf.classes_, prob_row), key=lambda item: item[1], reverse=True)
                for rank, (cls_name, prob_val) in enumerate(paired):
                    pct = float(prob_val) * 100
                    fill_cls = "sg-prob-fill-top" if rank == 0 else "sg-prob-fill-other"
                    weight = "700" if rank == 0 else "500"
                    color = "#0F172A" if rank == 0 else "#475569"
                    st.markdown(
                        f"""
                        <div class="sg-prob-row">
                            <div class="sg-prob-head">
                                <span style="font-weight:{weight}; color:{color} !important;">{cls_name} — {CLASS_DESC.get(cls_name, '').split('—')[0].strip()}</span>
                                <span style="font-weight:{weight}; color:{color} !important;">{pct:.2f}%</span>
                            </div>
                            <div class="sg-prob-track">
                                <div class="{fill_cls}" style="width:{max(pct, 1.5):.2f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                total_samples = len(preds)
                st.markdown('<div class="sg-kicker-orange">HASIL PREDIKSI BATCH</div>', unsafe_allow_html=True)
                st.success(f"Prediksi selesai untuk {total_samples} sampel. Gulir ke bawah untuk melihat hasil.")

                head_l, head_r = st.columns([1.2, 1.8], vertical_alignment="center")
                with head_l:
                    st.markdown(
                        f'<p class="sg-panel-title" style="margin:0;">{total_samples} sampel diprediksi</p>',
                        unsafe_allow_html=True,
                    )
                with head_r:
                    search_query = st.text_input(
                        "Cari nomor sampel",
                        placeholder=f"Cari sampel ke- (1–{total_samples})...",
                        label_visibility="collapsed",
                        key="batch_sample_search",
                    )

                # Susun DataFrame lengkap terlebih dahulu
                pred_front = pd.DataFrame({
                    "Sampel": np.arange(1, total_samples + 1),
                    "Prediksi": preds,
                    "Confidence (%)": np.round(np.max(probas, axis=1) * 100, 2),
                })
                for i, c in enumerate(rf.classes_):
                    pred_front[f"Prob_{c}"] = np.round(probas[:, i], 4)

                full_out_df = pd.concat([pred_front, res["df"].reset_index(drop=True)], axis=1)

                # Filter indeks berdasarkan pencarian nomor sampel
                matched_indices, search_err = parse_sample_search(search_query, total_samples)

                if search_err:
                    st.warning(search_err)
                else:
                    if search_query.strip():
                        st.caption(f"Menampilkan {len(matched_indices)} dari {total_samples} sampel")

                    cards_html = '<div class="sg-batch-list">'
                    for idx_0 in matched_indices:
                        sample_num = idx_0 + 1
                        pred_item = preds[idx_0]
                        prob_row = probas[idx_0]
                        top_conf = float(np.max(prob_row)) * 100
                        sorted_probs = sorted(zip(rf.classes_, prob_row), key=lambda x: x[1], reverse=True)
                        prob_summary = " · ".join(f"{c}: {p * 100:.1f}%" for c, p in sorted_probs)
                        cards_html += (
                            f'<div class="sg-batch-card">'
                            f'  <div class="sg-batch-left">'
                            f'    <span class="sg-batch-idx">#{sample_num}</span>'
                            f'    <div>'
                            f'      <div class="sg-batch-pred">Kelas {pred_item}</div>'
                            f'      <div class="sg-batch-probs">{prob_summary}</div>'
                            f'    </div>'
                            f'  </div>'
                            f'  <span class="sg-conf-badge">{top_conf:.2f}%</span>'
                            f'</div>'
                        )
                    cards_html += "</div>"
                    st.markdown(cards_html, unsafe_allow_html=True)

                    filtered_df = full_out_df.iloc[matched_indices]
                    st.markdown(render_scrollable_table(filtered_df), unsafe_allow_html=True)

                st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
                st.download_button(
                    f"Unduh Hasil CSV ({total_samples} sampel)",
                    data=full_out_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_klasifikasi_seismik.csv",
                    mime="text/csv",
                )
