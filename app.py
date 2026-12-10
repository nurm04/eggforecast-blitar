import io
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from prophet import Prophet

st.set_page_config(
    page_title="EggForecast Admin — Kota Blitar",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTHS_MAP = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4,
    "mei": 5, "juni": 6, "juli": 7, "agustus": 8,
    "september": 9, "oktober": 10, "november": 11, "desember": 12,
}

MONTHS_ID = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def inject_egg_palette_css():
    cream_bg = "#FAF4E8"
    cream_card = "#FFFDF9"
    cream_pill = "#F3E7CE"
    amber_primary = "#C87A14"
    amber_dark = "#9A5B09"
    amber_soft = "rgba(200, 122, 20, 0.15)"
    cocoa_dark = "#3B2414"
    cocoa_dropzone = "#4D301B"
    cocoa_text = "#2D1B0E"
    cocoa_muted = "#5E4330"
    border_cream = "#DFCCA8"

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {cream_bg} !important;
            color: {cocoa_text} !important;
        }}

        header[data-testid="stHeader"] {{
            background-color: {cream_bg} !important;
            border-bottom: 1px solid {border_cream} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] [data-testid="stBaseButton-header"],
        header[data-testid="stHeader"] [data-testid="stBaseButton-headerNoPadding"],
        [data-testid="collapsedControl"] button {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
            box-shadow: 0 1px 3px rgba(59, 36, 20, 0.06) !important;
        }}
        header[data-testid="stHeader"] button:hover,
        [data-testid="collapsedControl"] button:hover {{
            background-color: {cream_pill} !important;
            border-color: {amber_primary} !important;
            color: {amber_dark} !important;
        }}

        [data-testid="stSidebarHeader"] {{
            padding: 12px 14px 4px 14px !important;
            display: flex !important;
            justify-content: flex-end !important;
            align-items: center !important;
        }}
        [data-testid="stSidebarHeader"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebarCollapseButton"] > button,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] {{
            width: 36px !important;
            height: 36px !important;
            min-width: 36px !important;
            padding: 0 !important;
            border-radius: 9px !important;
            background-color: {cream_pill} !important;
            background: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            opacity: 1 !important;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.22) !important;
        }}
        [data-testid="stSidebarHeader"] button svg,
        [data-testid="stSidebarCollapseButton"] button svg,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] svg {{
            width: 18px !important;
            height: 18px !important;
            fill: {cocoa_text} !important;
            stroke: {cocoa_text} !important;
            color: {cocoa_text} !important;
        }}
        [data-testid="stSidebarHeader"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"]:hover {{
            background-color: {amber_primary} !important;
            background: {amber_primary} !important;
            color: #FFFFFF !important;
            border-color: {amber_dark} !important;
        }}
        [data-testid="stSidebarHeader"] button:hover svg,
        [data-testid="stSidebarCollapseButton"] button:hover svg,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"]:hover svg {{
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
            color: #FFFFFF !important;
        }}

        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] div {{
            color: {cocoa_text};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {cocoa_dark} !important;
            border-right: 1px solid #57361E !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div,
        section[data-testid="stSidebar"] small,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: {cream_bg} !important;
        }}

        /* Perbaikan File Uploader Dropzone & Tombol Upload di Sidebar */
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] {{
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
        section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] {{
            background-color: {cocoa_dropzone} !important;
            background: {cocoa_dropzone} !important;
            border: 1.5px dashed {amber_primary} !important;
            border-radius: 12px !important;
            padding: 16px 14px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 10px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] section {{
            background: transparent !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            gap: 4px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {{
            color: {cream_bg} !important;
            opacity: 0.92 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg {{
            fill: {amber_primary} !important;
            color: {amber_primary} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
            background-color: {cream_pill} !important;
            background: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 6px 14px !important;
            margin-top: 4px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] span,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {{
            color: {cocoa_text} !important;
            opacity: 1 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
            background-color: {amber_primary} !important;
            background: {amber_primary} !important;
            border-color: {amber_dark} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover p,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover span,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover p {{
            color: #FFFFFF !important;
        }}

        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {cocoa_dropzone} !important;
            border-color: #734A2C !important;
            border-radius: 8px !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] {{
            background-color: {cocoa_dark} !important;
            border: 1px solid #734A2C !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] li {{
            background-color: {cocoa_dark} !important;
            color: {cream_bg} !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] li:hover {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
        }}

        .egg-header {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-radius: 14px;
            padding: 18px 24px;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            box-shadow: 0 2px 6px rgba(59, 36, 20, 0.05);
        }}
        .egg-brand-row {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .egg-logo-box {{
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: {cream_pill};
            color: {amber_dark} !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            border: 1px solid {border_cream};
            flex-shrink: 0;
        }}
        .egg-title {{
            font-size: 20px;
            font-weight: 700;
            color: {cocoa_text} !important;
            margin: 0;
            line-height: 1.25;
        }}
        .egg-subtitle {{
            font-size: 12.5px;
            color: {cocoa_muted} !important;
            margin: 3px 0 0 0;
        }}
        .egg-badge-pill {{
            background: {cream_pill};
            color: {amber_dark} !important;
            border: 1px solid {border_cream};
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }}
        @media (max-width: 1024px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 600px) {{
            .kpi-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .kpi-card {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 2px 5px rgba(59, 36, 20, 0.04);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .kpi-card:hover {{
            border-color: {amber_primary};
            transform: translateY(-1px);
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .kpi-label {{
            font-size: 11.5px;
            font-weight: 700;
            color: {cocoa_muted} !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .kpi-value {{
            font-size: 24px;
            font-weight: 700;
            color: {cocoa_text} !important;
            line-height: 1.2;
            margin-bottom: 8px;
        }}
        .kpi-footer {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            color: {cocoa_muted} !important;
        }}
        .badge-amber {{
            background: {amber_soft};
            color: {amber_dark} !important;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 11.5px;
        }}
        .badge-cocoa {{
            background: {cream_pill};
            color: {cocoa_text} !important;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 11.5px;
        }}

        .panel-header-box {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 2px 5px rgba(59, 36, 20, 0.04);
        }}
        .panel-title {{
            font-size: 15px;
            font-weight: 700;
            color: {cocoa_text} !important;
            margin: 0 0 4px 0;
        }}
        .panel-desc {{
            font-size: 12.5px;
            color: {cocoa_muted} !important;
            margin: 0;
        }}

        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            background: {cream_pill} !important;
            padding: 6px !important;
            border-radius: 12px !important;
            border: 1px solid {border_cream} !important;
            margin-bottom: 16px !important;
        }}
        div[data-testid="stTabs"] button[role="tab"] {{
            height: 38px !important;
            border-radius: 9px !important;
            padding: 0 16px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            color: {cocoa_text} !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            transition: all 0.15s ease !important;
        }}
        div[data-testid="stTabs"] button[role="tab"] p,
        div[data-testid="stTabs"] button[role="tab"] span {{
            color: {cocoa_text} !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stTabs"] button[role="tab"]:hover {{
            background: {cream_card} !important;
            border-color: {border_cream} !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            background: {amber_primary} !important;
            color: #FFFFFF !important;
            border-color: {amber_dark} !important;
            box-shadow: 0 2px 6px rgba(154, 91, 9, 0.22) !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span {{
            color: #FFFFFF !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        [data-testid="stDataFrame"] {{
            background-color: {cream_card} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 12px !important;
            padding: 6px !important;
            box-shadow: 0 2px 5px rgba(59, 36, 20, 0.04) !important;
        }}
        [data-testid="stDataFrame"] > div {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
        }}
        [data-testid="stDataFrame"] button,
        [data-testid="stDataFrame"] [data-testid="stElementToolbar"] button,
        [data-testid="stDataFrame"] [role="button"] {{
            background-color: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stDataFrame"] button:hover {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border-color: {amber_dark} !important;
        }}
        [data-testid="stDataFrame"] button svg,
        [data-testid="stDataFrame"] [data-testid="stElementToolbar"] svg {{
            fill: {cocoa_text} !important;
            color: {cocoa_text} !important;
        }}
        [data-testid="stDataFrame"] button:hover svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}

        [data-testid="stPopoverBody"],
        div[data-baseweb="popover"] > div {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stDownloadButton"] button {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border: 1px solid {amber_dark} !important;
            border-radius: 9px !important;
            font-weight: 600 !important;
            padding: 6px 16px !important;
            margin-top: 10px !important;
        }}
        [data-testid="stDownloadButton"] button:hover {{
            background-color: {amber_dark} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stDownloadButton"] button p,
        [data-testid="stDownloadButton"] button span {{
            color: #FFFFFF !important;
        }}

        .js-plotly-plot .legendtext,
        .js-plotly-plot .gtitle,
        .js-plotly-plot .xtitle,
        .js-plotly-plot .ytitle {{
            fill: {cocoa_text} !important;
            color: {cocoa_text} !important;
        }}

        .formula-box {{
            background: {cream_pill};
            border-left: 4px solid {amber_primary};
            border-top: 1px solid {border_cream};
            border-right: 1px solid {border_cream};
            border-bottom: 1px solid {border_cream};
            border-radius: 10px;
            padding: 14px 16px;
            margin-top: 14px;
            font-size: 13px;
            color: {cocoa_text} !important;
        }}
        .formula-code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            background: {cream_card};
            color: {amber_dark} !important;
            border: 1px solid {border_cream};
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12.5px;
            display: inline-block;
            margin: 6px 0;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return {
        "cream_card": cream_card,
        "cream_pill": cream_pill,
        "amber_primary": amber_primary,
        "amber_dark": amber_dark,
        "cocoa_text": cocoa_text,
        "cocoa_muted": cocoa_muted,
        "border_cream": border_cream,
    }


@st.cache_data
def load_and_clean_excel(file_source) -> pd.DataFrame:
    xls = pd.ExcelFile(file_source)
    df_raw = pd.read_excel(xls, sheet_name=xls.sheet_names[0])

    rows = []
    current_year = None

    for _, r in df_raw.iterrows():
        mo_num = None
        mo_str = None
        yr_val = None
        num_candidates = []

        for v in r.tolist():
            if pd.isna(v):
                continue

            if isinstance(v, (pd.Timestamp,)):
                mo_num = v.month
                mo_str = MONTHS_ID[mo_num - 1]
                yr_val = v.year
                continue

            s = str(v).strip()
            low = s.lower()

            for m_name, m_idx in MONTHS_MAP.items():
                if re.search(rf"\b{m_name}\b", low):
                    mo_num = m_idx
                    mo_str = MONTHS_ID[m_idx - 1]

            yr_match = re.search(r"\b(20\d{2})(?:\.0+)?\b", s)
            if yr_match and not re.search(r"[a-zA-Z]", s.replace(yr_match.group(0), "").strip()) and len(s) <= 8:
                yr_val = int(yr_match.group(1))
            elif yr_match and mo_num is not None:
                yr_val = int(yr_match.group(1))

            try:
                if isinstance(v, (int, float)):
                    val = float(v)
                elif re.match(r"^\d{1,3}([.,]\d{3})+$", s):
                    val = float(re.sub(r"[.,]", "", s))
                else:
                    clean_s = re.sub(r"[^\d.,-]", "", s).replace(",", ".")
                    val = float(clean_s) if clean_s not in ("", ".", "-") else None

                if val is not None and val > 0:
                    num_candidates.append(val)
            except ValueError:
                pass

        if yr_val is not None:
            current_year = yr_val

        price_candidates = []
        for idx_c, c in enumerate(num_candidates):
            if current_year is not None and float(c) == float(current_year):
                continue
            if mo_num is not None and idx_c == 0 and len(num_candidates) >= 2 and 1 <= c <= 200:
                continue
            price_candidates.append(c)

        if mo_num is not None and current_year is not None and price_candidates:
            pr = price_candidates[-1]
            if pr >= 1000:
                pr = pr / 1000.0

            rows.append({
                "ds": pd.Timestamp(year=current_year, month=mo_num, day=1),
                "Tahun": current_year,
                "Bulan": mo_str,
                "Periode": f"{mo_str} {current_year}",
                "y": pr,
            })

    if not rows:
        raise ValueError("Tidak ada baris data (Bulan/Tahun dan Harga) yang berhasil terbaca.")

    df_clean = pd.DataFrame(rows).sort_values("ds").reset_index(drop=True)
    df_clean["t"] = np.arange(1, len(df_clean) + 1)
    return df_clean


def fit_excel_fourier_ols(df: pd.DataFrame, periods: int):
    n = len(df)
    x1 = df["t"].values.astype(float)
    x2 = np.sin(2 * np.pi * x1 / 12) + np.cos(2 * np.pi * x1 / 12)
    y = df["y"].values.astype(float)

    sx1_2 = np.sum(x1**2) - (np.sum(x1) ** 2) / n
    sx2_2 = np.sum(x2**2) - (np.sum(x2) ** 2) / n
    sx1x2 = np.sum(x1 * x2) - (np.sum(x1) * np.sum(x2)) / n
    sx1y = np.sum(x1 * y) - (np.sum(x1) * np.sum(y)) / n
    sx2y = np.sum(x2 * y) - (np.sum(x2) * np.sum(y)) / n

    denom = sx1_2 * sx2_2 - sx1x2**2
    b1 = (sx2_2 * sx1y - sx1x2 * sx2y) / denom
    b2 = (sx1_2 * sx2y - sx1x2 * sx1y) / denom
    a = (np.sum(y) - b1 * np.sum(x1) - b2 * np.sum(x2)) / n

    t_all = np.arange(1, n + periods + 1, dtype=float)
    x2_all = np.sin(2 * np.pi * t_all / 12) + np.cos(2 * np.pi * t_all / 12)
    yhat_all = a + b1 * t_all + b2 * x2_all

    return {
        "a": a,
        "b1": b1,
        "b2": b2,
        "yhat_hist": yhat_all[:n],
        "yhat_future": yhat_all[n:],
    }


@st.cache_data
def run_prophet_forecast(
    df: pd.DataFrame,
    periods: int,
    changepoint_prior_scale: float,
    seasonality_mode: str,
    fourier_order: int,
):
    model = Prophet(
        yearly_seasonality=fourier_order,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_mode=seasonality_mode,
    )
    model.fit(df[["ds", "y"]])

    future = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)
    return forecast


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    err = y_true - y_pred
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / y_true) * 100)
    ss_res = np.sum(err**2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - (ss_res / ss_tot))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


pal = inject_egg_palette_css()

st.sidebar.markdown("### 🎛️ Control Panel")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Sumber Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset Excel (.xlsx)",
    type=["xlsx"],
    help="Kosongkan untuk memakai file default 'Data Harga Telur Di Blitar 2018-2025.xlsx'",
)

try:
    if uploaded_file is not None:
        df = load_and_clean_excel(uploaded_file)
    else:
        df = load_and_clean_excel("Data Harga Telur Di Blitar 2018-2025.xlsx")
except Exception as e:
    st.error(f"Gagal membaca file Excel: {e}")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Hyperparameter Prophet")
horizon = st.sidebar.slider("Horizon Peramalan (Bulan)", min_value=6, max_value=24, value=12, step=1)
changepoint_scale = st.sidebar.slider(
    "Changepoint Prior Scale",
    min_value=0.01,
    max_value=0.50,
    value=0.05,
    step=0.01,
)
fourier_order = st.sidebar.slider(
    "Orde Fourier Tahunan",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
)
seasonality_mode = st.sidebar.selectbox(
    "Seasonality Mode",
    options=["additive", "multiplicative"],
    index=0,
)
show_excel_line = st.sidebar.checkbox("Overlay Garis Regresi Excel", value=True)

forecast_df = run_prophet_forecast(df, horizon, changepoint_scale, seasonality_mode, fourier_order)
excel_res = fit_excel_fourier_ols(df, horizon)

n_hist = len(df)
hist_pred_prophet = forecast_df["yhat"].iloc[:n_hist].values
fut_forecast_df = forecast_df.iloc[n_hist:].copy().reset_index(drop=True)

metrics_prophet = calc_metrics(df["y"].values, hist_pred_prophet)
metrics_excel = calc_metrics(df["y"].values, excel_res["yhat_hist"])

st.markdown(
    f"""
    <div class="egg-header">
        <div class="egg-brand-row">
            <div class="egg-logo-box">🥚</div>
            <div>
                <h1 class="egg-title">EggForecast Analytics — Kota Blitar</h1>
                <p class="egg-subtitle">Dashboard Peramalan Harga Telur • Metode Facebook/Meta Prophet vs Regresi Fourier Excel ({n_hist} Observasi Bulanan)</p>
            </div>
        </div>
        <div class="egg-badge-pill">Mode: {seasonality_mode.capitalize()} • Horizon {horizon} Bln</div>
    </div>
    """,
    unsafe_allow_html=True,
)

mean_val = df["y"].mean()
min_val = df["y"].min()
max_val = df["y"].max()

last_val = df["y"].iloc[-1]
prev_val = df["y"].iloc[-2]
diff_prev = last_val - prev_val
prev_arrow = "▲" if diff_prev >= 0 else "▼"

end_fc = fut_forecast_df["yhat"].iloc[-1]
end_date_str = f"{MONTHS_ID[fut_forecast_df['ds'].iloc[-1].month - 1]} {fut_forecast_df['ds'].iloc[-1].year}"
diff_fc = end_fc - last_val
fc_arrow = "▲" if diff_fc >= 0 else "▼"

mape_p = metrics_prophet["MAPE"]
mape_e = metrics_excel["MAPE"]
mape_diff = mape_e - mape_p

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Rata-Rata Historis</span>
                <span>🥚</span>
            </div>
            <div class="kpi-value">Rp {mean_val:.2f} rb</div>
            <div class="kpi-footer">
                <span class="badge-cocoa">Min {min_val:.2f} • Max {max_val:.2f}</span>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Aktual Terakhir ({df['Periode'].iloc[-1]})</span>
                <span>🏷️</span>
            </div>
            <div class="kpi-value">Rp {last_val:.2f} rb</div>
            <div class="kpi-footer">
                <span class="badge-amber">{prev_arrow} {diff_prev:+.2f} rb</span>
                <span>vs bulan lalu</span>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Proyeksi ({end_date_str})</span>
                <span>🔮</span>
            </div>
            <div class="kpi-value">Rp {end_fc:.2f} rb</div>
            <div class="kpi-footer">
                <span class="badge-amber">{fc_arrow} {diff_fc:+.2f} rb</span>
                <span>vs {df['Periode'].iloc[-1]}</span>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Akurasi MAPE (Prophet)</span>
                <span>🎯</span>
            </div>
            <div class="kpi-value">{mape_p:.2f}%</div>
            <div class="kpi-footer">
                <span class="badge-amber">Selisih {mape_diff:+.2f} pts</span>
                <span>vs Excel ({mape_e:.2f}%)</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Grafik Peramalan",
    "Komponen Model",
    "Tabel & Export Data",
    "Perbandingan Model",
])

with tab1:
    st.markdown(
        f"""
        <div class="panel-header-box">
            <div class="panel-title">Grafik Peramalan Harga Telur ({horizon} Bulan ke Depan)</div>
            <div class="panel-desc">Harga aktual (cokelat cangkang), prediksi Prophet (amber/kuning telur), interval kepercayaan, dan regresi Excel (putus-putus).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
        y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(200, 122, 20, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="Interval Kepercayaan (80%)",
    ))

    fig.add_trace(go.Scatter(
        x=df["ds"],
        y=df["y"],
        mode="lines+markers",
        name="Harga Aktual",
        line=dict(color=pal["cocoa_text"], width=2.2),
        marker=dict(size=5, color=pal["cocoa_text"]),
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df["ds"],
        y=forecast_df["yhat"],
        mode="lines",
        name="Prophet (yhat)",
        line=dict(color=pal["amber_primary"], width=2.6),
    ))

    if show_excel_line:
        all_excel_yhat = np.concatenate([excel_res["yhat_hist"], excel_res["yhat_future"]])
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=all_excel_yhat,
            mode="lines",
            name="Excel (1-Fourier)",
            line=dict(color=pal["cocoa_muted"], width=2, dash="dash"),
        ))

    cutoff_date = df["ds"].iloc[-1]
    fig.add_vline(x=cutoff_date, line_width=1.5, line_dash="dot", line_color=pal["amber_dark"])

    fig.update_layout(
        paper_bgcolor=pal["cream_card"],
        plot_bgcolor=pal["cream_card"],
        font=dict(color=pal["cocoa_text"], size=12),
        height=460,
        xaxis=dict(title="Periode", gridcolor=pal["border_cream"], linecolor=pal["border_cream"]),
        yaxis=dict(title="Harga (Ribu Rp / Kg)", gridcolor=pal["border_cream"], linecolor=pal["border_cream"]),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=pal["cocoa_text"], size=12),
            bgcolor=pal["cream_card"],
        ),
        margin=dict(l=15, r=15, t=40, b=15),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown(
        """
        <div class="panel-header-box">
            <div class="panel-title">Dekomposisi Komponen Waktu Prophet</div>
            <div class="panel-desc">Pemisahan tren jangka panjang (cokelat cangkang) dan pola musiman tahunan (amber/kuning telur).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_comp = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Komponen Tren g(t)", "Komponen Musiman Tahunan s(t)"),
        vertical_spacing=0.14,
    )

    fig_comp.add_trace(
        go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["trend"],
            mode="lines",
            name="Trend g(t)",
            line=dict(color=pal["cocoa_text"], width=2.5),
        ),
        row=1,
        col=1,
    )

    fig_comp.add_trace(
        go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yearly"],
            mode="lines",
            name="Yearly Seasonality s(t)",
            line=dict(color=pal["amber_primary"], width=2.2),
        ),
        row=2,
        col=1,
    )

    fig_comp.update_layout(
        paper_bgcolor=pal["cream_card"],
        plot_bgcolor=pal["cream_card"],
        font=dict(color=pal["cocoa_text"], size=12),
        height=520,
        showlegend=False,
        margin=dict(l=15, r=15, t=45, b=15),
    )
    fig_comp.update_xaxes(gridcolor=pal["border_cream"], linecolor=pal["border_cream"])
    fig_comp.update_yaxes(gridcolor=pal["border_cream"], linecolor=pal["border_cream"])
    st.plotly_chart(fig_comp, use_container_width=True)

with tab3:
    st.markdown(
        f"""
        <div class="panel-header-box">
            <div class="panel-title">Tabel Proyeksi {horizon} Bulan ke Depan</div>
            <div class="panel-desc">Rincian nilai prediksi Prophet, interval kepercayaan, komponen tren/musiman, serta pembanding Excel.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    table_out = pd.DataFrame({
        "No (t)": np.arange(n_hist + 1, n_hist + horizon + 1),
        "Periode": [f"{MONTHS_ID[d.month - 1]} {d.year}" for d in fut_forecast_df["ds"]],
        "Prophet (yhat)": fut_forecast_df["yhat"].round(3),
        "Lower (80%)": fut_forecast_df["yhat_lower"].round(3),
        "Upper (80%)": fut_forecast_df["yhat_upper"].round(3),
        "Trend": fut_forecast_df["trend"].round(3),
        "Musiman": fut_forecast_df["yearly"].round(3),
        "Excel (1-Fourier)": excel_res["yhat_future"].round(3),
    })

    st.dataframe(table_out, use_container_width=True, hide_index=True)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table_out.to_excel(writer, index=False, sheet_name="Hasil_Forecast_Prophet")
    st.download_button(
        label="📥 Export ke Excel (.xlsx)",
        data=buffer.getvalue(),
        file_name="Hasil_Peramalan_Prophet_Telur_Blitar.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab4:
    st.markdown(
        """
        <div class="panel-header-box">
            <div class="panel-title">Evaluasi Akurasi Model: Prophet vs Regresi Fourier Excel</div>
            <div class="panel-desc">Perbandingan metrik kesalahan dan kecocokan model pada data historis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame({
        "Metrik Evaluasi": [
            "MSE (Mean Squared Error)",
            "RMSE (Root Mean Squared Error)",
            "MAE (Mean Absolute Error)",
            "MAPE (Mean Absolute Percentage Error)",
            "Koefisien Determinasi (R²)",
        ],
        "Facebook Prophet (Python)": [
            f"{metrics_prophet['MSE']:.3f}",
            f"{metrics_prophet['RMSE']:.3f}",
            f"{metrics_prophet['MAE']:.3f}",
            f"{metrics_prophet['MAPE']:.2f}%",
            f"{metrics_prophet['R2']:.3f}",
        ],
        "Regresi Fourier Manual (Excel)": [
            f"{metrics_excel['MSE']:.3f}",
            f"{metrics_excel['RMSE']:.3f}",
            f"{metrics_excel['MAE']:.3f}",
            f"{metrics_excel['MAPE']:.2f}%",
            f"{metrics_excel['R2']:.3f}",
        ],
    })

    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown(
        f"""
        <div class="formula-box">
            <strong>Persamaan Regresi Fourier Manual (Excel):</strong><br/>
            <span class="formula-code">Ŷ = {excel_res['a']:.4f} + ({excel_res['b1']:.4f} × X1) + ({excel_res['b2']:.4f} × X2)</span><br/>
            <span>Prophet mencatat <strong>MAPE {metrics_prophet['MAPE']:.2f}%</strong> dibandingkan pendekatan manual 1-Fourier di Excel sebesar <strong>{metrics_excel['MAPE']:.2f}%</strong> karena Prophet menyesuaikan titik perubahan tren (<em>changepoints</em>) dan harmoni gelombang musiman yang lebih fleksibel.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )