"""
Phishing URL Risk Analytics — Modern Scanner-First Executive Dashboard
Dark / Light Theme Engine · Live URL Scanner · Batch CSV · Bayesian SOC Lab (LR+/LR−)

Author: Andersson C. (@thelimmp)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

# ------------------------------------------------------------------------------
# CONFIGURACION DE PAGINA Y RUTAS PORTABLES
# ------------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
BASE_DIR = THIS_FILE.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.analytics import (  # noqa: E402
    DEFAULT_THRESHOLD_AMBER,
    DEFAULT_THRESHOLD_RED,
    calcular_metricas_en_vivo,
    evaluar_lote_urls,
    evaluar_url_en_vivo,
    explicar_senales_url,
    load_datasets,
    load_models,
)

st.set_page_config(
    page_title="Phishing URL Risk Analytics | @thelimmp",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Accent palette (high contrast on both dark and light surfaces)
C_PRIMARY = "#3B82F6"
C_PRIMARY_STRONG = "#1D4ED8"
C_LEGIT = "#0EA5E9"
C_PHISH = "#F43F5E"
C_WARN = "#F59E0B"
C_OK = "#10B981"

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "phish_bank": {
        "label": "🚨 Phishing bancario",
        "url": "http://secure-bcp-pe.verify-account9481.xyz/login?id=221&verify=true",
        "hidden": False,
        "password": True,
        "ext_form": True,
        "popups": 0,
        "iframes": 0,
    },
    "phish_ip": {
        "label": "🚨 IP ofuscada",
        "url": "http://192.168.45.12/pay%20confirm/wallet-update-99",
        "hidden": False,
        "password": True,
        "ext_form": True,
        "popups": 1,
        "iframes": 0,
    },
    "legit_wiki": {
        "label": "✅ Wikipedia",
        "url": "https://www.wikipedia.org",
        "hidden": True,
        "password": False,
        "ext_form": False,
        "popups": 0,
        "iframes": 2,
    },
    "legit_edu": {
        "label": "✅ Portal .edu.pe",
        "url": "https://www.unap.edu.pe",
        "hidden": True,
        "password": False,
        "ext_form": False,
        "popups": 0,
        "iframes": 2,
    },
}

DEMO_BATCH_URLS = "\n".join(
    [
        "https://www.unap.edu.pe",
        "https://www.wikipedia.org",
        "http://secure-bcp-pe.verify-account9481.xyz/login?id=221&verify=true",
        "http://192.168.45.12/pay%20confirm/wallet-update-99",
        "https://github.com/thelimmp/phishing-url-analytics",
    ]
)

SHIELD_SVG = """
<svg viewBox="0 0 88 88" width="76" height="76" xmlns="http://www.w3.org/2000/svg" aria-label="Phishing Shield">
  <defs>
    <linearGradient id="shieldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#60A5FA"/>
      <stop offset="55%" stop-color="#2563EB"/>
      <stop offset="100%" stop-color="#0EA5E9"/>
    </linearGradient>
    <linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="rgba(96,165,250,0.45)"/>
      <stop offset="100%" stop-color="rgba(16,185,129,0.25)"/>
    </linearGradient>
  </defs>
  <circle cx="44" cy="44" r="40" fill="rgba(15,23,42,0.35)" stroke="url(#ringGrad)" stroke-width="1.5"/>
  <circle cx="44" cy="44" r="31" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="1" stroke-dasharray="4 4"/>
  <path d="M44 15 L66 23.5 V42.5 C66 56.5 56.2 66.8 44 72 C31.8 66.8 22 56.5 22 42.5 V23.5 Z"
        fill="url(#shieldGrad)" fill-opacity="0.22" stroke="url(#shieldGrad)" stroke-width="2.5" stroke-linejoin="round"/>
  <path d="M44 22 L59.5 28 V42 C59.5 52.2 52.4 60.2 44 64.5 C35.6 60.2 28.5 52.2 28.5 42 V28 Z"
        fill="rgba(15,23,42,0.55)" stroke="rgba(191,219,254,0.45)" stroke-width="1.2"/>
  <path d="M35.5 43.5 L41.5 49.5 L53.5 36.5" fill="none" stroke="#34D399" stroke-width="3.4"
        stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="66" cy="24" r="3" fill="#38BDF8"/>
</svg>
"""


# ------------------------------------------------------------------------------
# MOTOR DE TEMAS (MODO OSCURO / MODO CLARO)
# ------------------------------------------------------------------------------
def get_theme(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "name": "dark",
            "bg": "#0B1120",
            "surface": "#111827",
            "card": "#131C31",
            "card_alt": "#0F172A",
            "sidebar_bg": "linear-gradient(180deg, #070C18 0%, #0F172A 100%)",
            "border": "#24324B",
            "text": "#F1F5F9",
            "text_sec": "#CBD5E1",
            "muted": "#94A3B8",
            "input_bg": "#0F172A",
            "input_border": "#334155",
            "tab_bar": "#0F172A",
            "tab_active": "#1E293B",
            "tab_active_text": "#60A5FA",
            "btn_bg": "#1E293B",
            "btn_border": "#334155",
            "btn_hover": "#27354D",
            "hero_bg": "linear-gradient(125deg, #0B1530 0%, #172554 52%, #1D4ED8 100%)",
            "hero_border": "#2A437A",
            "pill_bg": "rgba(59,130,246,0.16)",
            "pill_text": "#93C5FD",
            "pill_border": "rgba(96,165,250,0.35)",
            "zone_red_bg": "rgba(244,63,94,0.12)",
            "zone_red_bd": "rgba(244,63,94,0.38)",
            "zone_red_tx": "#FDA4AF",
            "zone_amber_bg": "rgba(245,158,11,0.12)",
            "zone_amber_bd": "rgba(245,158,11,0.38)",
            "zone_amber_tx": "#FCD34D",
            "zone_green_bg": "rgba(16,185,129,0.12)",
            "zone_green_bd": "rgba(16,185,129,0.38)",
            "zone_green_tx": "#6EE7B7",
            "risk_bg": "rgba(244,63,94,0.08)",
            "risk_bd": "rgba(244,63,94,0.28)",
            "safe_bg": "rgba(16,185,129,0.08)",
            "safe_bd": "rgba(16,185,129,0.28)",
            "plotly_template": "plotly_dark",
            "plot_bg": "rgba(19,28,49,0.55)",
            "grid": "#24324B",
            "shadow": "0 8px 24px rgba(0,0,0,0.35)",
            "popover_bg": "#111827",
            "gauge_bg": "rgba(15,23,42,0.7)",
            "gauge_steps_green": "rgba(16,185,129,0.24)",
            "gauge_steps_amber": "rgba(245,158,11,0.24)",
            "gauge_steps_red": "rgba(244,63,94,0.26)",
        }
    return {
        "name": "light",
        "bg": "#F4F7FB",
        "surface": "#FFFFFF",
        "card": "#FFFFFF",
        "card_alt": "#F8FAFC",
        "sidebar_bg": "linear-gradient(180deg, #0F172A 0%, #1E293B 100%)",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "text_sec": "#334155",
        "muted": "#64748B",
        "input_bg": "#FFFFFF",
        "input_border": "#CBD5E1",
        "tab_bar": "#E2E8F0",
        "tab_active": "#FFFFFF",
        "tab_active_text": "#1D4ED8",
        "btn_bg": "#FFFFFF",
        "btn_border": "#CBD5E1",
        "btn_hover": "#F1F5F9",
        "hero_bg": "linear-gradient(125deg, #0F172A 0%, #1E3A8A 56%, #2563EB 100%)",
        "hero_border": "#1E40AF",
        "pill_bg": "#EFF6FF",
        "pill_text": "#1D4ED8",
        "pill_border": "#BFDBFE",
        "zone_red_bg": "#FFF1F2",
        "zone_red_bd": "#FECDD3",
        "zone_red_tx": "#9F1239",
        "zone_amber_bg": "#FFFBEB",
        "zone_amber_bd": "#FDE68A",
        "zone_amber_tx": "#92400E",
        "zone_green_bg": "#ECFDF5",
        "zone_green_bd": "#A7F3D0",
        "zone_green_tx": "#065F46",
        "risk_bg": "#FFF1F2",
        "risk_bd": "#FECDD3",
        "safe_bg": "#ECFDF5",
        "safe_bd": "#A7F3D0",
        "plotly_template": "plotly_white",
        "plot_bg": "rgba(255,255,255,0.92)",
        "grid": "#E2E8F0",
        "shadow": "0 4px 16px rgba(15,23,42,0.06)",
        "popover_bg": "#FFFFFF",
        "gauge_bg": "#FFFFFF",
        "gauge_steps_green": "#DCFCE7",
        "gauge_steps_amber": "#FEF3C7",
        "gauge_steps_red": "#FFE4E6",
    }


def make_plotly_layout(theme: dict[str, str], **extra: Any) -> dict[str, Any]:
    layout: dict[str, Any] = dict(
        template=theme["plotly_template"],
        font=dict(family="Segoe UI, Inter, sans-serif", color=theme["text"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=theme["plot_bg"],
        margin=dict(l=20, r=20, t=48, b=24),
        xaxis=dict(gridcolor=theme["grid"], zerolinecolor=theme["grid"]),
        yaxis=dict(gridcolor=theme["grid"], zerolinecolor=theme["grid"]),
    )
    layout.update(extra)
    return layout


def inyectar_css(t: dict[str, str]) -> None:
    st.markdown(
        f"""
        <style>
        /* Base app & header */
        .stApp {{
            background-color: {t['bg']};
            color: {t['text']};
        }}
        header[data-testid="stHeader"] {{
            background-color: {t['bg']};
        }}
        .block-container {{
            padding-top: 3.1rem !important;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stCaptionContainer"] p {{
            color: {t['text']};
        }}
        .stApp [data-testid="stCaptionContainer"] p {{
            color: {t['muted']};
        }}

        /* Sidebar always sleek dark slate for strong visual anchor */
        section[data-testid="stSidebar"] {{
            background: {t['sidebar_bg']};
            border-right: 1px solid #1E293B;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: #F1F5F9 !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(148, 163, 184, 0.22);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.42rem 0.65rem;
            border-radius: 10px;
            transition: background 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(59, 130, 246, 0.14);
        }}

        /* Inputs, Textarea, Selectbox, NumberInput */
        .stApp .stTextInput input,
        .stApp .stTextArea textarea,
        .stApp .stNumberInput input {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 10px !important;
        }}
        .stApp .stTextInput input:focus,
        .stApp .stTextArea textarea:focus {{
            border-color: {C_PRIMARY} !important;
            box-shadow: 0 0 0 2px rgba(59,130,246,0.22) !important;
        }}
        .stApp div[data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 10px !important;
            color: {t['text']} !important;
        }}
        .stApp div[data-baseweb="select"] span,
        .stApp div[data-baseweb="select"] input,
        .stApp div[data-baseweb="select"] svg {{
            color: {t['text']} !important;
            fill: {t['text']} !important;
        }}
        .stApp span[data-baseweb="tag"] {{
            background-color: {C_PRIMARY_STRONG} !important;
            border-radius: 6px !important;
        }}
        .stApp span[data-baseweb="tag"] span,
        .stApp span[data-baseweb="tag"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul[role="listbox"] {{
            background-color: {t['popover_bg']} !important;
            border: 1px solid {t['border']} !important;
        }}
        div[data-baseweb="popover"] ul[role="listbox"] li,
        div[data-baseweb="popover"] ul[role="listbox"] li * {{
            color: {t['text']} !important;
        }}

        /* File uploader & expander */
        .stApp [data-testid="stFileUploader"] section {{
            background-color: {t['card']} !important;
            border: 1px dashed {t['input_border']} !important;
            border-radius: 12px !important;
        }}
        .stApp [data-testid="stFileUploader"] section * {{
            color: {t['text_sec']} !important;
        }}
        .stApp [data-testid="stExpander"] {{
            background-color: {t['card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}
        .stApp [data-testid="stExpander"] summary,
        .stApp [data-testid="stExpander"] summary span,
        .stApp [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
        }}

        /* Buttons */
        .stApp .stButton > button,
        .stApp .stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        .stApp .stButton > button[kind="secondary"] {{
            background-color: {t['btn_bg']};
            color: {t['text']};
            border: 1px solid {t['btn_border']};
        }}
        .stApp .stButton > button[kind="secondary"]:hover {{
            background-color: {t['btn_hover']};
            border-color: {C_PRIMARY};
        }}
        .stApp .stButton > button[kind="primary"],
        .stApp .stDownloadButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            color: #FFFFFF !important;
            border: 1px solid #3B82F6;
        }}
        .stApp .stButton > button[kind="primary"] p,
        .stApp .stDownloadButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}

        /* Tabs */
        .stApp .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: {t['tab_bar']};
            border: 1px solid {t['border']};
            padding: 5px;
            border-radius: 12px;
        }}
        .stApp .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 8px 18px;
            font-weight: 600;
            color: {t['text_sec']};
        }}
        .stApp .stTabs [aria-selected="true"] {{
            background: {t['tab_active']} !important;
            color: {t['tab_active_text']} !important;
            box-shadow: 0 2px 6px rgba(0,0,0,0.12);
        }}
        .stApp .stTabs [aria-selected="true"] p {{
            color: {t['tab_active_text']} !important;
        }}

        /* Code blocks */
        .stApp [data-testid="stCodeBlock"] {{
            border: 1px solid {t['border']};
            border-radius: 12px;
        }}

        /* Hero banner */
        .hero-banner {{
            background: {t['hero_bg']};
            border: 1px solid {t['hero_border']};
            border-radius: 18px;
            padding: 1.35rem 1.75rem;
            color: #FFFFFF;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28);
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.4rem;
        }}
        .hero-left {{ flex: 1; }}
        .hero-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            padding: 0.22rem 0.72rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
            color: #DBEAFE;
        }}
        .hero-title {{
            font-size: 1.62rem;
            font-weight: 800;
            line-height: 1.22;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF !important;
        }}
        .hero-sub {{
            font-size: 0.92rem;
            color: #CBD5E1 !important;
            margin: 0 0 0.65rem 0;
            line-height: 1.45;
        }}
        .hero-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .hero-pill {{
            font-size: 0.74rem;
            font-weight: 600;
            color: #E0F2FE !important;
            background: rgba(15, 23, 42, 0.35);
            border: 1px solid rgba(191, 219, 254, 0.32);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
        }}
        .hero-shield {{
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}

        /* 3-Step Guide Strip */
        .step-card {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            box-shadow: {t['shadow']};
            height: 100%;
            display: flex;
            gap: 0.75rem;
            align-items: flex-start;
        }}
        .step-num {{
            width: 30px;
            height: 30px;
            border-radius: 10px;
            background: linear-gradient(135deg, #2563EB, #0EA5E9);
            color: #FFFFFF !important;
            font-weight: 800;
            font-size: 0.88rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .step-title {{
            font-size: 0.94rem;
            font-weight: 700;
            color: {t['text']};
            margin-bottom: 0.15rem;
        }}
        .step-desc {{
            font-size: 0.82rem;
            color: {t['muted']};
            line-height: 1.4;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {t['card']};
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: {t['shadow']};
            border: 1px solid {t['border']};
            border-top: 4px solid var(--accent, {C_PRIMARY});
            transition: transform 0.15s ease;
            height: 100%;
        }}
        .kpi-card:hover {{ transform: translateY(-2px); }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            color: {t['muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.28rem;
        }}
        .kpi-value {{
            font-size: 1.66rem;
            font-weight: 800;
            color: {t['text']};
            line-height: 1.15;
            margin-bottom: 0.22rem;
        }}
        .kpi-delta {{
            font-size: 0.79rem;
            font-weight: 600;
            color: var(--accent, {C_PRIMARY});
        }}

        /* Content & Zone cards */
        .panel-card {{
            background: {t['card']};
            border-radius: 14px;
            padding: 1.1rem 1.3rem;
            box-shadow: {t['shadow']};
            border: 1px solid {t['border']};
            margin-bottom: 1rem;
        }}
        .section-pill {{
            display: inline-block;
            background: {t['pill_bg']};
            color: {t['pill_text']};
            border: 1px solid {t['pill_border']};
            padding: 0.2rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }}
        .zone-card {{
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: {t['shadow']};
        }}
        .zone-red {{
            background: {t['zone_red_bg']};
            border: 1px solid {t['zone_red_bd']};
            border-left: 5px solid {C_PHISH};
        }}
        .zone-amber {{
            background: {t['zone_amber_bg']};
            border: 1px solid {t['zone_amber_bd']};
            border-left: 5px solid {C_WARN};
        }}
        .zone-green {{
            background: {t['zone_green_bg']};
            border: 1px solid {t['zone_green_bd']};
            border-left: 5px solid {C_OK};
        }}
        .zone-title {{
            font-size: 1.08rem;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }}
        .zone-red .zone-title {{ color: {t['zone_red_tx']}; }}
        .zone-amber .zone-title {{ color: {t['zone_amber_tx']}; }}
        .zone-green .zone-title {{ color: {t['zone_green_tx']}; }}
        .zone-body {{
            font-size: 0.89rem;
            color: {t['text_sec']};
            line-height: 1.5;
            margin: 0;
        }}

        /* Signal explanation cards */
        .signal-box {{
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
        }}
        .signal-risk {{
            background: {t['risk_bg']};
            border: 1px solid {t['risk_bd']};
        }}
        .signal-safe {{
            background: {t['safe_bg']};
            border: 1px solid {t['safe_bd']};
        }}
        .signal-head {{
            font-size: 0.92rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }}
        .signal-risk .signal-head {{ color: {t['zone_red_tx']}; }}
        .signal-safe .signal-head {{ color: {t['zone_green_tx']}; }}
        .signal-list {{
            margin: 0;
            padding-left: 1.1rem;
            font-size: 0.86rem;
            color: {t['text_sec']};
            line-height: 1.55;
        }}
        .signal-empty {{
            font-size: 0.85rem;
            color: {t['muted']};
            font-style: italic;
            margin: 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str, accent: str = C_PRIMARY) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent:{accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(
    titulo: str,
    subtitulo: str,
    badge: str = "PHISHING URL ANALYTICS • ML & BAYESIAN SOC",
    pills: list[str] | None = None,
) -> None:
    pills_html = ""
    if pills:
        items = "".join(f'<span class="hero-pill">{p}</span>' for p in pills)
        pills_html = f'<div class="hero-pills">{items}</div>'
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-badge">{badge}</div>
                <div class="hero-title">{titulo}</div>
                <p class="hero-sub">{subtitulo}</p>
                {pills_html}
            </div>
            <div class="hero-shield">{SHIELD_SVG}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# CARGA CACHEADA DE DATOS Y MODELOS
# ------------------------------------------------------------------------------
@st.cache_data
def cargar_datos():
    return load_datasets(BASE_DIR)


@st.cache_resource
def cargar_modelos():
    return load_models(BASE_DIR)


# ------------------------------------------------------------------------------
# CALLBACKS DE ESTADO (EVITAN CONFLICTOS AL ACTUALIZAR WIDGETS)
# ------------------------------------------------------------------------------
def aplicar_preset_scanner(preset_key: str) -> None:
    p = DEMO_PRESETS[preset_key]
    st.session_state["scan_url"] = p["url"]
    st.session_state["scan_hidden"] = p["hidden"]
    st.session_state["scan_password"] = p["password"]
    st.session_state["scan_ext_form"] = p["ext_form"]
    st.session_state["scan_popups"] = p["popups"]
    st.session_state["scan_iframes"] = p["iframes"]


def aplicar_umbral_soc(valor: float) -> None:
    st.session_state["umbral_soc"] = valor


def inicializar_estado() -> None:
    if "scan_url" not in st.session_state:
        aplicar_preset_scanner("phish_bank")
    if "umbral_soc" not in st.session_state:
        st.session_state["umbral_soc"] = DEFAULT_THRESHOLD_AMBER


# ------------------------------------------------------------------------------
# INICIO DE LA APLICACION
# ------------------------------------------------------------------------------
inicializar_estado()

st.sidebar.markdown("## 🛡️ Phishing Analytics")
st.sidebar.caption("Escáner ML • Política SOC • Bayesiano")

dark_mode = st.sidebar.toggle("🌙 Modo oscuro", value=True, key="dark_mode_toggle")
theme = get_theme(dark_mode)
inyectar_css(theme)

st.sidebar.markdown("---")

seccion = st.sidebar.radio(
    "Navegación",
    [
        "🔎 1. Escáner de URLs",
        "📦 2. Escáner por Lote (Batch / CSV)",
        "🎚️ 3. Laboratorio SOC y Modelos",
        "📊 4. Explorador de Datos (EDA · OLS · Clúster)",
        "🛡️ 5. Política SOC y Guía Técnica",
    ],
)

try:
    (
        df,
        df_test,
        df_umbrales,
        df_centroides,
        df_importancia,
        metricas_json,
        regresion_json,
    ) = cargar_datos()
    clf_bundle, cl_bundle = cargar_modelos()
except FileNotFoundError as exc:
    st.error(
        f"Faltan archivos procesados para iniciar el dashboard: {exc}. "
        "Verifique la integridad de `01_datos/` y `03_modelos/`."
    )
    st.stop()

modo_txt = "Oscuro" if dark_mode else "Claro"
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div style="background:rgba(255,255,255,0.06); border:1px solid rgba(148,163,184,0.22);
                border-radius:12px; padding:0.78rem 0.9rem; font-size:0.79rem; line-height:1.55; color:#E2E8F0;">
        <b>Modelo:</b> Random Forest (AUC 0.9887)<br/>
        <b>Dataset:</b> UCI PhiUSIIL ID 967 (10k)<br/>
        <b>Tema activo:</b> {modo_txt}<br/>
        <hr style="margin:0.45rem 0; border-color:rgba(148,163,184,0.2);"/>
        <b>Andersson C.</b><br/>
        GitHub: <b>@thelimmp</b>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# VISTA 1 (PRINCIPAL): ESCANER INTERACTIVO DE URLS
# ==============================================================================
if seccion == "🔎 1. Escáner de URLs":
    render_banner(
        "Escáner Inteligente de URLs Phishing",
        "Pega cualquier enlace y descubre al instante su probabilidad de riesgo, la zona operativa SOC "
        "recomendada y las señales exactas que explican el resultado.",
        badge="DETECCIÓN EN TIEMPO REAL • MODELO RANDOM FOREST + K-MEDIAS",
        pills=["ROC-AUC 0.9887", "Política SOC 3 Zonas", "19 señales sin data leakage", "10,000 URLs UCI"],
    )

    # Guía visual de 3 pasos ("¿Cómo funciona?")
    s1, s2, s3 = st.columns(3)
    for col_s, num, tit, desc in [
        (s1, "1", "Ingresa o elige una URL", "Pega un enlace sospechoso o prueba uno de los escenarios de ejemplo con un clic."),
        (s2, "2", "Análisis de 19 señales", "Se evalúan longitud, subdominios, dígitos, ofuscación, reputación TLD y estructura."),
        (s3, "3", "Veredicto SOC claro", "Obtienes el puntaje de riesgo, la acción (Permitir / Alerta / Bloqueo) y el porqué."),
    ]:
        with col_s:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div>
                        <div class="step-title">{tit}</div>
                        <div class="step-desc">{desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Presets de 1 clic
    st.markdown("**Prueba rápida (un clic):**")
    pr1, pr2, pr3, pr4 = st.columns(4)
    for col_p, key_p in zip((pr1, pr2, pr3, pr4), ("phish_bank", "phish_ip", "legit_wiki", "legit_edu")):
        col_p.button(
            DEMO_PRESETS[key_p]["label"],
            key=f"btn_preset_{key_p}",
            on_click=aplicar_preset_scanner,
            args=(key_p,),
            width="stretch",
        )

    col_url, col_thr = st.columns([2.2, 1.0])
    with col_url:
        url_in = st.text_input(
            "Dirección URL a analizar:",
            key="scan_url",
            placeholder="https://ejemplo.com/login",
        )
    with col_thr:
        umbral_sim = st.slider(
            "Sensibilidad (umbral de alerta SOC):",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_THRESHOLD_AMBER,
            step=0.05,
            key="thr_scan_live",
            help="A partir de este porcentaje la URL pasa de Zona Verde a Zona Ámbar.",
        )

    with st.expander("⚙️ Señales HTML de la página (avanzado / opcional)", expanded=False):
        st.caption(
            "Por defecto no inspeccionamos el HTML en vivo de sitios externos. Puedes ajustar estas banderas "
            "para simular lo que encontraría un crawler o proxy corporativo."
        )
        h1, h2, h3, h4, h5 = st.columns(5)
        has_hidden = h1.checkbox("Campos ocultos", key="scan_hidden")
        has_pass = h2.checkbox("Campo contraseña", key="scan_password")
        has_ext_form = h3.checkbox("Formulario externo", key="scan_ext_form")
        no_popup = h4.number_input("Pop-ups", 0, 20, key="scan_popups")
        no_iframe = h5.number_input("iFrames", 0, 20, key="scan_iframes")

    if not url_in.strip():
        st.info("Escribe o pega una URL arriba para ejecutar el análisis.")
        st.stop()

    res_sim = evaluar_url_en_vivo(
        url_in,
        df,
        clf_bundle,
        cl_bundle,
        umbral_ambar=umbral_sim,
        umbral_rojo=DEFAULT_THRESHOLD_RED,
        html_signals={
            "NoOfPopup": int(no_popup),
            "NoOfiFrame": int(no_iframe),
            "HasExternalFormSubmit": int(has_ext_form),
            "HasHiddenFields": int(has_hidden),
            "HasPasswordField": int(has_pass),
        },
    )
    prob_phish = res_sim["prob_phishing"]
    row_in = res_sim["features"]
    senales = explicar_senales_url(row_in)

    # Resultado visual principal
    sim_l, sim_r = st.columns([1.0, 1.2])
    with sim_l:
        eff_red = max(DEFAULT_THRESHOLD_RED, umbral_sim)
        bar_color = C_PHISH if res_sim["zone"] == "RED" else (C_WARN if res_sim["zone"] == "AMBER" else C_OK)
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(prob_phish * 100, 2),
                number={"suffix": " %", "font": {"size": 40, "color": theme["text"]}},
                title={"text": "Probabilidad estimada de Phishing", "font": {"size": 14, "color": theme["muted"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": theme["muted"], "tickfont": {"color": theme["muted"]}},
                    "bar": {"color": bar_color, "thickness": 0.30},
                    "bgcolor": theme["gauge_bg"],
                    "borderwidth": 1,
                    "bordercolor": theme["border"],
                    "steps": [
                        {"range": [0, umbral_sim * 100], "color": theme["gauge_steps_green"]},
                        {"range": [umbral_sim * 100, eff_red * 100], "color": theme["gauge_steps_amber"]},
                        {"range": [eff_red * 100, 100], "color": theme["gauge_steps_red"]},
                    ],
                    "threshold": {
                        "line": {"color": theme["text"], "width": 3},
                        "thickness": 0.85,
                        "value": umbral_sim * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(**make_plotly_layout(theme, height=295, margin=dict(l=24, r=24, t=54, b=12)))
        st.plotly_chart(fig_gauge, width="stretch")

    with sim_r:
        icon_map = {"RED": "🚨", "AMBER": "⚠️", "GREEN": "✅"}
        st.markdown(
            f"""
            <div class="zone-card {res_sim['css_class']}" style="margin-top:0.55rem;">
                <div class="zone-title">{icon_map[res_sim['zone']]} {res_sim['zone_label']}</div>
                <p class="zone-body" style="margin-bottom:0.65rem;"><b>Acción recomendada:</b> {res_sim['action']}</p>
                <p class="zone-body" style="margin-bottom:0.55rem;"><b>Perfil estructural (K-Medias):</b> {res_sim['cluster_name']}</p>
                <p class="zone-body" style="font-size:0.83rem;">
                    <b>Resumen rápido:</b> Dominio <b>{row_in['DomainLength']}</b> car. · TLD <b>.{row_in['TLD']}</b> ·
                    Subdominios <b>{row_in['NoOfSubDomain']}</b> · Dígitos <b>{row_in['DegitRatioInURL']*100:.1f} %</b> ·
                    Especiales <b>{row_in['SpacialCharRatioInURL']*100:.1f} %</b> · Continuidad <b>{row_in['CharContinuationRate']:.2f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Desglose explicable en lenguaje simple
    st.markdown("### 🔍 ¿Por qué obtuvo este puntaje?")
    exp_r, exp_s = st.columns(2)
    with exp_r:
        if senales["riesgo"]:
            items_html = "".join(f"<li>{s}</li>" for s in senales["riesgo"])
            body_html = f'<ul class="signal-list">{items_html}</ul>'
        else:
            body_html = '<p class="signal-empty">No se detectaron señales de riesgo evidentes en esta URL.</p>'
        st.markdown(
            f"""
            <div class="signal-box signal-risk">
                <div class="signal-head">⚠️ Señales de riesgo detectadas ({len(senales['riesgo'])})</div>
                {body_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with exp_s:
        if senales["seguras"]:
            items_html = "".join(f"<li>{s}</li>" for s in senales["seguras"])
            body_html = f'<ul class="signal-list">{items_html}</ul>'
        else:
            body_html = '<p class="signal-empty">No se detectaron indicadores claros de legitimidad.</p>'
        st.markdown(
            f"""
            <div class="signal-box signal-safe">
                <div class="signal-head">✅ Señales de perfil legítimo ({len(senales['seguras'])})</div>
                {body_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    with st.expander("📋 Ver vector técnico completo enviado al Pipeline Random Forest"):
        st.dataframe(pd.DataFrame([row_in]), width="stretch", hide_index=True)


# ==============================================================================
# VISTA 2: ESCANER POR LOTE (BATCH / CSV)
# ==============================================================================
elif seccion == "📦 2. Escáner por Lote (Batch / CSV)":
    render_banner(
        "Evaluación por Lote (Múltiples URLs o CSV)",
        "Analiza decenas o cientos de enlaces en segundos bajo la política SOC de 3 zonas y descarga un reporte listo para auditoría.",
        badge="SCORING MASIVO • EXPORTACIÓN CSV",
        pills=["Hasta 1,000 URLs por corrida", "Auto-detección de columna URL", "Reporte CSV descargable"],
    )

    col_in_txt, col_in_csv = st.columns([1.35, 1.0])
    with col_in_txt:
        urls_text = st.text_area(
            "Lista de URLs (una por línea):",
            value=DEMO_BATCH_URLS,
            height=175,
            help="Las líneas en blanco se omiten automáticamente.",
        )
    with col_in_csv:
        csv_file = st.file_uploader("O sube un archivo CSV:", type=["csv"])
        csv_col_sel = None
        df_uploaded = None
        if csv_file is not None:
            try:
                df_uploaded = pd.read_csv(csv_file)
                default_idx = 0
                for i, c_name in enumerate(df_uploaded.columns):
                    if c_name.strip().lower() == "url":
                        default_idx = i
                        break
                csv_col_sel = st.selectbox(
                    "Columna con las URLs:",
                    list(df_uploaded.columns),
                    index=default_idx,
                )
                st.caption(f"Archivo cargado: **{len(df_uploaded):,}** filas.")
            except Exception as exc:
                st.error(f"No se pudo leer el archivo CSV: {exc}")

    umbral_batch = st.slider(
        "Umbral de alerta (Zona Ámbar) para el lote:",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_THRESHOLD_AMBER,
        step=0.05,
        key="thr_batch_soc",
    )

    if df_uploaded is not None and csv_col_sel is not None:
        urls_lote = df_uploaded[csv_col_sel].dropna().astype(str).tolist()
    else:
        urls_lote = [line.strip() for line in urls_text.splitlines() if line.strip()]

    if not urls_lote:
        st.info("Ingresa al menos una URL o sube un CSV con URLs para iniciar la evaluación.")
    else:
        max_batch = 1000
        if len(urls_lote) > max_batch:
            st.warning(f"Por rendimiento en navegador se evaluarán las primeras {max_batch:,} URLs (de {len(urls_lote):,}).")
            urls_lote = urls_lote[:max_batch]

        df_batch = evaluar_lote_urls(
            urls_lote,
            df,
            clf_bundle,
            cl_bundle,
            umbral_ambar=umbral_batch,
            umbral_rojo=DEFAULT_THRESHOLD_RED,
        )

        n_total = len(df_batch)
        n_red = int((df_batch["Zona SOC"] == "RED").sum())
        n_amber = int((df_batch["Zona SOC"] == "AMBER").sum())
        n_green = int((df_batch["Zona SOC"] == "GREEN").sum())

        bk1, bk2, bk3, bk4 = st.columns(4)
        with bk1:
            render_kpi("Total Evaluadas", f"{n_total:,}", f"Umbral ámbar: {umbral_batch:.2f}", C_PRIMARY)
        with bk2:
            render_kpi("Zona Roja (Bloqueo)", f"{n_red:,}", f"{n_red/n_total*100:.1f} % del lote", C_PHISH)
        with bk3:
            render_kpi("Zona Ámbar (Alerta)", f"{n_amber:,}", f"{n_amber/n_total*100:.1f} % del lote", C_WARN)
        with bk4:
            render_kpi("Zona Verde (OK)", f"{n_green:,}", f"{n_green/n_total*100:.1f} % del lote", C_OK)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        zone_summary = pd.DataFrame(
            {
                "Zona": ["GREEN (Permitido)", "AMBER (Cuarentena)", "RED (Bloqueo)"],
                "Cantidad": [n_green, n_amber, n_red],
            }
        )
        fig_bz = px.bar(
            zone_summary,
            x="Cantidad",
            y="Zona",
            orientation="h",
            text="Cantidad",
            color="Zona",
            color_discrete_map={
                "GREEN (Permitido)": C_OK,
                "AMBER (Cuarentena)": C_WARN,
                "RED (Bloqueo)": C_PHISH,
            },
            title="Distribución del Lote por Zona Operativa SOC",
        )
        fig_bz.update_traces(textposition="outside")
        fig_bz.update_layout(**make_plotly_layout(theme, height=235, showlegend=False))
        fig_bz.update_xaxes(range=[0, max(n_total, 1) * 1.18])
        st.plotly_chart(fig_bz, width="stretch")

        st.dataframe(
            df_batch.sort_values("Probabilidad (%)", ascending=False),
            width="stretch",
            hide_index=True,
            column_config={
                "Probabilidad (%)": st.column_config.ProgressColumn(
                    "Probabilidad Phishing (%)",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.2f %%",
                ),
            },
        )

        st.download_button(
            "⬇️ Descargar reporte (.csv)",
            data=df_batch.to_csv(index=False).encode("utf-8"),
            file_name="phishing_batch_report.csv",
            mime="text/csv",
            type="primary",
        )


# ==============================================================================
# VISTA 3: LABORATORIO SOC Y MODELOS (LR+/LR-, ROC, IMPORTANCIA)
# ==============================================================================
elif seccion == "🎚️ 3. Laboratorio SOC y Modelos":
    render_banner(
        "Laboratorio Bayesiano SOC y Comparativa de Modelos",
        "Ajusta el umbral de decisión en tiempo real para observar cómo cambian los falsos positivos, "
        "los falsos negativos, las razones de verosimilitud (LR+/LR−) y el riesgo post-test.",
        badge="EVALUACIÓN EN CONJUNTO DE PRUEBA (n = 2,500)",
        pills=["Random Forest vs Baseline", "LR+ = 14.03 · LR− = 0.0311", "Validación Cruzada 5-Fold"],
    )

    tab_lab, tab_comp, tab_imp = st.tabs(
        [
            "🎚️ Simulador de Umbral (LR+ / LR−)",
            "🏆 Comparativa y Curvas ROC",
            "🎯 Variables más Influyentes",
        ]
    )

    with tab_lab:
        st.markdown("**Presets de política operativa SOC:**")
        p1, p2, p3, p4 = st.columns(4)
        p1.button("🟡 Preventiva SOC (0.30)", on_click=aplicar_umbral_soc, args=(0.30,), width="stretch")
        p2.button("⭐ Óptima SOC (0.45)", type="primary", on_click=aplicar_umbral_soc, args=(0.45,), width="stretch")
        p3.button("⚖️ Estándar (0.50)", on_click=aplicar_umbral_soc, args=(0.50,), width="stretch")
        p4.button("🔴 Bloqueo Auto (0.70)", on_click=aplicar_umbral_soc, args=(0.70,), width="stretch")

        c_mod, c_sld = st.columns([1, 2.2])
        mod_map = {
            "Random Forest (Ganador)": "prob_rf",
            "Regresión Logística": "prob_lr",
            "Árbol de Decisión": "prob_dt",
        }
        mod_sel = c_mod.selectbox("Modelo a evaluar:", list(mod_map.keys()))
        umbral = c_sld.slider(
            "Ajuste fino del umbral de decisión (Threshold):",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="umbral_soc",
        )

        met = calcular_metricas_en_vivo(df_test["y_true"].values, df_test[mod_map[mod_sel]].values, umbral)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1:
            render_kpi("Sensibilidad", f"{met['Sensibilidad']*100:.1f} %", f"FN = {met['FN']} omitidos", C_PHISH)
        with m2:
            render_kpi("Especificidad", f"{met['Especificidad']*100:.1f} %", f"FP = {met['FP']} falsas", C_LEGIT)
        with m3:
            render_kpi("Precisión (VPP)", f"{met['Precision_VPP']*100:.1f} %", f"TP = {met['TP']} detectados", C_PRIMARY)
        with m4:
            render_kpi("VPN", f"{met['VPN']*100:.1f} %", f"F1 = {met['F1']:.4f}", C_OK)
        with m5:
            lr_p_txt = f"{met['LR_Pos']:.2f}" if np.isfinite(met["LR_Pos"]) else "∞"
            render_kpi("LR+", lr_p_txt, "Confirmar ataque", C_WARN)
        with m6:
            lr_n_txt = f"{met['LR_Neg']:.4f}" if np.isfinite(met["LR_Neg"]) else "∞"
            render_kpi("LR−", lr_n_txt, "Descartar ataque", C_OK)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        b_col1, b_col2 = st.columns([1.0, 1.15])
        with b_col1:
            fig_bayes = go.Figure(
                data=[
                    go.Bar(
                        x=["Si predice Legítima<br>(Post-Test −)", "Prevalencia Base<br>(Pre-Test)", "Si alerta Phishing<br>(Post-Test +)"],
                        y=[met["PostTest_Neg"] * 100, met["Prevalencia"] * 100, met["PostTest_Pos"] * 100],
                        text=[f"{met['PostTest_Neg']*100:.2f} %", f"{met['Prevalencia']*100:.1f} %", f"{met['PostTest_Pos']*100:.2f} %"],
                        textposition="outside",
                        marker_color=[C_OK, "#64748B", C_PHISH],
                        width=0.52,
                    )
                ]
            )
            fig_bayes.update_layout(
                **make_plotly_layout(
                    theme,
                    height=355,
                    title=f"Actualización Bayesiana del Riesgo (Umbral = {umbral:.2f})",
                    yaxis_title="Probabilidad de Phishing (%)",
                    yaxis=dict(range=[0, 115], gridcolor=theme["grid"]),
                )
            )
            st.plotly_chart(fig_bayes, width="stretch")

        with b_col2:
            cm_arr = np.array([[met["TN"], met["FP"]], [met["FN"], met["TP"]]])
            cm_text = [
                [f"TN = {met['TN']}<br>(Legítima OK)", f"FP = {met['FP']}<br>(Falsa alarma)"],
                [f"FN = {met['FN']}<br>(Ataque omitido)", f"TP = {met['TP']}<br>(Phishing detectado)"],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_arr,
                    x=["Predicción: Legítima (0)", "Predicción: Phishing (1)"],
                    y=["Real: Legítima (0)", "Real: Phishing (1)"],
                    text=cm_text,
                    texttemplate="%{text}",
                    textfont=dict(size=13),
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(**make_plotly_layout(theme, height=355, title=f"Matriz de Confusión en Vivo — {mod_sel}"))
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_cm, width="stretch")

        fig_thr = go.Figure()
        fig_thr.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["Sensibilidad"] * 100, mode="lines+markers", name="Sensibilidad (%)", line=dict(color=C_PHISH, width=2.6)))
        fig_thr.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["Especificidad"] * 100, mode="lines+markers", name="Especificidad (%)", line=dict(color=C_LEGIT, width=2.6)))
        fig_thr.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["Precision_VPP"] * 100, mode="lines+markers", name="Precisión VPP (%)", line=dict(color=C_OK, width=2.2, dash="dot")))
        fig_thr.add_vline(x=umbral, line_dash="dash", line_color=theme["text"], annotation_text=f"Umbral activo: {umbral:.2f}")
        fig_thr.update_layout(
            **make_plotly_layout(
                theme,
                height=330,
                title="Compromiso Sensibilidad vs. Especificidad y VPP por Umbral (Random Forest)",
                xaxis_title="Umbral de clasificación",
                yaxis_title="Porcentaje (%)",
                legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
            )
        )
        st.plotly_chart(fig_thr, width="stretch")

    with tab_comp:
        comp_rows = []
        for nombre, m in metricas_json["modelos"].items():
            comp_rows.append(
                {
                    "Modelo": nombre,
                    "CV AUC (5-Fold)": m["CV_ROC_AUC_5Fold"],
                    "ROC-AUC (Test)": m["ROC_AUC"],
                    "Accuracy (%)": round(m["Accuracy"] * 100, 2),
                    "Sensibilidad (%)": round(m["Sensibilidad"] * 100, 2),
                    "Especificidad (%)": round(m["Especificidad"] * 100, 2),
                    "VPP (%)": round(m["Precision_VPP"] * 100, 2),
                    "VPN (%)": round(m["VPN"] * 100, 2),
                    "LR+": m["LR_Pos"] if m["LR_Pos"] is not None else np.nan,
                    "LR−": m["LR_Neg"] if m["LR_Neg"] is not None else np.nan,
                }
            )
        st.dataframe(
            pd.DataFrame(comp_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "ROC-AUC (Test)": st.column_config.ProgressColumn("ROC-AUC (Test)", min_value=0.0, max_value=1.0, format="%.4f"),
            },
        )

        fig_roc = go.Figure()
        for nom_m, col_m, color_m in [
            ("Random Forest (Ganador)", "prob_rf", C_PHISH),
            ("Regresión Logística", "prob_lr", C_PRIMARY),
            ("Árbol de Decisión", "prob_dt", C_OK),
        ]:
            fpr, tpr, _ = roc_curve(df_test["y_true"], df_test[col_m])
            auc_v = roc_auc_score(df_test["y_true"], df_test[col_m])
            fig_roc.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nom_m} (AUC = {auc_v:.4f})", line=dict(color=color_m, width=2.8))
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline / Azar (AUC = 0.5000)", line=dict(color=theme["muted"], width=1.6, dash="dash"))
        )
        fig_roc.update_layout(
            **make_plotly_layout(
                theme,
                height=420,
                title="Curvas ROC Comparativas en Prueba (n = 2,500)",
                xaxis_title="Tasa de Falsos Positivos (1 − Especificidad)",
                yaxis_title="Sensibilidad (Tasa de Verdaderos Positivos)",
                legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"),
            )
        )
        st.plotly_chart(fig_roc, width="stretch")

    with tab_imp:
        top10 = df_importancia.head(10).iloc[::-1].copy()
        top10["Importancia (%)"] = (top10["Importancia"] * 100).round(2)
        fig_imp = px.bar(
            top10,
            x="Importancia (%)",
            y="Variable",
            orientation="h",
            text="Importancia (%)",
            color="Importancia (%)",
            color_continuous_scale=[[0, "#60A5FA"], [1, "#1D4ED8"]],
            title="Top 10 Variables Predictoras (Importancia Gini — Random Forest)",
        )
        fig_imp.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
        fig_imp.update_layout(**make_plotly_layout(theme, height=430, coloraxis_showscale=False))
        fig_imp.update_xaxes(range=[0, top10["Importancia (%)"].max() * 1.22])
        st.plotly_chart(fig_imp, width="stretch")


# ==============================================================================
# VISTA 4: EXPLORADOR DE DATOS (EDA, REGRESION OLS, CLUSTER)
# ==============================================================================
elif seccion == "📊 4. Explorador de Datos (EDA · OLS · Clúster)":
    render_banner(
        "Explorador Estadístico: EDA, Regresión OLS y Clustering",
        "Profundiza en las 10,000 URLs estratificadas del dataset PhiUSIIL con filtros interactivos en línea.",
        badge="ANÁLISIS EXPLORATORIO Y MULTIVARIADO",
        pills=["10,000 URLs · 0 nulos", "OLS R² = 0.6262 · VIF máx = 2.53", "K-Medias (K = 4)"],
    )

    with st.expander("🎛️ Filtros del Dataset (TLD, Clúster y Clase)", expanded=False):
        f1, f2, f3 = st.columns(3)
        tlds_disp = sorted(df["TLD_Category"].unique().tolist())
        tlds_sel = f1.multiselect("Categoría de TLD", tlds_disp, default=tlds_disp)
        cl_disp = sorted(df["cluster_nombre"].unique().tolist())
        cl_sel = f2.multiselect("Perfil de Clúster (K-Medias)", cl_disp, default=cl_disp)
        clase_op = f3.selectbox("Clase Real", ["Todas las URLs", "Solo Phishing (1)", "Solo Legítimas (0)"])

    df_filt = df[df["TLD_Category"].isin(tlds_sel) & df["cluster_nombre"].isin(cl_sel)].copy()
    if clase_op == "Solo Phishing (1)":
        df_filt = df_filt[df_filt["is_phishing"] == 1]
    elif clase_op == "Solo Legítimas (0)":
        df_filt = df_filt[df_filt["is_phishing"] == 0]

    if df_filt.empty:
        st.warning("Los filtros actuales no devuelven registros. Ajusta los controles arriba.")
        st.stop()

    t_res, t_eda, t_ols, t_cl = st.tabs(
        [
            "Resumen",
            "Distribuciones (EDA)",
            "Correlación y Regresión OLS",
            "Perfiles K-Medias (Radar)",
        ]
    )

    with t_res:
        rf_met = metricas_json["modelos"][metricas_json["modelo_ganador"]]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi("URLs Filtradas", f"{len(df_filt):,}", f"{len(df_filt)/len(df)*100:.1f} % del total", C_PRIMARY)
        with k2:
            render_kpi("Tasa de Phishing", f"{df_filt['is_phishing'].mean()*100:.1f} %", f"{int(df_filt['is_phishing'].sum()):,} URLs maliciosas", C_PHISH)
        with k3:
            render_kpi("ROC-AUC (RF)", f"{rf_met['ROC_AUC']:.4f}", "vs 0.5000 Baseline", C_OK)
        with k4:
            render_kpi("R² OLS", f"{regresion_json['r2']:.4f}", f"VIF máx = {regresion_json['max_vif']:.2f}", C_WARN)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        c_left, c_right = st.columns([1.3, 1.0])
        with c_left:
            cl_agg = (
                df_filt.groupby("cluster_nombre", as_index=False)
                .agg(URLs=("is_phishing", "count"), Tasa_Phishing=("is_phishing", lambda s: round(s.mean() * 100, 2)))
                .sort_values("Tasa_Phishing", ascending=True)
            )
            fig_cl = px.bar(
                cl_agg,
                x="Tasa_Phishing",
                y="cluster_nombre",
                orientation="h",
                text="Tasa_Phishing",
                hover_data=["URLs"],
                color="Tasa_Phishing",
                color_continuous_scale=[[0.0, C_LEGIT], [0.5, C_WARN], [1.0, C_PHISH]],
                range_color=[0, 100],
                title="Incidencia Real de Phishing por Clúster (K-Medias)",
                labels={"Tasa_Phishing": "Phishing (%)", "cluster_nombre": ""},
            )
            fig_cl.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
            fig_cl.update_layout(**make_plotly_layout(theme, height=350, coloraxis_showscale=False))
            fig_cl.update_xaxes(range=[0, 114])
            st.plotly_chart(fig_cl, width="stretch")

        with c_right:
            cls_counts = df_filt["is_phishing"].value_counts().sort_index()
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Legítima (0)", "Phishing (1)"],
                        values=[int(cls_counts.get(0, 0)), int(cls_counts.get(1, 0))],
                        hole=0.60,
                        marker=dict(colors=[C_LEGIT, C_PHISH], line=dict(color=theme["bg"], width=3)),
                        textinfo="percent+label",
                        textfont=dict(size=12, color=theme["text"]),
                    )
                ]
            )
            fig_donut.add_annotation(
                text=f"<b>{len(df_filt):,}</b><br><span style='font-size:11px;color:{theme['muted']}'>URLs</span>",
                x=0.5,
                y=0.5,
                font=dict(size=20, color=theme["text"]),
                showarrow=False,
            )
            fig_donut.update_layout(**make_plotly_layout(theme, height=350, title="Balance de Clases Filtradas", showlegend=False))
            st.plotly_chart(fig_donut, width="stretch")

        st.download_button(
            "⬇️ Descargar subconjunto filtrado (.csv)",
            data=df_filt.to_csv(index=False).encode("utf-8"),
            file_name="phishing_datos_filtrados.csv",
            mime="text/csv",
        )

    with t_eda:
        vars_eda = {
            "DomainLength": "Longitud del dominio (caracteres)",
            "SpacialCharRatioInURL": "Proporción de caracteres especiales",
            "DegitRatioInURL": "Proporción de dígitos en la URL",
            "LetterRatioInURL": "Proporción de letras en la URL",
            "CharContinuationRate": "Tasa de continuidad de caracteres",
            "TLDLegitimateProb": "Probabilidad histórica legítima del TLD",
            "URLCharProb": "Probabilidad natural de caracteres URL",
            "NoOfSubDomain": "Número de subdominios",
            "NoOfiFrame": "Número de elementos iFrame (HTML)",
        }
        c_sel1, c_sel2 = st.columns([2.2, 1])
        var_sel = c_sel1.selectbox(
            "Variable cuantitativa a explorar:",
            list(vars_eda.keys()),
            format_func=lambda k: f"{vars_eda[k]} ({k})",
        )
        recorte_p99 = c_sel2.toggle("Recorte visual P99", value=True)

        df_plot = df_filt.copy()
        df_plot["Clase"] = df_plot["is_phishing"].map({0: "Legítima (0)", 1: "Phishing (1)"})
        if recorte_p99:
            df_plot = df_plot[df_plot[var_sel] <= df_plot[var_sel].quantile(0.99)]

        g1, g2 = st.columns(2)
        with g1:
            fig_hist = px.histogram(
                df_plot,
                x=var_sel,
                color="Clase",
                barmode="overlay",
                histnorm="probability density",
                nbins=34,
                opacity=0.65,
                color_discrete_map={"Legítima (0)": C_LEGIT, "Phishing (1)": C_PHISH},
                title=f"Densidad: {vars_eda[var_sel]}",
            )
            fig_hist.update_layout(**make_plotly_layout(theme, height=370, legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center")))
            st.plotly_chart(fig_hist, width="stretch")

        with g2:
            fig_box = px.box(
                df_plot,
                x="Clase",
                y=var_sel,
                color="Clase",
                color_discrete_map={"Legítima (0)": C_LEGIT, "Phishing (1)": C_PHISH},
                title=f"Caja y Outliers: {vars_eda[var_sel]}",
            )
            fig_box.update_layout(**make_plotly_layout(theme, height=370, showlegend=False))
            st.plotly_chart(fig_box, width="stretch")

        resumen_rows = []
        for v, desc_v in vars_eda.items():
            s = df_filt[v]
            q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
            iqr = q3 - q1
            out_n = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            cv = (s.std() / s.mean() * 100) if s.mean() != 0 else 0.0
            resumen_rows.append(
                {
                    "Variable": desc_v,
                    "Media": round(s.mean(), 4),
                    "Mediana": round(q2, 4),
                    "Desv. Est.": round(s.std(), 4),
                    "CV (%)": round(cv, 1),
                    "IQR": round(iqr, 4),
                    "Outliers (%)": round(out_n / len(df_filt) * 100, 2),
                }
            )
        st.dataframe(
            pd.DataFrame(resumen_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Outliers (%)": st.column_config.ProgressColumn("Outliers IQR (%)", min_value=0, max_value=35, format="%.1f %%"),
            },
        )

    with t_ols:
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi("R² OLS", f"{regresion_json['r2']:.4f}", "62.62 % varianza explicada", C_PRIMARY)
        with r2:
            render_kpi("R² Ajustado", f"{regresion_json['r2_adj']:.4f}", f"F = {regresion_json['f_stat']:.1f} (p < .001)", C_LEGIT)
        with r3:
            render_kpi("RMSE", f"{regresion_json['rmse']:.5f}", "Escala proporción [0, 1]", C_WARN)
        with r4:
            render_kpi("VIF Máximo", f"{regresion_json['max_vif']:.3f}", "Sin multicolinealidad (< 5)", C_OK)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        c_corr, c_vif = st.columns([1.15, 1.0])
        with c_corr:
            corr_vars = [
                "DomainLength", "NoOfSubDomain", "LetterRatioInURL", "DegitRatioInURL",
                "SpacialCharRatioInURL", "CharContinuationRate", "TLDLegitimateProb",
                "URLCharProb", "HasHiddenFields", "is_phishing",
            ]
            corr_mat = df_filt[corr_vars].corr(method="spearman").round(2)
            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Matriz de Correlación de Spearman",
            )
            fig_corr.update_layout(**make_plotly_layout(theme, height=445))
            st.plotly_chart(fig_corr, width="stretch")

        with c_vif:
            coef_df = pd.DataFrame(regresion_json["coeficientes"])
            fig_vif = px.bar(
                coef_df.sort_values("VIF", ascending=True),
                x="VIF",
                y="Variable",
                orientation="h",
                text="VIF",
                color="VIF",
                color_continuous_scale=[[0, C_OK], [0.6, C_LEGIT], [1, C_WARN]],
                title="Diagnóstico VIF (< 5 = Aprobado)",
            )
            fig_vif.add_vline(x=5.0, line_dash="dash", line_color=C_PHISH, annotation_text="Umbral VIF = 5")
            fig_vif.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_vif.update_layout(**make_plotly_layout(theme, height=445, coloraxis_showscale=False))
            fig_vif.update_xaxes(range=[0, 5.6])
            st.plotly_chart(fig_vif, width="stretch")

        coef_show = coef_df.copy()
        coef_show["p_valor"] = coef_show["p_valor"].apply(lambda x: "< 0.001" if x < 0.001 else f"{x:.4f}")
        st.dataframe(coef_show, width="stretch", hide_index=True)

    with t_cl:
        c_radar, c_sc = st.columns([1.05, 1.15])
        cl_colors = [C_LEGIT, "#818CF8", C_WARN, C_PHISH]
        with c_radar:
            radar_cols = [
                "DomainLength", "NoOfSubDomain", "DegitRatioInURL",
                "SpacialCharRatioInURL", "CharContinuationRate", "TLDLegitimateProb",
            ]
            radar_labels = [
                "Long. Dominio", "Subdominios", "Ratio Dígitos",
                "Caract. Especiales", "Continuidad", "Reputación TLD",
            ]
            norm_cent = df_centroides[radar_cols].copy()
            for col in radar_cols:
                mx, mn = norm_cent[col].max(), norm_cent[col].min()
                norm_cent[col] = (norm_cent[col] - mn) / (mx - mn) if mx > mn else 0.5

            fig_radar = go.Figure()
            for idx, r in df_centroides.iterrows():
                vals = norm_cent.loc[idx, radar_cols].tolist() + [norm_cent.loc[idx, radar_cols[0]]]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=radar_labels + [radar_labels[0]],
                        fill="toself",
                        opacity=0.38 if idx < 2 else 0.55,
                        name=f"C{int(r['cluster_id'])} ({r['Tasa_Phishing_Real (%)']:.1f}% phish.)",
                        line=dict(color=cl_colors[idx % 4], width=2.4),
                    )
                )
            fig_radar.update_layout(
                **make_plotly_layout(
                    theme,
                    height=420,
                    title="Radar de Perfiles de Clúster (Escala Normalizada)",
                    polar=dict(
                        bgcolor=theme["plot_bg"],
                        radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor=theme["grid"]),
                        angularaxis=dict(gridcolor=theme["grid"], linecolor=theme["border"]),
                    ),
                    legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
                )
            )
            st.plotly_chart(fig_radar, width="stretch")

        with c_sc:
            sample_sc = df_filt.sample(min(len(df_filt), 2500), random_state=42)
            fig_sc = px.scatter(
                sample_sc,
                x="CharContinuationRate",
                y="SpacialCharRatioInURL",
                color="cluster_nombre",
                hover_data=["DomainLength", "DegitRatioInURL", "is_phishing"],
                opacity=0.68,
                color_discrete_sequence=cl_colors,
                title="Continuidad Léxica vs. Caracteres Especiales",
            )
            fig_sc.update_layout(**make_plotly_layout(theme, height=420, legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center")))
            st.plotly_chart(fig_sc, width="stretch")

        st.dataframe(
            df_centroides,
            width="stretch",
            hide_index=True,
            column_config={
                "Tasa_Phishing_Real (%)": st.column_config.ProgressColumn("Tasa Real de Phishing (%)", min_value=0, max_value=100, format="%.2f %%"),
            },
        )


# ==============================================================================
# VISTA 5: POLITICA SOC, AUDITORIA ANTI-LEAKAGE Y CLI
# ==============================================================================
elif seccion == "🛡️ 5. Política SOC y Guía Técnica":
    render_banner(
        "Política SOC de 3 Zonas, Auditoría y Uso por CLI",
        "Resumen ejecutivo de las reglas operativas recomendadas, garantías contra data leakage y comandos rápidos para automatización.",
        badge="DOCUMENTACIÓN OPERATIVA Y TRANSPARENCIA",
        pills=["Zero Data Leakage", "CLI + JSON + CSV", "Docker & pytest CI"],
    )

    st.markdown("### 🚦 Política Operativa Recomendada en Tres Zonas (Random Forest)")
    z1, z2, z3 = st.columns(3)
    with z1:
        st.markdown(
            """
            <div class="zone-card zone-red">
                <div class="zone-title">🔴 Zona Roja (p ≥ 0.70)</div>
                <p class="zone-body">
                    <b>Bloqueo Automático</b><br/>
                    • Precisión (VPP): <b>98.94 %</b><br/>
                    • Razón de verosimilitud: <b>LR+ = 124.88</b><br/>
                    • Solo <b>9 falsos positivos</b> en 2,500 URLs.<br/>
                    Detiene ataques críticos sin interrumpir la operación normal.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with z2:
        st.markdown(
            """
            <div class="zone-card zone-amber">
                <div class="zone-title">🟡 Zona Ámbar (0.45 ≤ p < 0.70)</div>
                <p class="zone-body">
                    <b>Cuarentena / Alerta SOC Óptima</b><br/>
                    • Sensibilidad acumulada: <b>97.10 %</b> (F1 = 0.9411)<br/>
                    • <b>LR+ = 14.03</b> y <b>LR− = 0.0311</b><br/>
                    • Reduce los falsos negativos en <b>73 %</b> (115 → 31).<br/>
                    Advierte al usuario antes de ingresar credenciales.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with z3:
        st.markdown(
            """
            <div class="zone-card zone-green">
                <div class="zone-title">🟢 Zona Verde (p < 0.45)</div>
                <p class="zone-body">
                    <b>Tráfico Permitido Monitoreado</b><br/>
                    • Valor Predictivo Negativo (VPN): <b>97.72 %</b><br/>
                    • Riesgo post-test residual: <b>2.28 %</b> (desde 42.8 %)<br/>
                    • Experiencia fluida para usuarios legítimos.<br/>
                    Monitoreo continuo y auditoría periódica.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    c_aud, c_lim = st.columns([1.2, 1.0])
    with c_aud:
        st.markdown(
            """
            <div class="panel-card">
                <h4 style="margin-top:0;">🛡️ Auditoría Anti-Leakage y Reproducibilidad</h4>
                <ul style="font-size:0.89rem; line-height:1.65;">
                    <li><b>Exclusiones deliberadas:</b> <code>URLSimilarityIndex</code>, <code>URLLength</code> conjunta e <code>IsHTTPS</code> fueron eliminadas del entrenamiento ML para evitar fuga de etiqueta y sesgos artificiales de captura.</li>
                    <li><b>Guardia automatizada:</b> la suite <code>pytest</code> valida en cada CI que ninguna columna prohibida entre al <code>Pipeline</code>.</li>
                    <li><b>Reproducibilidad:</b> muestra estratificada fija (<code>random_state=42</code>, 10,000 URLs) desde UCI PhiUSIIL ID 967.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_lim:
        st.markdown(
            """
            <div class="panel-card">
                <h4 style="margin-top:0;">⚠️ Limitaciones y Trabajo Futuro</h4>
                <ul style="font-size:0.89rem; line-height:1.65;">
                    <li><b>Sesgo de captura UCI:</b> los dominios legítimos son páginas raíz con HTTPS; URLs con subrutas o TLDs poco frecuentes (como <code>.pe</code>) pueden subir hacia Zona Ámbar sin señales HTML.</li>
                    <li><b>No causalidad:</b> correlación y regresión OLS expresan asociación estadística observacional.</li>
                    <li><b>Próximo paso:</b> reentrenar con logs propios anonimizados de DNS/proxy, edad WHOIS y monitoreo de <i>concept drift</i>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 💻 Uso Rápido por Línea de Comandos (CLI)")
    st.code(
        """# Evaluar una o más URLs directamente
python -m src.cli https://www.unap.edu.pe "http://secure-bcp-pe.verify-account9481.xyz/login?id=221"

# Salida estructurada en JSON (ideal para pipelines / scripts)
python -m src.cli https://www.unap.edu.pe --json

# Evaluar un CSV por lote y guardar reporte
python -m src.cli --csv urls.csv --column URL --threshold 0.45 --out reporte.csv""",
        language="bash",
    )
