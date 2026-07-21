"""Shared Moodies dashboard styling and segment constants."""
from __future__ import annotations

PURPLE = "#5B2D7E"
PINK = "#E8669A"
PURPLE_LIGHT = "#7B4FA3"

SEGMENT_ORDER = [
    "VIP-klanten", "Hoogwaardig", "Gemiddeld", "Instappers", "Eenmalig / laag",
    "Niet geclassificeerd",
]
SEGMENT_PALETTE = {
    "VIP-klanten": "#59A14F",
    "Hoogwaardig": "#4E79A7",
    "Gemiddeld": "#F28E2B",
    "Instappers": "#76B7B2",
    "Eenmalig / laag": "#E15759",
    "Niet geclassificeerd": "#9E9E9E",
}
_FALLBACK_COLORS = ["#B07AA1", "#EDC948", "#FF9DA7", "#9C755F", "#BAB0AC"]

SEGMENT_DESCRIPTIONS = {
    "VIP-klanten": "Topbesteders, kopen het vaakst/meest",
    "Hoogwaardig": "Bovengemiddelde besteding, loyaal",
    "Gemiddeld": "Doorsnee besteding en frequentie",
    "Instappers": "Net begonnen, groeipotentieel",
    "Eenmalig / laag": "Eén aankoop of lage waarde",
    "Niet geclassificeerd": "Geen RFM-segment beschikbaar",
}


def seg_color(segment: str, fallback_idx: int = 0) -> str:
    return SEGMENT_PALETTE.get(
        segment, _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)]
    )


def ordered_segments(segments: list[str]) -> list[str]:
    known = [s for s in SEGMENT_ORDER if s in segments]
    extra = [s for s in segments if s not in SEGMENT_ORDER]
    return known + extra


def is_dark_theme() -> bool:
    """Best-effort Streamlit / OS dark-mode detection."""
    import streamlit as st

    try:
        ctx = getattr(st, "context", None)
        theme = getattr(ctx, "theme", None)
        if theme is not None and getattr(theme, "base", None) == "dark":
            return True
    except Exception:
        pass
    try:
        return st.get_option("theme.base") == "dark"
    except Exception:
        return False


def plotly_template() -> str:
    return "plotly_dark" if is_dark_theme() else "plotly_white"


def plotly_colors() -> dict[str, str]:
    if is_dark_theme():
        return {
            "paper": "#161B22",
            "plot": "#161B22",
            "grid": "#484F58",
            "text": "#F0F3F6",
            "muted": "#C9D1D9",
            "vline": "#8B949E",
        }
    return {
        "paper": "#FFFFFF",
        "plot": "#FFFFFF",
        "grid": "#D8D0E3",
        "text": "#1A1A2E",
        "muted": "#3D3D5C",
        "vline": "#6B5B7A",
    }


def inject_css() -> str:
    dark = is_dark_theme()
    if dark:
        app_bg = "#0D1117"
        card_bg = "#161B22"
        card_border = "#484F58"
        text = "#F0F3F6"
        muted = "#C9D1D9"
        input_bg = "#21262D"
        input_border = "#6E7681"
        btn_bg = "#21262D"
        btn_text = "#F0F3F6"
        btn_border = "#8B949E"
        btn_hover = "#30363D"
        header_text = "#FFFFFF"
        accent_btn_bg = PURPLE_LIGHT
        accent_btn_text = "#FFFFFF"
        expander_bg = "#161B22"
    else:
        app_bg = "#F5F2F8"
        card_bg = "#FFFFFF"
        card_border = "#C9BFD6"
        text = "#1A1A2E"
        muted = "#3D3D5C"
        input_bg = "#FFFFFF"
        input_border = "#9B8BAD"
        btn_bg = "#FFFFFF"
        btn_text = "#1A1A2E"
        btn_border = PURPLE
        btn_hover = "#EDE4F4"
        header_text = "#FFFFFF"
        accent_btn_bg = PURPLE
        accent_btn_text = "#FFFFFF"
        expander_bg = "#FFFFFF"

    return f"""
    <style>
    /* ── Base ─────────────────────────────────────────────── */
    .stApp {{
        background: {app_bg};
        color: {text};
    }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp li, .stApp label, .stApp span {{
        color: {text};
    }}
    .stApp [data-testid="stCaptionContainer"], .stApp .stCaption {{
        color: {muted} !important;
    }}
    .stApp [data-testid="stMarkdownContainer"] strong {{
        color: {text};
    }}

    /* ── Metrics ────────────────────────────────────────── */
    .big-clv {{
        font-size: 2.8rem; font-weight: 700; color: {PINK if dark else PURPLE};
        line-height: 1.1; margin: 0.2rem 0;
    }}
    div[data-testid="stMetric"] {{
        background: {card_bg};
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid {card_border};
    }}
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {{
        color: {muted} !important;
    }}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: {text} !important;
    }}

    /* ── Buttons ────────────────────────────────────────── */
    .stApp .stButton > button {{
        background-color: {btn_bg} !important;
        color: {btn_text} !important;
        border: 2px solid {btn_border} !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    .stApp .stButton > button:hover {{
        background-color: {btn_hover} !important;
        color: {accent_btn_bg if not dark else btn_text} !important;
        border-color: {accent_btn_bg} !important;
    }}
    .stApp .stButton > button[kind="primary"],
    .stApp .stButton > button[data-testid="baseButton-primary"] {{
        background-color: {accent_btn_bg} !important;
        color: {accent_btn_text} !important;
        border-color: {accent_btn_bg} !important;
    }}

    /* ── Inputs (select, multiselect) ───────────────────── */
    .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="input"] {{
        background-color: {input_bg} !important;
        border-color: {input_border} !important;
        color: {text} !important;
    }}
    .stApp [data-baseweb="select"] span,
    .stApp [data-baseweb="tag"] {{
        color: {text} !important;
    }}
    .stApp [data-testid="stSelectbox"] label,
    .stApp [data-testid="stMultiSelect"] label {{
        color: {text} !important;
        font-weight: 600 !important;
    }}

    /* ── Pills (month chips) ─────────────────────────────── */
    .stApp [data-testid="stPills"] button {{
        border-radius: 999px !important;
        border: 2px solid {btn_border} !important;
        background: {card_bg} !important;
        color: {text} !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.85rem !important;
    }}
    .stApp [data-testid="stPills"] button[aria-pressed="true"],
    .stApp [data-testid="stPills"] button[data-selected="true"] {{
        background: {accent_btn_bg} !important;
        color: {accent_btn_text} !important;
        border-color: {accent_btn_bg} !important;
    }}

    /* ── Expanders ──────────────────────────────────────── */
    .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {{
        color: {text} !important;
    }}
    .stApp details[data-testid="stExpander"] {{
        background: {expander_bg};
        border: 1px solid {card_border};
        border-radius: 8px;
    }}

    /* ── Popover ────────────────────────────────────────── */
    .stApp [data-testid="stPopover"] button {{
        color: {accent_btn_bg} !important;
        border-color: {accent_btn_bg} !important;
    }}

    /* ── Sidebar ────────────────────────────────────────── */
    [data-testid="stSidebar"] {{
        background: {card_bg};
        border-right: 1px solid {card_border};
    }}
    [data-testid="stSidebar"] * {{
        color: {text};
    }}
    [data-testid="stSidebar"] .stButton > button {{
        background-color: {btn_bg} !important;
        color: {btn_text} !important;
        border: 2px solid {btn_border} !important;
    }}

    /* ── Segment cards ──────────────────────────────────── */
    .seg-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.45rem;
    }}
    .seg-card .seg-name {{
        font-weight: 700;
        color: {text};
        font-size: 0.95rem;
    }}
    .seg-card .seg-meta {{
        color: {muted};
        font-size: 0.85rem;
        margin-top: 0.15rem;
    }}
    .dash-header {{ color: {header_text}; }}
    .growth-box {{ line-height: 1.25; }}
    .growth-abs {{ font-size: 1.05rem; font-weight: 700; }}
    .growth-pct {{ font-size: 0.78rem; margin-top: 0.15rem; opacity: 0.85; }}
    .growth-up .growth-abs, .growth-up .growth-pct {{ color: #2E7D32; }}
    .growth-down .growth-abs, .growth-down .growth-pct {{ color: #C62828; }}
    .growth-flat .growth-abs, .growth-flat .growth-pct {{ color: {muted}; }}
    </style>
    """
