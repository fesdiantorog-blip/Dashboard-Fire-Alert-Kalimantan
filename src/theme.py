"""Tema tampilan dashboard: CSS (bingkai merah, kartu), komponen HTML, dan penampil grafik.
Setiap komponen punya versi `*_html` (murni string, bisa diuji) dan versi yang menampilkannya ke Streamlit."""
import html

import streamlit as st

from . import palette as P
from . import views as V

FONT = "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
HFONT = "'Poppins', 'Inter', system-ui, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700&display=swap');
html, body, .stApp, .stMarkdown, p, label, input, textarea, button, select {{ font-family: {FONT}; }}
.stApp {{ background: #FFFFFF; }}

/* bingkai merah: bilah atas + sidebar */
header[data-testid="stHeader"] {{ background: {P.RED}; }}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {{ color: #fff; fill: #fff; }}
section[data-testid="stSidebar"] {{ background: {P.RED}; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 10px; }}
[data-testid="stSidebarNavLink"] span {{ color: #fff !important; font-weight: 500; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(255,255,255,.20); }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.12); }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding: 3.6rem 2.2rem 3rem; max-width: 100%; }}
/* elemen yang hanya berisi <style> disembunyikan agar tidak menyisakan celah putih di atas banner */
div[data-testid="stElementContainer"]:has(style), div.element-container:has(style) {{ display: none; }}
div[data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"] > div:first-child {{ margin-top: 0; }}

/* banner judul */
.hdr {{ background: {P.RED}; margin: 0 -2.2rem 14px; padding: 12px 2.2rem 22px; display: flex; align-items: center;
    justify-content: space-between; gap: 16px; }}
.hdr.ov {{ padding-bottom: 58px; margin-bottom: 0; }}
.hdr-title {{ font-family: {HFONT}; font-size: 1.55rem; font-weight: 700; color: #fff; letter-spacing: .03em; line-height: 1.25; }}
.hdr-sub {{ font-size: .9rem; color: rgba(255,255,255,.88); margin-top: 2px; }}
.pill {{ font-size: .8rem; font-weight: 600; color: {P.PILL_TXT}; background: {P.PILL_BG}; border-radius: 10px;
    padding: 6px 16px; white-space: nowrap; }}

/* filter: kotak putih berbingkai merah, menumpang di tepi banner */
div[class*="st-key-filters"] {{ margin-top: -30px; position: relative; z-index: 3; margin-bottom: 10px; }}
div[class*="st-key-filters"] div[data-baseweb="select"] > div {{ background: #fff !important; border: 2px solid {P.RED} !important;
    border-radius: 14px !important; min-height: 46px; box-shadow: 0 3px 0 rgba(0,0,0,.10); font-weight: 500; }}
div[class*="st-key-filters"] [data-testid="stDateInput"] div[data-baseweb="input"] {{ background: #fff !important;
    border: 2px solid {P.RED} !important; border-radius: 14px !important; min-height: 46px; box-shadow: 0 3px 0 rgba(0,0,0,.10); }}
div[class*="st-key-filters"] [data-testid="stDateInput"] div[data-baseweb="base-input"] {{ border: 0 !important; background: transparent !important; }}
div[data-testid="stWidgetLabel"] p {{ font-size: .78rem; font-weight: 600; color: {P.MUTED}; }}

/* kartu putih bergaya "timbul" */
div[class*="st-key-card"] {{ background: #fff; border: 1px solid {P.LINE}; border-radius: 20px; padding: 16px 20px 10px;
    box-shadow: 5px 5px 0 {P.CARD_SHADOW}; }}
.ct {{ font-family: {HFONT}; font-size: .98rem; font-weight: 600; color: {P.INK}; margin: 0; }}
.cs {{ font-size: .78rem; color: {P.FAINT}; margin: 2px 0 8px; }}

/* kartu KPI pastel + garis mini */
.kc {{ position: relative; overflow: hidden; border-radius: 22px; padding: 16px 20px; min-height: 132px; }}
.kc-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
.kc-label {{ font-family: {HFONT}; font-size: .95rem; font-weight: 600; color: {P.INK}; }}
.kc-badge {{ font-size: .72rem; font-weight: 700; padding: 3px 10px; border-radius: 999px; letter-spacing: .02em; white-space: nowrap; }}
.kc-value {{ font-family: {HFONT}; font-size: 1.7rem; font-weight: 700; color: {P.INK}; line-height: 1.25; margin-top: 4px; }}
.kc-unit {{ font-size: .88rem; font-weight: 600; margin-left: 4px; color: rgba(31,41,55,.72); }}
.kc-sub {{ font-size: .78rem; color: rgba(31,41,55,.72); margin-top: 2px; max-width: 54%; }}
.kc-spark {{ position: absolute; right: 14px; bottom: 12px; width: 38%; height: 50%; }}

/* kartu KPI sederhana (Home, Ranking) */
.kpi {{ border-radius: 14px; padding: 14px 18px; border: 1px solid {P.LINE}; border-left-width: 5px; background: #fff; height: 100%; }}
.kpi-label {{ font-size: .72rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: {P.MUTED}; }}
.kpi-value {{ font-family: {HFONT}; font-size: 1.6rem; font-weight: 700; color: {P.INK}; line-height: 1.25; margin-top: 2px; }}
.kpi-sub {{ font-size: .8rem; color: {P.MUTED}; margin-top: 2px; }}

/* teks ringkasan */
.lead {{ font-size: 1.05rem; line-height: 1.65; color: {P.MUTED}; margin: 6px 0 0; }}
.lead b {{ color: {P.INK}; font-weight: 700; }}
.lead .hi {{ color: {P.HIGH}; }}

/* kotak angka kecil */
.chips {{ display: flex; gap: 10px; margin: 10px 0 4px; }}
.chip {{ flex: 1; background: #F6F8FB; border-radius: 12px; padding: 10px 8px; text-align: center; }}
.chip-v {{ font-family: {HFONT}; font-size: 1.1rem; font-weight: 700; color: {P.INK}; }}
.chip-l {{ font-size: .72rem; color: {P.MUTED}; margin-top: 2px; }}

/* daftar peringkat bernomor */
.rank {{ display: flex; align-items: center; gap: 12px; padding: 8px 0; border-bottom: 1px solid {P.GRID}; font-size: .9rem; color: {P.INK}; }}
.rank:last-child {{ border-bottom: 0; }}
.rank-n {{ flex: 0 0 28px; height: 28px; border-radius: 50%; background: {P.RED}; color: #fff; font-size: .78rem; font-weight: 700;
    display: flex; align-items: center; justify-content: center; }}
.rank-name {{ flex: 1; }}
.rank-val {{ color: {P.MUTED}; font-variant-numeric: tabular-nums; }}

/* legenda dengan nilai */
.lg {{ display: grid; grid-template-columns: 1fr; gap: 9px; margin-top: 4px; }}
.lg-row {{ display: flex; align-items: center; gap: 9px; }}
.lg-dot {{ width: 11px; height: 11px; border-radius: 50%; flex: 0 0 11px; }}
.lg-name {{ flex: 1; font-size: .8rem; color: {P.MUTED}; }}
.lg-val {{ font-family: {HFONT}; font-size: .92rem; font-weight: 600; color: {P.INK}; }}
</style>
"""


def esc(x):
    return html.escape(str(x))


# ---------------- versi HTML (murni) ----------------
def header_html(title, subtitle="", tag="", overlap=False):
    pill = f'<div class="pill">{esc(tag)}</div>' if tag else ""
    sub = f'<div class="hdr-sub">{esc(subtitle)}</div>' if subtitle else ""
    return (f'<div class="hdr{" ov" if overlap else ""}"><div><div class="hdr-title">{esc(title)}</div>{sub}</div>{pill}</div>')


def kpi_card_html(label, value, sub="", style=None, series=None, unit="", badge=None):
    st_ = style or P.KPI["rain"]
    d = V.sparkline_path(series) if series is not None else ""
    svg = (f'<svg class="kc-spark" viewBox="0 0 120 56" preserveAspectRatio="none"><path d="{d}" fill="none" stroke="{st_["spark"]}" '
           f'stroke-width="5" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>') if d else ""
    unit_html = f'<span class="kc-unit">{esc(unit)}</span>' if unit else ""
    badge_html = (f'<span class="kc-badge" style="background:{st_.get("badge_bg", P.INK)}; color:{st_.get("badge_txt", "#FFFFFF")};">'
                  f'{esc(badge)}</span>') if badge else ""
    return (f'<div class="kc" style="background:{st_["bg"]}; box-shadow: 5px 5px 0 {st_["shadow"]};">'
            f'<div class="kc-head"><div class="kc-label">{esc(label)}</div>{badge_html}</div>'
            f'<div class="kc-value">{esc(value)}{unit_html}</div>'
            f'<div class="kc-sub">{esc(sub)}</div>{svg}</div>')

def kpi_html(label, value, sub="", accent=P.RED, tint="#FFFFFF"):
    return (f'<div class="kpi" style="border-left-color:{accent}; background:{tint};"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>')


def card_title_html(title, sub=""):
    return f'<div class="ct">{esc(title)}</div>' + (f'<div class="cs">{esc(sub)}</div>' if sub else "")


def chips_html(items):
    return '<div class="chips">' + "".join(f'<div class="chip"><div class="chip-v">{esc(v)}</div><div class="chip-l">{esc(l)}</div></div>'
                                           for l, v in items) + "</div>"


def rank_list_html(items):
    return "".join(f'<div class="rank"><div class="rank-n">{i}</div><div class="rank-name">{esc(n)}</div>'
                   f'<div class="rank-val">{esc(v)}</div></div>' for i, (n, v) in enumerate(items, 1))


def legend_list_html(items):
    return '<div class="lg">' + "".join(f'<div class="lg-row"><span class="lg-dot" style="background:{c}"></span>'
                                        f'<span class="lg-name">{esc(n)}</span><span class="lg-val">{esc(v)}</span></div>'
                                        for n, c, v in items) + "</div>"


# ---------------- versi Streamlit ----------------
def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, subtitle="", tag="", overlap=False):
    st.markdown(header_html(title, subtitle, tag, overlap), unsafe_allow_html=True)


def kpi_card(label, value, sub="", style=None, series=None, unit="", badge=None):
    st.markdown(kpi_card_html(label, value, sub, style, series, unit, badge=badge), unsafe_allow_html=True)


def kpi(label, value, sub="", accent=P.RED, tint="#FFFFFF"):
    st.markdown(kpi_html(label, value, sub, accent, tint), unsafe_allow_html=True)


def card_title(title, sub=""):
    st.markdown(card_title_html(title, sub), unsafe_allow_html=True)


def lead(html_text):
    """Teks ringkasan; html_text boleh memuat <b>. Teks dari data HARUS sudah di-escape."""
    st.markdown(f'<div class="lead">{html_text}</div>', unsafe_allow_html=True)


def chips(items):
    st.markdown(chips_html(items), unsafe_allow_html=True)


def rank_list(items):
    st.markdown(rank_list_html(items), unsafe_allow_html=True)


def legend_list(items):
    st.markdown(legend_list_html(items), unsafe_allow_html=True)


def show(fig):
    """theme=None agar gaya grafik (font, warna) yang kita atur tidak ditimpa tema Streamlit."""
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})