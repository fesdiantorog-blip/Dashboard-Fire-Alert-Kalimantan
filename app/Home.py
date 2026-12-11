import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src import data, theme, views
from src.ui import require_db

st.set_page_config(page_title="Fire & Tree Cover Loss", page_icon="🔥", layout="wide")
theme.apply_theme()
require_db()
theme.header("Monitoring Lingkungan & Kebakaran Hutan", "Pemantauan cuaca, titik panas (fire alert), dan tutupan pohon", "Eco-Monitor")

wil, monthly, tcl = data.load_wilayah(), data.load_monthly(), data.load_tcl()
c1, c2, c3 = st.columns(3)
with c1:
    theme.kpi("Kabupaten/kota", f"{len(wil):,}", f"{wil['PROVINSI'].nunique()} provinsi")
with c2:
    theme.kpi("Data fire alert & iklim", f"{views.fmt_month(monthly['bulan'].min(), False)} – {views.fmt_month(monthly['bulan'].max(), False)}", "harian per kab/kota")
with c3:
    theme.kpi("Data tree cover loss", f"{int(tcl['tahun'].min())} – {int(tcl['tahun'].max())}", "tahunan per penyebab")

with st.container(key="card_nav"):
    theme.card_title("Pilih halaman di menu sebelah kiri")
    st.markdown("- **Monitoring**: kondisi iklim, tren fire alert, tree cover loss, dan peta titik api.\n"
                "- **Forecasting**: prakiraan 1–6 bulan untuk fire alert, high confidence, suhu, curah hujan, kelembaban.\n"
                "- **Ranking**: prioritas kab/kota dan provinsi dengan metode AHP + SAW.")
if data.load_forecast() is None:
    st.warning("Tabel forecast belum ada. Jalankan `forecasting.ipynb` agar halaman Forecasting dan Ranking dapat dipakai.")
