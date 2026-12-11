import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import charts, data, theme, views
from src.ahp_saw import (CRITERIA, KEYS, TYPES, SAATY, DEFAULT_PAIRS, pairwise_matrix,
                         ahp_weights, build_criteria, province_criteria, saw)
from src.ui import require_db

st.set_page_config(page_title="Ranking", page_icon="🏆", layout="wide")
theme.apply_theme()
require_db()
theme.header("Ranking Prioritas Wilayah", "Perangkingan kabupaten/kota dan provinsi dengan metode AHP + SAW", "AHP · SAW")

HORIZON_RANK = 6          # forecast yang dipakai ranking: jumlah bulan ke depan (maks. sesuai tabel forecast)

fc, tcl, wil = data.load_forecast(), data.load_tcl(), data.load_wilayah()
if fc is None or "high" not in set(fc["variabel"]):
    st.warning("Tabel forecast (dengan high confidence) belum ada. Jalankan `forecasting.ipynb` versi terbaru terlebih dahulu.")
    st.stop()

labels = [c["label"] for c in CRITERIA]
fmt = lambda v: str(int(round(v))) if v >= 1 else f"1/{int(round(1 / v))}"

# ---------------- Filter
ALL = "Semua provinsi"
f1, _ = st.columns([1, 3])
prov = f1.selectbox("Provinsi (untuk ranking kab/kota)", [ALL] + sorted(wil["PROVINSI"].unique()), key="rk_prov")

with st.expander("Matriks perbandingan berpasangan (AHP)", expanded=False):
    st.caption("Bandingkan tingkat kepentingan dua kriteria: angka > 1 berarti kriteria **kiri** lebih penting, "
               "1/x berarti kriteria **kanan** lebih penting, 1 berarti sama penting.")
    pairs, cols = {}, st.columns(2)
    for idx, ((i, j), dflt) in enumerate(DEFAULT_PAIRS.items()):
        with cols[idx % 2]:
            pairs[(i, j)] = st.select_slider(f"{labels[i]}  vs  {labels[j]}", options=SAATY, value=float(dflt),
                                             format_func=fmt, key=f"pair_{i}_{j}")
    w, lmax, ci, cr = ahp_weights(pairwise_matrix(pairs, len(CRITERIA)))
    b1, b2 = st.columns([3, 1])
    with b1:
        bw = pd.DataFrame({"Kriteria": labels, "Bobot": w}).iloc[::-1]
        fig = px.bar(bw, x="Bobot", y="Kriteria", orientation="h", text=[f"{x:.3f}" for x in bw["Bobot"]])
        fig.update_traces(marker_color="#0F766E", textposition="outside", cliponaxis=False)
        fig.update_layout(height=260, margin=dict(l=4, r=30, t=6, b=4), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title=None, xaxis_title=None, xaxis=dict(showgrid=False, showticklabels=False))
        theme.show(fig)
    with b2:
        theme.kpi("Consistency Ratio (CR)", f"{cr:.3f}", "Konsisten (≤ 0,1)" if cr <= 0.1 else "Tidak konsisten (> 0,1): revisi perbandingan",
                  "#16A34A" if cr <= 0.1 else "#DC2626")
        st.table(pd.DataFrame({"Kriteria": labels, "Tipe": TYPES}))

# ---------------- Perhitungan
ty = int(tcl["tahun"].max())                                            # tahun TCL terakhir yang tersedia
prev = tcl[(tcl["tahun"] == ty) & views.is_wildfire(tcl["driver"])].groupby("id_wilayah")["tree_cover_loss"].sum()
X = build_criteria(fc, prev, HORIZON_RANK)
res = saw(X, w)                                                         # ranking kab/kota (seluruh wilayah)
resp = saw(province_criteria(X, wil), w)                                # ranking provinsi
n_bln = min(HORIZON_RANK, int(fc["bulan"].nunique()))
st.caption(f"Kriteria: forecast {n_bln} bulan ke depan + TCL akibat wildfire tahun {ty}. "
           "Skor SAW bersifat relatif antar wilayah (0–1, makin tinggi makin prioritas).")
tanpa = sorted(set(X.index) - set(tcl["id_wilayah"].unique()))
if tanpa:
    st.caption("⚠️ Tidak ada data TCL di sumber untuk: " + ", ".join(wil.set_index("id_wilayah").loc[tanpa, "KOTA"]) +
               " (nilai TCL dianggap 0 ha, sehingga skor wilayah ini bisa terlalu rendah).")

nama_kota = wil.set_index("id_wilayah").apply(lambda r: f"{r['KOTA']} ({r['PROVINSI']})", axis=1)
prov_of = wil.set_index("id_wilayah")["PROVINSI"]
TOPS = [3, 5, 10]
fmt_top = lambda n: f"Top {n}"


def ranking_card(key, title, sub, res_df, names, level, radio_key, n_default_idx=1):
    with st.container(key=key):
        a, b = st.columns([3, 1])
        with a:
            theme.card_title(title, sub)
        n = b.radio("Tampilkan", TOPS, index=n_default_idx, format_func=fmt_top, horizontal=True, key=radio_key,
                    label_visibility="collapsed")
        if res_df.empty:
            st.info("Tidak ada data.")
            return
        top = res_df.head(n)
        nm = [names[i] for i in top.index]
        c1, c2 = st.columns([3, 2])
        with c1:
            theme.show(charts.rank_bars(nm, [float(s) for s in top["skor"]], height=max(220, 44 * len(nm) + 30)))
        with c2:
            theme.lead(views.ranking_text(top, names, w, labels, KEYS, level, len(nm), with_list=False)
                       .replace("**", "").replace("*", ""))
            st.write("")
            theme.rank_list([(a_, f"{s:.3f}") for a_, s in zip(nm, top["skor"])])


# ---------------- Layout 1: kab/kota
view = res if prov == ALL else res[res.index.map(prov_of) == prov]
ranking_card("card_rk1", "Ranking kabupaten/kota" + ("" if prov == ALL else f" · {prov}"), "Skor SAW (makin tinggi makin prioritas)",
             view, nama_kota, "kabupaten/kota", "rk_n1")

# ---------------- Layout 2: provinsi
ranking_card("card_rk2", "Ranking provinsi", "Kriteria digabung dari seluruh kab/kota di provinsi",
             resp, {k: k for k in resp.index}, "provinsi", "rk_n2")
st.caption("Kriteria provinsi: high confidence dan TCL wildfire dijumlahkan seluruh kab/kota; suhu, curah hujan, dan kelembaban "
           "dirata-rata. Bobot AHP sama dengan ranking kab/kota.")
