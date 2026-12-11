import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st
from src import charts, data, theme, views
from src import palette as P
from src.ui import require_db, scope_filter

st.set_page_config(page_title="Monitoring", page_icon="🔥", layout="wide")
theme.apply_theme()
require_db()
theme.header(
    "Monitoring Lingkungan & Kebakaran Hutan",
    "Pemantauan cuaca harian, titik panas (fire alert), dan tutupan pohon",
    "Eco-Monitor",
    overlap=True,
)

wil, daily, tcl = data.load_wilayah(), data.load_daily(), data.load_tcl()
data_start, data_end = daily["tanggal"].min(), daily["tanggal"].max()

# ---------------- Filter (kotak putih berbingkai merah di tepi banner)
with st.container(key="filters"):
    _, f1, f2, f3 = st.columns([1.5, 1, 1, 1])
    sc = scope_filter(wil, f1, f2, key="mon", collapsed=True)
    sel = pd.Timestamp(
        f3.date_input(
            "Tanggal",
            value=data_end.date(),
            min_value=data_start.date(),
            max_value=data_end.date(),
            key="mon_date",
            label_visibility="collapsed",
        )
    )

sd = views.scope_daily(daily, sc["ids"])
nama = wil.set_index("id_wilayah")["KOTA"]

# Data tepat pada tanggal terpilih + seri harian 30 hari terakhir untuk sparkline
plabel = views.fmt_date(sel)
day = sd[sd["tanggal"] == sel]
spk = sd[sd["tanggal"].between(sel - pd.Timedelta(days=29), sel)]

st.caption(
    f"Cakupan: **{sc['label']}**"
    + ("" if sc["is_kota"] else " (rata-rata iklim & total fire alert seluruh kab/kota)")
    + f" · Tanggal: **{plabel}**"
)

# ---------------- Baris 1: kartu KPI harian (tepat pada tanggal terpilih)
t_val = day["temperature"].mean() if not day.empty else float("nan")
r_val = day["rainfall"].mean() if not day.empty else float("nan")
h_val = day["humidity"].mean() if not day.empty else float("nan")
fire_d = float(day["fire"].sum()) if not day.empty else 0.0
high_d = float(day["high"].sum()) if not day.empty else 0.0
fire_style = views.fire_daily_status(fire_d, high_d, is_kota=sc["is_kota"], levels=P.FIRE_LEVELS)

k1, k2, k3, k4 = st.columns(4)
with k1:
    if t_val == t_val:
        style = views.temp_band(t_val, P.TEMP_BANDS)
        theme.kpi_card("Suhu", f"{t_val:.1f}", f"{style['label']} · {plabel}", style, list(spk["temperature"]), unit="°C")
    else:
        theme.kpi_card("Suhu", "–", f"Tidak ada data iklim · {plabel}", P.TEMP_BANDS[1][1])
with k2:
    theme.kpi_card(
        "Curah Hujan",
        f"{r_val:,.1f}" if r_val == r_val else "–",
        f"Harian · {plabel}",
        P.KPI["rain"],
        list(spk["rainfall"]),
        unit="mm",
    )
with k3:
    theme.kpi_card(
        "Kelembaban",
        f"{h_val:.1f}" if h_val == h_val else "–",
        f"Harian · {plabel}",
        P.KPI["hum"],
        list(spk["humidity"]),
        unit="%",
    )
with k4:
    theme.kpi_card(
        "Fire Alert",
        views.fmt_int(fire_d),
        f"High confidence: {views.fmt_int(high_d)} ({views.pct(high_d, fire_d):.1f}% dari total)",
        fire_style,
        list(spk["fire"]),
        badge=fire_style["label"],
    )

# ---------------- Baris 2: tren harian dan 3 kab/kota tertinggi pada tanggal terpilih
TREND_DAYS = {"7 hari": 7, "30 hari": 30, "90 hari": 90}

c1, c2 = st.columns([6, 5])
with c1:
    with st.container(key="card_trend"):
        a, b = st.columns([1.0, 1.3])
        with b:
            trend_opt = st.radio(
                "Rentang",
                list(TREND_DAYS),
                index=1,
                horizontal=True,
                key="mon_range",
                label_visibility="collapsed",
            )
        t0 = sel - pd.Timedelta(days=TREND_DAYS[trend_opt] - 1)
        with a:
            theme.card_title("Tren Fire Alert", f"Harian · {views.fmt_date(t0)} – {plabel}")
        trend = sd[sd["tanggal"].between(t0, sel)][["tanggal", "fire", "high"]].rename(
            columns={"tanggal": "waktu", "fire": "Fire Alert", "high": "High Confidence"}
        )
        if trend.empty:
            st.info("Tidak ada data pada rentang ini.")
        else:
            theme.show(charts.trend_chart(trend, monthly=False, height=330))

with c2:
    with st.container(key="card_top"):
        theme.card_title("3 Kab/Kota Tertinggi", f"{sc['prov']} · {plabel}")
        top = views.top_wilayah(daily, sc["prov_ids"], sel, sel, 3)
        top = top[top["fire"] > 0]
        if top.empty:
            st.info(f"Tidak ada fire alert pada {plabel}.")
        else:
            top["Kab/Kota"] = top["id_wilayah"].map(nama)
            theme.show(charts.stacked_top(top.rename(columns={"fire": "Fire Alert", "high": "High Confidence"}), height=330))

# ---------------- Baris 3: tree cover loss (tahunan, mengikuti tahun dari tanggal terpilih)
if tcl.empty:
    st.info("Data tree cover loss tidak tersedia.")
else:
    ty = views.pick_tcl_year(tcl, sel.year)
    d1, d2, d3 = st.columns([4.3, 3.3, 4.4])
    with d1:
        with st.container(key="card_tcl"):
            theme.card_title("Tree Cover Loss per Tahun", "Hektar · merah = akibat wildfire")
            ys = views.tcl_year_series(tcl, sc["ids"])
            if ys.empty:
                st.info("Tidak ada data TCL untuk wilayah ini di sumber data.")
            else:
                theme.show(charts.tcl_histogram(ys.rename(columns={"total": "Total TCL", "wildfire": "TCL akibat wildfire"}), height=290))
    with d2:
        with st.container(key="card_tclTop"):
            theme.card_title("Top 3 TCL Wildfire", f"{sc['prov']} · tahun {ty}")
            tp = tcl[tcl["id_wilayah"].isin(sc["prov_ids"]) & (tcl["tahun"] == ty) & views.is_wildfire(tcl["driver"])]
            tp = tp.groupby("id_wilayah")["tree_cover_loss"].sum().nlargest(3).reset_index()
            if tp.empty:
                st.info("Tidak ada TCL akibat wildfire.")
            else:
                tp["Kab/Kota"] = tp["id_wilayah"].map(nama)
                theme.show(charts.wildfire_bars(tp, height=290))
    with d3:
        with st.container(key="card_driver"):
            theme.card_title("Penyebab Kehilangan Tutupan Pohon", f"{sc['label']} · tahun {ty}")
            dr = (
                tcl[tcl["id_wilayah"].isin(sc["ids"]) & (tcl["tahun"] == ty)]
                .groupby("driver", as_index=False)["tree_cover_loss"]
                .sum()
                .sort_values("tree_cover_loss", ascending=False)
            )
            dr = dr[dr["tree_cover_loss"] > 0]
            if dr.empty:
                st.info("Tidak ada data penyebab.")
            else:
                g1, g2 = st.columns([1, 1.05])
                fig, colors = charts.donut(dr, height=250)
                with g1:
                    theme.show(fig)
                with g2:
                    st.write("")
                    theme.legend_list([(P.driver_label(n), c, views.fmt_ha(v)) for n, c, v in zip(dr["driver"], colors, dr["tree_cover_loss"])])

# ---------------- Baris 4: peta titik hotspot khusus tanggal terpilih
with st.container(key="card_map"):
    theme.card_title("Peta Titik Fire Alert", f"{plabel} · warna menurut tingkat confidence")
    if not data.table_exists("fact_hotspot"):
        st.info("Tabel `fact_hotspot` belum ada di database.")
    else:
        pts, total = data.load_hotspots(tuple(sc["ids"]), str(sel.date()), str(sel.date()))
        if pts.empty:
            st.info(f"Tidak ada titik fire alert pada {plabel} untuk wilayah ini.")
        else:
            pts["Confidence"] = pts["confidence"].map({"h": "High", "n": "Nominal", "l": "Low"}).fillna("Tidak diketahui")
            span = max(pts["latitude"].max() - pts["latitude"].min(), pts["longitude"].max() - pts["longitude"].min())
            fig = px.scatter_map(
                pts,
                lat="latitude",
                lon="longitude",
                color="Confidence",
                color_discrete_map={"High": P.HIGH, "Nominal": P.FIRE, "Low": "#EAB308"},
                category_orders={"Confidence": ["High", "Nominal", "Low"]},
                hover_data={"tanggal": True, "acq_time": True, "frp": ":.1f", "latitude": False, "longitude": False},
                center={"lat": float(pts["latitude"].mean()), "lon": float(pts["longitude"].mean())},
                zoom=views.zoom_for(span),
                map_style="carto-positron",
                height=540,
            )
            fig.update_traces(marker=dict(size=8, opacity=0.85))
            fig.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.85)"),
            )
            theme.show(fig)
            st.caption(f"Menampilkan {len(pts):,} dari {total:,} titik" + (" (dipilih yang FRP-nya tertinggi)." if total > len(pts) else "."))