import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from src import charts, data, theme, views
from src import palette as P
from src.forecasting import VAR_LABEL, compute_metrics
from src.ui import require_db, scope_filter

st.set_page_config(page_title="Forecasting", page_icon="🔮", layout="wide")
theme.apply_theme()
require_db()
theme.header(
    "Forecasting Lingkungan & Kebakaran Hutan",
    "Prakiraan fire alert, high confidence, suhu, curah hujan, dan kelembaban",
    "Eco-Monitor",
    overlap=True,
)

fc = data.load_forecast()
if fc is None:
    st.warning("Tabel forecast belum ada. Jalankan `forecasting.ipynb` terlebih dahulu.")
    st.stop()
if "high" not in set(fc["variabel"]):
    st.warning("Tabel forecast belum memuat *high confidence*. Jalankan ulang `forecasting.ipynb` (versi terbaru).")
    st.stop()

wil = data.load_wilayah()
hist_w = views.rain_per_day(data.drop_incomplete_last_month(data.load_monthly()))
fc_w = views.rain_per_day(views.monthly_wide(fc))

H_LABEL = {1: "30 hari (1 bulan)", 3: "3 bulan", 6: "6 bulan"}
max_h = int(fc["bulan"].nunique())
opts = [h for h in (1, 3, 6) if h <= max_h] or [max_h]

# ---------------- Filter
with st.container(key="filters"):
    _, f1, f2, f3 = st.columns([1.5, 1, 1, 1])
    sc = scope_filter(wil, f1, f2, key="fc", collapsed=True)
    H = f3.selectbox(
        "Periode forecast", opts,
        format_func=lambda h: H_LABEL.get(h, f"{h} bulan"),
        key="fc_h", label_visibility="collapsed",
    )
label_h = H_LABEL.get(H, f"{H} bulan")

hs_all = views.scope_monthly(hist_w, sc["ids"])                         # seluruh riwayat bulanan untuk ambang adaptif
hs = hs_all.tail(12)                                                    # aktual 12 bulan terakhir
fs = views.scope_monthly(fc_w, sc["ids"])
fs = fs[fs["bulan"].isin(sorted(fs["bulan"])[:H])].copy()
if fs.empty:
    st.info("Tidak ada forecast untuk cakupan ini.")
    st.stop()

# fire alert & high confidence adalah cacah kejadian -> bilangan bulat; high tidak melebihi total
fs["fire"] = fs["fire"].round(0)
fs["high"] = fs[["high", "fire"]].min(axis=1).round(0)
hs = hs.assign(fire=hs["fire"].round(0), high=hs["high"].round(0))

# ---------------- Hitung metrik KPI & status keamanan Fire Alert
t_mean, r_mean, h_mean = fs["temperature"].mean(), fs["rainfall"].mean(), fs["humidity"].mean()
fire_t, high_t = float(fs["fire"].sum()), float(fs["high"].sum())
fire_rate = fire_t / max(H, 1)
hist_rate = float(hs["fire"].mean()) if not hs.empty else None
fire_style, fire_th = views.fire_status(fire_rate, P.FIRE_LEVELS, hist_monthly=hs_all["fire"])
fire_delta = views.fmt_delta(fire_rate, hist_rate, "vs rata2 12 bln")
fire_sub = " · ".join(
    x for x in [
        fire_delta,
        f"High: {views.fmt_int(high_t)} ({views.pct(high_t, fire_t):.1f}%)",
    ] if x
)

st.caption(
    f"Cakupan: **{sc['label']}**"
    + ("" if sc["is_kota"] else " (agregat seluruh kab/kota)")
    + f" · Prakiraan {views.fmt_month(fs['bulan'].min(), False)} – {views.fmt_month(fs['bulan'].max(), False)}"
    + f" · Ambang status bulanan: Aman < {fire_th[0]:g}, Waspada {fire_th[0]:g}–{fire_th[1]:g}, Bahaya ≥ {fire_th[1]:g}"
)

# ---------------- Baris 1: kartu KPI (dengan garis mini aktual + prakiraan)
series = lambda c: list(hs[c]) + list(fs[c])
k1, k2, k3, k4 = st.columns(4)
with k1:
    style = views.temp_band(t_mean, P.TEMP_BANDS)
    theme.kpi_card("Suhu Rata-rata", f"{t_mean:.1f}", style["label"], style, series("temperature"), unit="°C")
with k2:
    theme.kpi_card("Curah Hujan", f"{r_mean:.1f}", f"Rata-rata prakiraan {label_h}", P.KPI["rain"], series("rainfall"), unit="mm/hari")
with k3:
    theme.kpi_card("Kelembaban", f"{h_mean:.1f}", f"Rata-rata prakiraan {label_h}", P.KPI["hum"], series("humidity"), unit="%")
with k4:
    theme.kpi_card(
        "Fire Alert", views.fmt_int(fire_t), fire_sub,
        fire_style, series("fire"), badge=fire_style["label"],
    )

# ---------------- Baris 2: fire alert dan high confidence (skala sendiri-sendiri)
c1, c2 = st.columns(2)
with c1:
    with st.container(key="card_ffire"):
        theme.card_title("Fire Alert", "Aktual 12 bulan terakhir dan prakiraan (putus-putus)")
        theme.show(charts.hist_forecast(hs, fs, [("fire", "Fire alert", P.FIRE, "%{y:,.0f}")], height=280, legend=False))
with c2:
    with st.container(key="card_fhigh"):
        theme.card_title("High Confidence", "Aktual 12 bulan terakhir dan prakiraan (putus-putus)")
        theme.show(charts.hist_forecast(hs, fs, [("high", "High confidence", P.HIGH, "%{y:,.0f}")], height=280, legend=False))

# ---------------- Baris 3: aktual vs prediksi (uji akurasi) + ringkasan
BT_VARS = {
    "fire": ("Fire alert", P.FIRE, "%{y:,.0f}", "{:,.0f}"),
    "high": ("High confidence", P.HIGH, "%{y:,.0f}", "{:,.0f}"),
    "temperature": ("Suhu", "#F28C28", "%{y:.1f} °C", "{:.2f}"),
    "rainfall": ("Curah hujan", P.RAIN, "%{y:.1f} mm/hari", "{:.2f}"),
    "humidity": ("Kelembaban", P.HUM, "%{y:.1f} %", "{:.2f}"),
}
r1, r2 = st.columns([2, 1])
with r1:
    with st.container(key="card_bt"):
        a, b = st.columns([1.3, 1])
        with a:
            theme.card_title("Aktual vs Prediksi", "Uji akurasi walk-forward: tiap bulan diprediksi 1 bulan ke depan (6 bulan terakhir)")
        with b:
            bv = st.selectbox("Variabel", list(BT_VARS), format_func=lambda k: BT_VARS[k][0], key="fc_bv", label_visibility="collapsed")
        bt = data.load_backtest()
        sb = views.scope_backtest(bt, sc["ids"], bv) if bt is not None else None
        if sb is None or sb.empty:
            st.info("Data uji akurasi belum ada. Jalankan ulang `forecasting.ipynb` (versi terbaru) untuk membuat tabel `forecast_backtest`.")
        else:
            nm, color, tpl, _ = BT_VARS[bv]
            theme.show(charts.backtest_chart(sb, nm, color, tpl, height=270))
with r2:
    with st.container(key="card_sum"):
        theme.card_title("Ringkasan", f"Prakiraan {label_h} ke depan")
        theme.lead(
            f"Hasil forecasting untuk <b>{label_h}</b> ke depan berstatus <b>{fire_style['label']}</b> "
            f"(rata-rata <b>{fire_rate:,.1f}/bulan</b>) dengan <b class='hi'>{views.fmt_int(high_t)}</b> "
            f"high confidence dari <b>{views.fmt_int(fire_t)}</b> total fire alert "
            f"(<b>{views.pct(high_t, fire_t):.1f}%</b>)."
        )
        if sb is not None and not sb.empty:
            mae, rmse, akurasi = compute_metrics(sb["aktual"], sb["prediksi"])
            f = BT_VARS[bv][3]
            theme.chips([("MAE", f.format(mae)), ("Akurasi", f"{akurasi:.1f}%" if akurasi == akurasi else "n/a"), ("RMSE", f.format(rmse))])
            mdl = bt[bt["id_wilayah"].isin(sc["ids"]) & (bt["variabel"] == bv)].groupby("model")["id_wilayah"].nunique()
            st.caption(
                f"Akurasi {BT_VARS[bv][0].lower()} pada {len(sb)} bulan uji. Model: "
                + ", ".join(f"{k} ({v} kab/kota)" for k, v in mdl.items())
                + ". Akurasi = 100 − WAPE (total selisih absolut dibanding total aktual)."
            )

# ---------------- Baris 4: tren iklim (di bawah, terlihat setelah di-scroll)
i1, i2, i3 = st.columns(3)
for col, key, title, color, tpl in [
    (i1, "temperature", "Suhu", "#F28C28", "%{y:.1f} °C"),
    (i2, "rainfall", "Curah Hujan", P.RAIN, "%{y:.1f} mm/hari"),
    (i3, "humidity", "Kelembaban", P.HUM, "%{y:.1f} %"),
]:
    with col:
        with st.container(key=f"card_c_{key}"):
            theme.card_title(title, {"temperature": "°C", "rainfall": "mm/hari (rata-rata)", "humidity": "%"}[key])
            theme.show(charts.hist_forecast(hs, fs, [(key, title, color, tpl)], height=240, legend=False))

# ---------------- Baris 5: tabel bulanan
with st.container(key="card_table"):
    theme.card_title("Tabel prakiraan bulanan", f"{label_h} ke depan")
    tbl = fs.assign(
        Bulan=fs["bulan"].map(views.fmt_month),
        Status=fs["fire"].map(lambda v: views.fire_status(v, P.FIRE_LEVELS, thresholds=fire_th)[0]["label"]),
    ).rename(columns={
        "fire": "Fire Alert",
        "high": "High Confidence",
        "temperature": "Rata-rata Suhu (°C)",
        "rainfall": "Rata-rata Curah Hujan (mm/hari)",
        "humidity": "Rata-rata Kelembaban (%)",
    })
    tbl = tbl[[
        "Bulan", "Status", "Fire Alert", "High Confidence",
        "Rata-rata Suhu (°C)", "Rata-rata Curah Hujan (mm/hari)", "Rata-rata Kelembaban (%)",
    ]]
    tbl[["Fire Alert", "High Confidence"]] = tbl[["Fire Alert", "High Confidence"]].astype(int)
    st.dataframe(
        tbl,
        hide_index=True,
        column_config={
            "Fire Alert": st.column_config.NumberColumn(format="%d"),
            "High Confidence": st.column_config.NumberColumn(format="%d"),
            "Rata-rata Suhu (°C)": st.column_config.NumberColumn(format="%.1f"),
            "Rata-rata Curah Hujan (mm/hari)": st.column_config.NumberColumn(format="%.1f"),
            "Rata-rata Kelembaban (%)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

# ---------------- Baris 6: peta prakiraan per kab/kota (paling bawah)
with st.container(key="card_map"):
    theme.card_title(f"Peta prakiraan fire alert · {sc['prov']}", f"Total prakiraan {label_h} ke depan per kab/kota")
    geo = data.load_geojson(tuple(sc["prov_ids"]))
    if geo is None:
        st.info("Peta belum tersedia: `dim_wilayah` belum memiliki kolom geometry. Jalankan `etl_ke_db.ipynb`.")
    else:
        months = sorted(fc_w["bulan"].unique())[:H]
        m = fc_w[fc_w["id_wilayah"].isin(sc["prov_ids"]) & fc_w["bulan"].isin(months)]
        mp = m.groupby("id_wilayah").agg(
            fire=("fire", "sum"),
            high=("high", "sum"),
            temperature=("temperature", "mean"),
            rainfall=("rainfall", "mean"),
            humidity=("humidity", "mean"),
        ).reset_index()
        mp["fire"], mp["high"] = mp["fire"].round(0), mp[["high", "fire"]].min(axis=1).round(0)
        mp["kota"] = mp["id_wilayah"].map(wil.set_index("id_wilayah")["KOTA"])
        theme.show(charts.choropleth(mp, geo, height=520))
        st.caption("Warna menunjukkan total prakiraan fire alert; arahkan kursor untuk melihat high confidence dan iklim tiap kab/kota.")