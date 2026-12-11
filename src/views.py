"""Fungsi olah data murni (tanpa Streamlit) untuk dashboard: agregasi per cakupan, TCL, narasi."""
import numpy as np
import pandas as pd

CLIM = ["temperature", "rainfall", "humidity"]


# ---------------- data harian / bulanan historis
def scope_daily(daily, ids):
    """Gabungkan kab/kota terpilih per hari: fire & high dijumlah; iklim dirata-rata antar kab/kota."""
    d = daily[daily["id_wilayah"].isin(ids)]
    return (d.groupby("tanggal")
             .agg(fire=("fire", "sum"), high=("high", "sum"), temperature=("temperature", "mean"),
                  rainfall=("rainfall", "mean"), humidity=("humidity", "mean")).reset_index())


def to_monthly(sd):
    """Dari hasil scope_daily -> bulanan: fire & high dijumlah; suhu & kelembaban dirata-rata; hujan dijumlah (mm/bulan)."""
    m = sd.assign(bulan=sd["tanggal"].dt.to_period("M").dt.to_timestamp())
    return m.groupby("bulan", as_index=False).agg(
        fire=("fire", "sum"), high=("high", "sum"), temperature=("temperature", "mean"),
        rainfall=("rainfall", "sum"), humidity=("humidity", "mean"))


def heat_matrix(monthly):
    """Matriks tahun x bulan (1..12) berisi fire alert; bulan tanpa data = NaN."""
    m = monthly.assign(t=monthly["bulan"].dt.year, b=monthly["bulan"].dt.month)
    return m.pivot_table(index="t", columns="b", values="fire", aggfunc="sum").reindex(columns=range(1, 13))


def scope_backtest(bt, ids, var):
    """Aktual vs prediksi uji (backtest) pada cakupan terpilih. fire/high dijumlah; iklim dirata-rata (hujan -> mm/hari)."""
    d = bt[bt["id_wilayah"].isin(ids) & (bt["variabel"] == var)].copy()
    if var == "rainfall":
        dim = d["bulan"].dt.days_in_month
        d["aktual"], d["prediksi"] = d["aktual"] / dim, d["prediksi"] / dim
    how = "sum" if var in ("fire", "high") else "mean"
    return d.groupby("bulan").agg(aktual=("aktual", how), prediksi=("prediksi", how)).reset_index().sort_values("bulan")


def top_wilayah(daily, ids, start, end, n=3):
    d = daily[daily["id_wilayah"].isin(ids) & daily["tanggal"].between(start, end)]
    g = d.groupby("id_wilayah")[["fire", "high"]].sum().reset_index()
    return g.nlargest(n, "fire")


# ---------------- tree cover loss
def is_wildfire(driver):
    return driver.astype(str).str.contains("wildfire", case=False, na=False)


def pick_tcl_year(tcl, year):
    """Tahun TCL terakhir yang <= tahun terpilih (jika semuanya lebih baru, pakai tahun terawal)."""
    years = sorted(int(y) for y in tcl["tahun"].unique())
    le = [y for y in years if y <= year]
    return le[-1] if le else years[0]


def tcl_year_series(tcl, ids):
    d = tcl[tcl["id_wilayah"].isin(ids)]
    total = d.groupby("tahun")["tree_cover_loss"].sum().rename("total")
    wild = d[is_wildfire(d["driver"])].groupby("tahun")["tree_cover_loss"].sum().rename("wildfire")
    return pd.concat([total, wild], axis=1).fillna(0.0).sort_index().reset_index()


# ---------------- forecast / bulanan
def monthly_wide(fc_long):
    """Tabel forecast (long) -> wide: id_wilayah, bulan, fire, high, temperature, rainfall, humidity."""
    w = fc_long.pivot_table(index=["id_wilayah", "bulan"], columns="variabel", values="nilai").reset_index()
    w.columns.name = None
    return w


def rain_per_day(df):
    """Curah hujan bulanan (mm/bulan) -> rata-rata mm/hari."""
    out = df.copy()
    out["rainfall"] = out["rainfall"] / out["bulan"].dt.days_in_month
    return out


def scope_monthly(wide, ids):
    d = wide[wide["id_wilayah"].isin(ids)]
    return (d.groupby("bulan")
             .agg(fire=("fire", "sum"), high=("high", "sum"), temperature=("temperature", "mean"),
                  rainfall=("rainfall", "mean"), humidity=("humidity", "mean")).reset_index().sort_values("bulan"))


# ---------------- narasi
def pct(part, whole):
    return float(part) / float(whole) * 100 if whole else 0.0


def forecast_summary(label, high, fire):
    return (f"Hasil forecasting untuk **{label}** ke depan menunjukkan **{high:,.0f}** high confidence "
            f"dari **{fire:,.0f}** total fire alert. Dengan perbandingan **{pct(high, fire):.1f}%** "
            f"high confidence dari total fire alert.")


def ranking_text(res, names, weights, crit_labels, keys, level, n, with_list=True):
    """Penjelasan hasil ranking. res: hasil saw() (terurut); names: Series/dict index -> nama tampilan."""
    top = res.head(n)
    nm = [names[i] for i in top.index]
    sk = top["skor"].tolist()
    first = top.iloc[0]
    contrib = {lab: first[f"r_{k}"] * w for k, lab, w in zip(keys, crit_labels, weights)}
    main = max(contrib, key=contrib.get)
    s = f"Berdasarkan perangkingan AHP–SAW, {level} yang perlu diprioritaskan adalah **{nm[0]}** dengan skor **{sk[0]:.3f}**"
    if len(nm) > 1:
        s += f", diikuti **{nm[1]}** ({sk[1]:.3f})"
    if len(nm) > 2:
        s += f" dan **{nm[2]}** ({sk[2]:.3f})"
    s += f". Faktor yang paling besar menyumbang skor {nm[0]} adalah *{main}*."
    if with_list:
        s += "\n\n" + "\n".join(f"{i}. {a} — {b:.3f}" for i, (a, b) in enumerate(zip(nm, sk), 1))
    return s


def zoom_for(span_deg):
    """Zoom peta dari rentang koordinat (derajat)."""
    for lim, z in [(0.2, 10), (0.5, 9), (1, 8), (2, 7), (4, 6), (8, 5), (16, 4)]:
        if span_deg < lim:
            return z
    return 3


# ---------------- format tampilan (bahasa Indonesia) ----------------
BULAN_FULL = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
BULAN_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def fmt_date(ts):
    return f"{ts.day:02d} {BULAN_SHORT[ts.month - 1]} {ts.year}"


def fmt_month(ts, full=True):
    return f"{BULAN_FULL[ts.month - 1] if full else BULAN_SHORT[ts.month - 1]} {ts.year}"


def fmt_int(v):
    return "–" if v is None or v != v else f"{v:,.0f}"


def _two_sig(x):
    return f"{x:.0f}" if x >= 10 else (f"{x:.1f}" if x >= 1 else f"{x:.2f}")


def fmt_ha(v):
    """Hektar -> teks ringkas: 970 kha, 4.4 Mha, 42 ha."""
    if v is None or v != v:
        return "–"
    v = float(v)
    if v >= 1e6:
        return f"{_two_sig(v / 1e6)} Mha"
    if v >= 1e3:
        return f"{_two_sig(v / 1e3)} kha"
    return f"{v:,.0f} ha"


def temp_band(v, bands):
    """Pilih gaya kartu (dict: bg, shadow, spark, label) untuk suhu v dari daftar [(batas_atas, gaya), ...]."""
    for hi, style in bands:
        if v < hi:
            return style
    return bands[-1][1]

def fire_daily_status(fire, high=0.0, is_kota=True, levels=None):
    """Status bahaya harian Fire Alert + High Confidence (Kab/Kota vs Provinsi).
    Mengambil tingkat risiko tertinggi di antara total fire alert dan high confidence."""
    f = 0.0 if (fire is None or fire != fire) else float(fire)
    h = 0.0 if (high is None or high != high) else float(high)

    if is_kota:
        # Kab/Kota -> High confidence: 0-1 Aman, 2-6 Waspada, 7-13 Bahaya, >13 Ekstrem
        #             Total fire alert: 0-2 Aman, 3-10 Waspada, 11-25 Bahaya, >25 Ekstrem
        if f > 25 or h > 13:
            key = "ekstrem"
        elif f >= 11 or h >= 7:
            key = "bahaya"
        elif f >= 3 or h >= 2:
            key = "waspada"
        else:
            key = "aman"
    else:
        # Provinsi -> High confidence: <20 Aman, 20-50 Waspada, 51-100 Bahaya, >100 Ekstrem
        #             Total fire alert: <=25 Aman, 26-75 Waspada, 76-150 Bahaya, >150 Ekstrem
        if f > 150 or h > 100:
            key = "ekstrem"
        elif f >= 76 or h >= 51:
            key = "bahaya"
        elif f >= 26 or h >= 20:
            key = "waspada"
        else:
            key = "aman"

    return levels[key]

def fire_thresholds(hist_monthly, low_floor=5.0, high_floor=15.0):
    """Ambang bulanan adaptif (batas_waspada, batas_bahaya) dari riwayat bulan aktif wilayah."""
    s = pd.Series(hist_monthly, dtype="float64").dropna()
    pos = s[s > 0]
    if len(pos) < 3:
        return (float(low_floor), float(high_floor))
    low = max(float(low_floor), float(pos.quantile(0.40)))
    high = max(float(high_floor), float(pos.quantile(0.75)), low * 1.5)
    return (round(low, 1), round(high, 1))


def fire_status(val_per_month, bands, hist_monthly=None, thresholds=None):
    """Pilih status keamanan Fire Alert (hijau -> kuning -> merah). Return: (style_dict, (batas_waspada, batas_bahaya))."""
    low_max, high_max = (
        thresholds if thresholds is not None
        else fire_thresholds(hist_monthly if hist_monthly is not None else [])
    )
    v = 0.0 if (val_per_month is None or val_per_month != val_per_month) else float(val_per_month)
    if v <= 0 or v < low_max:
        return bands["aman"], (low_max, high_max)
    if v < high_max:
        return bands["waspada"], (low_max, high_max)
    return bands["bahaya"], (low_max, high_max)


def fmt_delta(cur, prev, suffix=""):
    """Format perubahan KPI vs periode pembanding, mis. '▲ +18.4% vs bln lalu'."""
    if prev is None or prev != prev or cur is None or cur != cur:
        return ""
    cur, prev = float(cur), float(prev)
    tail = f" {suffix}" if suffix else ""
    if prev == 0:
        return f"▬ 0%{tail}" if cur == 0 else f"▲ +{fmt_int(cur)} (sblmnya 0)"
    pct_chg = (cur - prev) / prev * 100.0
    if pct_chg > 0.5:
        return f"▲ +{pct_chg:.1f}%{tail}"
    if pct_chg < -0.5:
        return f"▼ {pct_chg:.1f}%{tail}"
    return f"▬ 0.0%{tail}"

def sparkline_path(values, w=120, h=56, pad=6):
    """Jalur SVG garis mini yang dihaluskan dari deret nilai (kosong bila < 2 titik)."""
    v = [float(x) for x in values if x == x]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1.0
    pts = [(pad + i * (w - 2 * pad) / (len(v) - 1), h - pad - (x - lo) / span * (h - 2 * pad)) for i, x in enumerate(v)]
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(1, len(pts) - 1):
        mx, my = (pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2
        d += f" Q{pts[i][0]:.1f},{pts[i][1]:.1f} {mx:.1f},{my:.1f}"
    return d + f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"


def month_ticks(dates, max_ticks=8):
    """Tick sumbu-x bulanan berbahasa Indonesia. Riwayat panjang -> tampil tahun saja."""
    d = list(dates)
    if len(d) > 30:
        yrs = [t for t in d if t.month == 1]
        step = max(1, -(-len(yrs) // max_ticks))
        yrs = yrs[::step]
        return yrs, [str(t.year) for t in yrs]
    step = max(1, -(-len(d) // max_ticks))
    sel = d[::step]
    return sel, [f"{BULAN_SHORT[t.month - 1]} '{str(t.year)[2:]}" for t in sel]


def day_ticks(dates, max_ticks=7):
    d = list(dates)
    step = max(1, -(-len(d) // max_ticks))
    sel = d[::step]
    return sel, [f"{t.day} {BULAN_SHORT[t.month - 1]}" for t in sel]
