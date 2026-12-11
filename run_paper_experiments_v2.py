import os
import time
import sqlite3
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    roc_auc_score,
    average_precision_score,
    f1_score,
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI UTAMA
# ==============================================================================
DB_PATH = "output_dw/dw_fire_tcl.db"
OUT_DIR = "paper_outputs_v2"
os.makedirs(OUT_DIR, exist_ok=True)

N_ORIGINS = 36  # 36 bulan berturut-turut (3 siklus musiman penuh, termasuk El Nino 2023)

MANUAL_MAP = {
    "date": None,
    "year": None,
    "month": None,
    "province": None,
    "regency": None,
    "fire_hc": None,
    "rain": None,
    "temp": None,
    "rh": None,
}


# ==============================================================================
# 1. PEMUATAN DATA & KALKULASI VPD FISIK
# ==============================================================================
def pick_col(cols, keywords, manual_val=None):
    if manual_val:
        if manual_val in cols:
            return manual_val
        raise ValueError(f"Kolom manual '{manual_val}' tidak ditemukan di: {cols}")
    cols_lower = {c.lower(): c for c in cols}
    for kw in keywords:
        for cl, orig in cols_lower.items():
            if kw in cl:
                return orig
    return None


def load_monthly_data(db_path):
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database tidak ditemukan di '{db_path}'.")

    conn = sqlite3.connect(db_path)
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table';", conn
    )["name"].tolist()

    fact_table = next((t for t in tables if "fact" in t.lower()), tables[0])
    df = pd.read_sql_query(f"SELECT * FROM '{fact_table}';", conn)

    for t in tables:
        if t == fact_table:
            continue
        dim_df = pd.read_sql_query(f"SELECT * FROM '{t}';", conn)
        common_keys = [c for c in df.columns if c in dim_df.columns]
        if common_keys:
            key = common_keys[0]
            new_cols = [c for c in dim_df.columns if c not in df.columns or c == key]
            df = df.merge(dim_df[new_cols].drop_duplicates(subset=[key]), on=key, how="left")
    conn.close()

    cols = df.columns.tolist()
    c_date = pick_col(cols, ["tanggal", "date", "waktu_full"], MANUAL_MAP["date"])
    c_year = pick_col(cols, ["tahun", "year"], MANUAL_MAP["year"])
    c_month = pick_col(cols, ["bulan", "month"], MANUAL_MAP["month"])
    c_prov = pick_col(cols, ["provinsi", "province", "prov"], MANUAL_MAP["province"])
    c_reg = pick_col(cols, ["kabupaten", "kota", "wilayah", "regency", "district"], MANUAL_MAP["regency"])
    c_fire = pick_col(cols, ["high_conf", "high_confidence", "hc", "fire_alert", "hotspot"], MANUAL_MAP["fire_hc"])
    c_rain = pick_col(cols, ["prectot", "hujan", "rain", "precip"], MANUAL_MAP["rain"])
    c_temp = pick_col(cols, ["t2m", "suhu", "temp"], MANUAL_MAP["temp"])
    c_rh = pick_col(cols, ["rh2m", "kelembap", "kelembab", "humid", "rh"], MANUAL_MAP["rh"])

    if c_year and c_month:
        df["ym"] = pd.to_datetime(dict(year=df[c_year].astype(int), month=df[c_month].astype(int), day=1))
    elif c_date:
        df["ym"] = pd.to_datetime(df[c_date]).dt.to_period("M").dt.to_timestamp()
    else:
        raise ValueError("Kolom tanggal/tahun-bulan tidak ditemukan.")

    if c_prov is None:
        df["provinsi_std"] = "Kalimantan"
        c_prov = "provinsi_std"

    monthly = (
        df.groupby([c_prov, c_reg, "ym"], as_index=False)
        .agg(
            fire_hc=(c_fire, "sum"),
            rain=(c_rain, "sum"),
            temp=(c_temp, "mean"),
            rh=(c_rh, "mean"),
        )
        .rename(columns={c_prov: "provinsi", c_reg: "kabupaten"})
    )

    monthly = monthly.sort_values(["provinsi", "kabupaten", "ym"]).reset_index(drop=True)
    monthly["fire_hc"] = np.maximum(0.0, monthly["fire_hc"].astype(float))
    monthly["year"] = monthly["ym"].dt.year
    monthly["month"] = monthly["ym"].dt.month

    # Vapor Pressure Deficit (kPa) via rumus fisik Tetens (zero leakage)
    es = 0.6108 * np.exp((17.27 * monthly["temp"]) / (monthly["temp"] + 237.3))
    monthly["vpd"] = np.maximum(0.0, es * (1.0 - np.clip(monthly["rh"], 0.0, 100.0) / 100.0))

    print(
        f"Data siap: {len(monthly):,} obs | {monthly['kabupaten'].nunique()} kab/kota | "
        f"{monthly['ym'].min().strftime('%Y-%m')} s.d. {monthly['ym'].max().strftime('%Y-%m')}"
    )
    return monthly


# ==============================================================================
# 2. DIAGNOSTIK MUSIMAN & ANOMALI SUHU (DESEASONALIZED)
# ==============================================================================
def run_seasonal_diagnostics(monthly):
    print("\n[DIAGNOSTIK 1] Menganalisis profil musiman 12 bulan & korelasi anomali (deseasonalized)...")
    clim_12m = (
        monthly.groupby("month", as_index=False)
        .agg(
            mean_fire=("fire_hc", "mean"),
            total_fire=("fire_hc", "sum"),
            mean_rain=("rain", "mean"),
            mean_temp=("temp", "mean"),
            mean_rh=("rh", "mean"),
            mean_vpd=("vpd", "mean"),
        )
    )
    clim_12m.to_csv(os.path.join(OUT_DIR, "diag1_monthly_climatology.csv"), index=False)

    # Hitung anomali non-musiman (kurangi rata-rata bulan kalender per kabupaten)
    df_a = monthly.copy()
    for col in ["fire_hc", "rain", "temp", "rh", "vpd"]:
        df_a[f"{col}_anom"] = df_a[col] - df_a.groupby(["kabupaten", "month"])[col].transform("mean")

    # Korelasi Spearman pada data mentah vs data anomali (lag 0..2) tingkat provinsi
    prov_raw = (
        df_a.groupby(["provinsi", "ym"], as_index=False)
        .agg(
            fire_hc=("fire_hc", "sum"),
            fire_anom=("fire_hc_anom", "sum"),
            rain=("rain", "mean"),
            rain_anom=("rain_anom", "mean"),
            temp=("temp", "mean"),
            temp_anom=("temp_anom", "mean"),
            rh=("rh", "mean"),
            rh_anom=("rh_anom", "mean"),
            vpd=("vpd", "mean"),
            vpd_anom=("vpd_anom", "mean"),
        )
        .sort_values(["provinsi", "ym"])
    )

    rows = []
    for var in ["rain", "rh", "temp", "vpd"]:
        for lag in [0, 1, 2]:
            rhos_raw, rhos_anom = [], []
            for _, g in prov_raw.groupby("provinsi"):
                g = g.sort_values("ym")
                v1 = pd.DataFrame({"x": g[var].shift(lag), "y": g["fire_hc"]}).dropna()
                v2 = pd.DataFrame({"x": g[f"{var}_anom"].shift(lag), "y": g["fire_anom"]}).dropna()
                r1, _ = spearmanr(v1["x"], v1["y"])
                r2, _ = spearmanr(v2["x"], v2["y"])
                rhos_raw.append(r1)
                rhos_anom.append(r2)
            rows.append(
                {
                    "variable": var,
                    "lag": lag,
                    "median_rho_raw": float(np.median(rhos_raw)),
                    "median_rho_deseasonalized": float(np.median(rhos_anom)),
                    "kalteng_rho_raw": float(rhos_raw[2]) if len(rhos_raw) > 2 else np.nan,
                    "kalteng_rho_deseasonalized": float(rhos_anom[2]) if len(rhos_anom) > 2 else np.nan,
                }
            )
    df_anom_corr = pd.DataFrame(rows)
    df_anom_corr.to_csv(os.path.join(OUT_DIR, "diag1_raw_vs_deseasonalized_corr.csv"), index=False)

    # Plot profil musiman 12 bulan (menjelaskan efek muson pada suhu)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    months = clim_12m["month"].values
    m_labels = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

    panels = [
        ("mean_rain", "Curah Hujan Rata-rata (mm/bln)", "#2980b9"),
        ("mean_rh", "Kelembapan Relatif Rata-rata (%)", "#16a085"),
        ("mean_temp", "Suhu Rata-rata T2M (°C)", "#e67e22"),
        ("mean_vpd", "Vapor Pressure Deficit / VPD (kPa)", "#8e44ad"),
    ]
    for ax, (col, ylabel, color) in zip(axes.ravel(), panels):
        ax.bar(months, clim_12m["mean_fire"], color="#e74c3c", alpha=0.35, label="Rata-rata Fire Alert")
        ax.set_ylabel("Rata-rata Fire Alert / Kab", color="#c0392b", fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(months, clim_12m[col], color=color, marker="o", lw=2.3, label=ylabel)
        ax2.set_ylabel(ylabel, color=color, fontsize=9, fontweight="bold")
        ax.set_xticks(months)
        ax.set_xticklabels(m_labels)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(f"Siklus Musiman: Fire Alert vs {ylabel.split(' (')[0]}", fontsize=10, fontweight="bold")

    fig.suptitle("Profil Klimatologi Bulanan Kalimantan (2012–2026): Mengapa Suhu Rata-rata Berlawanan Fase", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_v2_1_seasonal_climatology.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return clim_12m, df_anom_corr


# ==============================================================================
# 3. FITUR PANEL & METRIK EVALUASI
# ==============================================================================
def build_panel_features(monthly):
    df = monthly.copy().sort_values(["provinsi", "kabupaten", "ym"]).reset_index(drop=True)
    df["kab_id"] = df["kabupaten"].astype("category").cat.codes.astype(float)
    prov_dummies = pd.get_dummies(df["provinsi"], prefix="prov", dtype=float)
    df = pd.concat([df, prov_dummies], axis=1)
    prov_cols = prov_dummies.columns.tolist()

    groups = []
    for _, g in df.groupby(["provinsi", "kabupaten"], sort=False):
        g = g.sort_values("ym").copy()
        for k in [0, 1, 2, 5, 11]:
            g[f"fire_t_minus_{k}"] = g["fire_hc"].shift(k)
        g["fire_roll3"] = g["fire_hc"].rolling(3).mean()
        g["fire_roll12"] = g["fire_hc"].rolling(12).mean()

        for k in [0, 1, 2]:
            g[f"rain_t_minus_{k}"] = g["rain"].shift(k)
            g[f"rh_t_minus_{k}"] = g["rh"].shift(k)
            g[f"temp_t_minus_{k}"] = g["temp"].shift(k)
            g[f"vpd_t_minus_{k}"] = g["vpd"].shift(k)

        g["rain_cum2m"] = g["rain"].rolling(2).sum()
        g["rain_cum3m"] = g["rain"].rolling(3).sum()
        g["rh_roll3m"] = g["rh"].rolling(3).mean()
        g["temp_roll3m"] = g["temp"].rolling(3).mean()
        g["vpd_roll3m"] = g["vpd"].rolling(3).mean()
        groups.append(g)

    df = pd.concat(groups, ignore_index=True)

    uni_cols = [
        "kab_id",
        "fire_t_minus_0", "fire_t_minus_1", "fire_t_minus_2",
        "fire_t_minus_5", "fire_t_minus_11",
        "fire_roll3", "fire_roll12",
        "target_sin_m", "target_cos_m",
    ] + prov_cols

    clim_feats = [
        "rain_t_minus_0", "rain_t_minus_1", "rain_t_minus_2",
        "rh_t_minus_0", "rh_t_minus_1", "rh_t_minus_2",
        "temp_t_minus_0", "temp_t_minus_1", "temp_t_minus_2",
        "vpd_t_minus_0", "vpd_t_minus_1", "vpd_t_minus_2",
        "rain_cum2m", "rain_cum3m", "rh_roll3m", "temp_roll3m", "vpd_roll3m",
    ]
    return df, uni_cols, uni_cols + clim_feats


def reg_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else np.nan
    return rmse, mae, rmsle, wape


def ew_metrics(y_true, y_pred, threshold):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    y_bin = (y_true >= threshold).astype(int)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return np.nan, np.nan, np.nan, np.nan
    roc = float(roc_auc_score(y_bin, y_pred))
    pr = float(average_precision_score(y_bin, y_pred))
    f1_direct = float(f1_score(y_bin, (y_pred >= threshold).astype(int), zero_division=0))

    # Recall@Top10%: proporsi kejadian krisis yang tertangkap pada 10% prediksi tertinggi
    k = max(1, int(np.ceil(0.10 * len(y_pred))))
    top_idx = np.argsort(y_pred)[-k:]
    recall_top10 = float(y_bin[top_idx].sum() / y_bin.sum())
    return roc, pr, f1_direct, recall_top10


def safe_wilcoxon(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    mask = np.isfinite(diff)
    diff = diff[mask]
    if len(diff) < 5 or np.allclose(diff, 0.0):
        return np.nan
    try:
        _, pval = wilcoxon(diff)
        return float(pval)
    except Exception:
        return np.nan


# ==============================================================================
# 4. EKSPERIMEN 2 UPGRADE: 36-ORIGIN ROLLING BACKTEST (LOG1P vs TWEEDIE)
# ==============================================================================
def run_exp2_upgraded(monthly):
    print(f"\n[EKSPERIMEN 2 UPGRADE] Rolling Backtest {N_ORIGINS} origins x 6 horizons (Log1p vs Tweedie)...")
    t0 = time.time()
    panel, uni_cols, clim_cols = build_panel_features(monthly)

    max_ym = panel["ym"].max()
    last_origin = (max_ym - pd.DateOffset(months=6)).to_period("M").to_timestamp()
    all_valid_origins = sorted([o for o in panel["ym"].unique() if o <= last_origin])
    origins = [pd.Timestamp(o) for o in all_valid_origins[-N_ORIGINS:]]
    print(f"Rentang origins ({len(origins)} bulan): {origins[0].strftime('%Y-%m')} s.d. {origins[-1].strftime('%Y-%m')}")

    base_params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    preds_all = []
    for h in range(1, 7):
        th = time.time()
        df_h = panel.copy()
        df_h["target_y"] = df_h.groupby(["provinsi", "kabupaten"])["fire_hc"].shift(-h)
        df_h["target_ym"] = df_h.groupby(["provinsi", "kabupaten"])["ym"].shift(-h)
        df_h = df_h.dropna(subset=["target_y", "target_ym"]).copy()

        t_month = df_h["target_ym"].dt.month
        df_h["target_sin_m"] = np.sin(2 * np.pi * t_month / 12.0)
        df_h["target_cos_m"] = np.cos(2 * np.pi * t_month / 12.0)
        df_h = df_h.dropna(subset=clim_cols + ["target_y"])

        for origin in origins:
            train = df_h[df_h["target_ym"] <= origin]
            test = df_h[df_h["ym"] == origin]
            if len(train) < 300 or len(test) == 0:
                continue

            X_tr_u = train[uni_cols].values.astype(np.float32)
            X_te_u = test[uni_cols].values.astype(np.float32)
            X_tr_c = train[clim_cols].values.astype(np.float32)
            X_te_c = test[clim_cols].values.astype(np.float32)

            y_tr_raw = np.maximum(0.0, train["target_y"].values.astype(np.float32))
            y_tr_log = np.log1p(y_tr_raw)

            # 1) Univariate Log1p
            m_ul = xgb.XGBRegressor(objective="reg:squarederror", **base_params)
            m_ul.fit(X_tr_u, y_tr_log)
            p_ul = np.maximum(0.0, np.expm1(m_ul.predict(X_te_u)))

            # 2) Climate-Lag Log1p
            m_cl = xgb.XGBRegressor(objective="reg:squarederror", **base_params)
            m_cl.fit(X_tr_c, y_tr_log)
            p_cl = np.maximum(0.0, np.expm1(m_cl.predict(X_te_c)))

            # 3) Univariate Tweedie (Compound Poisson-Gamma, p=1.5)
            m_ut = xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.5, **base_params)
            m_ut.fit(X_tr_u, y_tr_raw)
            p_ut = np.maximum(0.0, m_ut.predict(X_te_u))

            # 4) Climate-Lag Tweedie
            m_ct = xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.5, **base_params)
            m_ct.fit(X_tr_c, y_tr_raw)
            p_ct = np.maximum(0.0, m_ct.predict(X_te_c))

            n_te = len(test)
            o_str = origin.strftime("%Y-%m")
            t_strs = test["target_ym"].dt.strftime("%Y-%m").values
            provs = test["provinsi"].values
            kabs = test["kabupaten"].values
            y_te = test["target_y"].values

            for i in range(n_te):
                preds_all.append(
                    (
                        o_str, t_strs[i], h, provs[i], kabs[i], float(y_te[i]),
                        float(p_ul[i]), float(p_cl[i]), float(p_ut[i]), float(p_ct[i]),
                    )
                )
        print(f"  Selesai horizon h={h} ({time.time() - th:.1f} detik)")

    df_preds = pd.DataFrame(
        preds_all,
        columns=[
            "origin", "target_ym", "horizon", "provinsi", "kabupaten", "y_true",
            "pred_uni_log1p", "pred_clim_log1p", "pred_uni_tweedie", "pred_clim_tweedie",
        ],
    )
    df_preds.to_csv(os.path.join(OUT_DIR, "exp2_v2_predictions_36origins.csv"), index=False)
    print(f"Total waktu backtest: {time.time() - t0:.1f} detik ({len(df_preds):,} prediksi)")

    # --- A. Ringkasan Regresi per Horizon + Uji Wilcoxon antar-Origin ---
    models_map = [
        ("Uni_Log1p", "pred_uni_log1p"),
        ("Clim_Log1p", "pred_clim_log1p"),
        ("Uni_Tweedie", "pred_uni_tweedie"),
        ("Clim_Tweedie", "pred_clim_tweedie"),
    ]

    reg_rows = []
    sig_rows = []
    for h_key in list(range(1, 7)) + ["Overall"]:
        sub = df_preds if h_key == "Overall" else df_preds[df_preds["horizon"] == h_key]
        row = {"horizon": h_key}
        for mname, col in models_map:
            rmse, mae, rmsle, wape = reg_metrics(sub["y_true"], sub[col])
            row[f"rmse_{mname}"] = rmse
            row[f"mae_{mname}"] = mae
            row[f"rmsle_{mname}"] = rmsle
            row[f"wape_{mname}"] = wape
        reg_rows.append(row)

        # Hitung metrik per origin (N=36) untuk paired Wilcoxon yang independen secara spasial
        orig_stats = []
        for orig, g in sub.groupby("origin"):
            u_l = reg_metrics(g["y_true"], g["pred_uni_log1p"])
            c_l = reg_metrics(g["y_true"], g["pred_clim_log1p"])
            u_t = reg_metrics(g["y_true"], g["pred_uni_tweedie"])
            c_t = reg_metrics(g["y_true"], g["pred_clim_tweedie"])
            orig_stats.append(
                {
                    "origin": orig,
                    "mae_ul": u_l[1], "mae_cl": c_l[1],
                    "rmsle_ul": u_l[2], "rmsle_cl": c_l[2],
                    "rmse_ut": u_t[0], "rmse_ct": c_t[0],
                    "mae_ut": u_t[1], "mae_ct": c_t[1],
                    "rmsle_ut": u_t[2], "rmsle_ct": c_t[2],
                }
            )
        odf = pd.DataFrame(orig_stats)
        sig_rows.append(
            {
                "horizon": h_key,
                "Log1p_MAE_improv_pct": (row["mae_Uni_Log1p"] - row["mae_Clim_Log1p"]) / row["mae_Uni_Log1p"] * 100,
                "Log1p_MAE_wilcoxon_p": safe_wilcoxon(odf["mae_ul"], odf["mae_cl"]),
                "Log1p_RMSLE_improv_pct": (row["rmsle_Uni_Log1p"] - row["rmsle_Clim_Log1p"]) / row["rmsle_Uni_Log1p"] * 100,
                "Log1p_RMSLE_wilcoxon_p": safe_wilcoxon(odf["rmsle_ul"], odf["rmsle_cl"]),
                "Tweedie_RMSE_improv_pct": (row["rmse_Uni_Tweedie"] - row["rmse_Clim_Tweedie"]) / row["rmse_Uni_Tweedie"] * 100,
                "Tweedie_RMSE_wilcoxon_p": safe_wilcoxon(odf["rmse_ut"], odf["rmse_ct"]),
                "Tweedie_MAE_improv_pct": (row["mae_Uni_Tweedie"] - row["mae_Clim_Tweedie"]) / row["mae_Uni_Tweedie"] * 100,
                "Tweedie_MAE_wilcoxon_p": safe_wilcoxon(odf["mae_ut"], odf["mae_ct"]),
                "Tweedie_RMSLE_improv_pct": (row["rmsle_Uni_Tweedie"] - row["rmsle_Clim_Tweedie"]) / row["rmsle_Uni_Tweedie"] * 100,
                "Tweedie_RMSLE_wilcoxon_p": safe_wilcoxon(odf["rmsle_ut"], odf["rmsle_ct"]),
                "Tweedie_WinRate_MAE_pct": float((odf["mae_ct"] < odf["mae_ut"]).mean() * 100),
            }
        )

    df_reg = pd.DataFrame(reg_rows)
    df_sig = pd.DataFrame(sig_rows)
    df_reg.to_csv(os.path.join(OUT_DIR, "exp2_v2_regression_summary.csv"), index=False)
    df_sig.to_csv(os.path.join(OUT_DIR, "exp2_v2_significance_tests.csv"), index=False)

    # --- B. Evaluasi Early Warning Operasional (Siaga >= 10, Kritis >= 25) ---
    ew_rows = []
    for thresh, label in [(10, "Siaga (>=10)"), (25, "Kritis (>=25)")]:
        for h_key in list(range(1, 7)) + ["Overall"]:
            sub = df_preds if h_key == "Overall" else df_preds[df_preds["horizon"] == h_key]
            pos_rate = float((sub["y_true"] >= thresh).mean() * 100)
            row = {"level": label, "horizon": h_key, "event_rate_pct": pos_rate}
            for mname, col in models_map:
                roc, pr, f1, r10 = ew_metrics(sub["y_true"], sub[col], thresh)
                row[f"roc_{mname}"] = roc
                row[f"pr_{mname}"] = pr
                row[f"f1_{mname}"] = f1
                row[f"rec10_{mname}"] = r10
            ew_rows.append(row)
    df_ew = pd.DataFrame(ew_rows)
    df_ew.to_csv(os.path.join(OUT_DIR, "exp2_v2_early_warning_metrics.csv"), index=False)

    # --- C. Sub-analisis Rezim Iklim: El Nino 2023 vs Non-El Nino (2024-2026) ---
    df_preds["target_year"] = df_preds["target_ym"].str.slice(0, 4).astype(int)
    regime_rows = []
    for reg_name, mask in [
        ("El Nino 2023 (Target 2023)", df_preds["target_year"] == 2023),
        ("Normal/Transisi (Target 2024-2026)", df_preds["target_year"] >= 2024),
    ]:
        sub = df_preds[mask]
        if len(sub) == 0:
            continue
        row = {"regime": reg_name, "n_obs": len(sub), "mean_fire": float(sub["y_true"].mean())}
        for mname, col in models_map:
            rmse, mae, rmsle, wape = reg_metrics(sub["y_true"], sub[col])
            _, pr10, _, _ = ew_metrics(sub["y_true"], sub[col], 10)
            row[f"rmse_{mname}"] = rmse
            row[f"mae_{mname}"] = mae
            row[f"rmsle_{mname}"] = rmsle
            row[f"pr10_{mname}"] = pr10
        regime_rows.append(row)
    df_regime = pd.DataFrame(regime_rows)
    df_regime.to_csv(os.path.join(OUT_DIR, "exp2_v2_regime_comparison.csv"), index=False)

    # --- Plot Gambar 2: Perbandingan 4 Metrik Utama per Horizon ---
    p_reg = df_reg[df_reg["horizon"] != "Overall"].copy()
    p_reg["horizon"] = p_reg["horizon"].astype(int)
    p_ew = df_ew[(df_ew["level"] == "Siaga (>=10)") & (df_ew["horizon"] != "Overall")].copy()
    p_ew["horizon"] = p_ew["horizon"].astype(int)

    styles = {
        "Uni_Log1p": ("#95a5a6", "--", "o", "Univariate (Log1p)"),
        "Clim_Log1p": ("#3498db", "-", "s", "Climate-Lag (Log1p)"),
        "Uni_Tweedie": ("#e67e22", "--", "^", "Univariate (Tweedie)"),
        "Clim_Tweedie": ("#c0392b", "-", "D", "Climate-Lag (Tweedie)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    panels_m = [
        (axes[0, 0], p_reg, "rmse_", "RMSE (Fire Alert) - Lebih Rendah Lebih Baik"),
        (axes[0, 1], p_reg, "mae_", "MAE (Fire Alert) - Lebih Rendah Lebih Baik"),
        (axes[1, 0], p_reg, "rmsle_", "RMSLE (Skala Log) - Lebih Rendah Lebih Baik"),
        (axes[1, 1], p_ew, "pr_", "PR-AUC Deteksi Bulan Siaga (>=10) - Lebih Tinggi Lebih Baik"),
    ]
    for ax, dat, prefix, title in panels_m:
        for mname, (colr, ls, mk, lbl) in styles.items():
            ax.plot(dat["horizon"], dat[f"{prefix}{mname}"], color=colr, ls=ls, marker=mk, lw=2.1, label=lbl)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Horizon Peramalan (Bulan)")
        ax.set_xticks(range(1, 7))
        ax.grid(alpha=0.28)
        ax.legend(fontsize=8.5)

    fig.suptitle(f"Evaluasi Rolling Backtest {len(origins)} Origins (2023–2026): Log1p vs Tweedie & Univariate vs Climate-Lag", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_v2_2_horizon_metrics_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return df_reg, df_sig, df_ew, df_regime, origins


# ==============================================================================
# 5. EKSPERIMEN 3 UPGRADE: EXACT TREESHAP (TWEEDIE & LOG1P) + CEK KURVA NON-MONOTONIK
# ==============================================================================
def analyze_shap_curve(x_vals, shap_vals, n_bins=12):
    tmp = pd.DataFrame({"x": x_vals, "s": shap_vals}).dropna()
    tmp["bin"] = pd.qcut(tmp["x"], q=n_bins, duplicates="drop")
    grouped = (
        tmp.groupby("bin", observed=False)
        .agg(x_med=("x", "median"), s_mean=("s", "mean"), n=("x", "count"))
        .dropna()
        .reset_index(drop=True)
    )
    crossings = []
    for i in range(len(grouped) - 1):
        s1, s2 = grouped.loc[i, "s_mean"], grouped.loc[i + 1, "s_mean"]
        x1, x2 = grouped.loc[i, "x_med"], grouped.loc[i + 1, "x_med"]
        if (s1 <= 0 < s2) or (s1 >= 0 > s2):
            crossings.append(float(x1 + (0 - s1) * (x2 - x1) / (s2 - s1)))

    # Klasifikasi bentuk kurva
    s_arr = grouped["s_mean"].values
    rho_curve, _ = spearmanr(grouped["x_med"].values, s_arr)
    if len(crossings) >= 2 or abs(rho_curve) < 0.55:
        shape = f"Non-Monotonik (rho_kurva={rho_curve:.2f})"
    elif rho_curve > 0:
        shape = f"Monotonik Naik (rho_kurva={rho_curve:.2f})"
    else:
        shape = f"Monotonik Turun (rho_kurva={rho_curve:.2f})"

    return crossings, shape, grouped


def plot_beeswarm_native(sv, X, top_features, title, xlabel, save_path):
    rng = np.random.default_rng(42)
    feats_plot = list(reversed(top_features))

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.axvline(0, color="#444444", lw=1.0, ls="--", zorder=1)
    sc = None
    for y_pos, feat in enumerate(feats_plot):
        col_idx = X.columns.get_loc(feat)
        s_vals = sv[:, col_idx]
        x_vals = X[feat].values

        lo, hi = np.percentile(x_vals, [5, 95])
        c_norm = np.clip((x_vals - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.full(len(x_vals), 0.5)
        order = rng.permutation(len(s_vals))
        jitter = np.clip(rng.normal(0, 0.11, size=len(s_vals)), -0.28, 0.28)
        sc = ax.scatter(
            s_vals[order], y_pos + jitter[order], c=c_norm[order],
            cmap="coolwarm", vmin=0.0, vmax=1.0, s=8, alpha=0.55, edgecolors="none", zorder=2,
        )

    ax.set_yticks(range(len(feats_plot)))
    ax.set_yticklabels(feats_plot, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=30)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Rendah", "Tinggi"])
    cbar.set_label("Nilai Fitur Asli", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_exp3_upgraded(monthly):
    print("\n[EKSPERIMEN 3 UPGRADE] Menghitung Exact TreeSHAP (Tweedie & Log1p) + analisis kurva ambang batas...")
    panel, _, clim_cols = build_panel_features(monthly)

    df1 = panel.copy()
    df1["target_y"] = df1.groupby(["provinsi", "kabupaten"])["fire_hc"].shift(-1)
    df1["target_ym"] = df1.groupby(["provinsi", "kabupaten"])["ym"].shift(-1)
    df1 = df1.dropna(subset=["target_y", "target_ym"]).copy()
    t_month = df1["target_ym"].dt.month
    df1["target_sin_m"] = np.sin(2 * np.pi * t_month / 12.0)
    df1["target_cos_m"] = np.cos(2 * np.pi * t_month / 12.0)
    df1 = df1.dropna(subset=clim_cols + ["target_y"]).reset_index(drop=True)

    rename_nice = {
        "fire_t_minus_0": "Fire_Lag1",
        "fire_t_minus_1": "Fire_Lag2",
        "fire_t_minus_2": "Fire_Lag3",
        "fire_t_minus_5": "Fire_Lag6",
        "fire_t_minus_11": "Fire_Lag12",
        "fire_roll3": "Fire_RollMean3m",
        "fire_roll12": "Fire_RollMean12m",
        "rain_t_minus_0": "Rain_Lag1 (mm)",
        "rain_t_minus_1": "Rain_Lag2 (mm)",
        "rain_t_minus_2": "Rain_Lag3 (mm)",
        "rain_cum2m": "Rain_Cum2m (mm)",
        "rain_cum3m": "Rain_Cum3m (mm)",
        "rh_t_minus_0": "RH_Lag1 (%)",
        "rh_t_minus_1": "RH_Lag2 (%)",
        "rh_t_minus_2": "RH_Lag3 (%)",
        "rh_roll3m": "RH_RollMean3m (%)",
        "temp_t_minus_0": "Temp_Lag1 (°C)",
        "temp_t_minus_1": "Temp_Lag2 (°C)",
        "temp_t_minus_2": "Temp_Lag3 (°C)",
        "temp_roll3m": "Temp_RollMean3m (°C)",
        "vpd_t_minus_0": "VPD_Lag1 (kPa)",
        "vpd_t_minus_1": "VPD_Lag2 (kPa)",
        "vpd_t_minus_2": "VPD_Lag3 (kPa)",
        "vpd_roll3m": "VPD_RollMean3m (kPa)",
        "target_sin_m": "Month_Sin",
        "target_cos_m": "Month_Cos",
    }

    X = df1[clim_cols].rename(columns=rename_nice).astype(float)
    y_raw = np.maximum(0.0, df1["target_y"].values.astype(float))
    y_log = np.log1p(y_raw)

    base_params = dict(
        n_estimators=250, max_depth=4, learning_rate=0.05, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        tree_method="hist", random_state=42, n_jobs=-1,
    )

    m_tw = xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.5, **base_params)
    m_tw.fit(X, y_raw)

    m_lg = xgb.XGBRegressor(objective="reg:squarederror", **base_params)
    m_lg.fit(X, y_log)

    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    sv_tw = m_tw.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
    sv_lg = m_lg.get_booster().predict(dmat, pred_contribs=True)[:, :-1]

    imp_tw = pd.DataFrame({"feature": X.columns, "mean_abs_shap_tweedie": np.abs(sv_tw).mean(axis=0)})
    imp_lg = pd.DataFrame({"feature": X.columns, "mean_abs_shap_log1p": np.abs(sv_lg).mean(axis=0)})
    imp_both = imp_tw.merge(imp_lg, on="feature").sort_values("mean_abs_shap_tweedie", ascending=False)
    imp_both.to_csv(os.path.join(OUT_DIR, "exp3_v2_shap_importance_compare.csv"), index=False)

    # Beeswarm Tweedie
    top12 = imp_both["feature"].head(12).tolist()
    plot_beeswarm_native(
        sv_tw, X, top12,
        "Kontribusi Fitur terhadap Prediksi Fire Alert (h=1) - Exact TreeSHAP (Tweedie)",
        "Nilai SHAP (dampak pada log-link Tweedie)",
        os.path.join(OUT_DIR, "fig_v2_3_shap_beeswarm_tweedie.png"),
    )

    # Analisis kurva & konsistensi ambang batas antara Tweedie vs Log1p
    key_vars = [
        ("Rain_Lag1 (mm)", "Curah Hujan t-1 (mm/bulan)"),
        ("Rain_Cum3m (mm)", "Curah Hujan Kumulatif 3 Bulan (mm)"),
        ("RH_Lag1 (%)", "Kelembapan Relatif t-1 (%)"),
        ("VPD_Lag1 (kPa)", "Vapor Pressure Deficit t-1 (kPa)"),
        ("Temp_Lag1 (°C)", "Suhu Rata-rata t-1 (°C)"),
        ("Fire_Lag1", "Fire Alert Bulan Sebelumnya (t-1)"),
    ]

    thresh_rows = []
    temp_bins_df = None
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    axes = axes.ravel()

    for ax, (feat, xlabel) in zip(axes, key_vars):
        idx = X.columns.get_loc(feat)
        x_vals = X[feat].values
        s_tw = sv_tw[:, idx]
        s_lg = sv_lg[:, idx]

        cr_tw, shape_tw, grp_tw = analyze_shap_curve(x_vals, s_tw, n_bins=12)
        cr_lg, shape_lg, _ = analyze_shap_curve(x_vals, s_lg, n_bins=12)

        if feat == "Temp_Lag1 (°C)":
            temp_bins_df = grp_tw.copy()

        thresh_rows.append(
            {
                "feature": feat,
                "tweedie_thresholds": ", ".join([f"{c:.2f}" for c in cr_tw]) if cr_tw else "None",
                "tweedie_curve_shape": shape_tw,
                "log1p_thresholds": ", ".join([f"{c:.2f}" for c in cr_lg]) if cr_lg else "None",
                "log1p_curve_shape": shape_lg,
                "mean_abs_shap_tweedie": float(np.abs(s_tw).mean()),
            }
        )

        p01, p99 = np.percentile(x_vals, [1, 99])
        mask = (x_vals >= p01) & (x_vals <= p99)
        ax.scatter(x_vals[mask], s_tw[mask], alpha=0.14, s=9, color="#2980b9", edgecolors="none")
        ax.plot(grp_tw["x_med"], grp_tw["s_mean"], color="#c0392b", lw=2.3, marker="o", ms=3.5, label="Tren Rata-rata SHAP")
        ax.axhline(0, color="black", ls="--", lw=1)
        for ci, cval in enumerate(cr_tw):
            lbl = f"Zero-cross ≈ {cval:.2f}" if ci < 2 else None
            ax.axvline(cval, color="#27ae60", ls="--", lw=1.6, label=lbl)
        ax.set_xlabel(xlabel, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Nilai SHAP (log-link Tweedie)", fontsize=9)
        ax.set_title(f"{feat}\n({shape_tw})", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Kurva SHAP Dependence & Validasi Ambang Batas Kritis (Exact TreeSHAP Tweedie)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_v2_4_shap_dependence_tweedie.png"), dpi=300, bbox_inches="tight")
    plt.close()

    df_thresh = pd.DataFrame(thresh_rows)
    df_thresh.to_csv(os.path.join(OUT_DIR, "exp3_v2_thresholds_stability.csv"), index=False)
    if temp_bins_df is not None:
        temp_bins_df.to_csv(os.path.join(OUT_DIR, "exp3_v2_temp_shap_curve_bins.csv"), index=False)

    return imp_both, df_thresh, temp_bins_df


# ==============================================================================
# 6. LAPORAN RINGKASAN V2
# ==============================================================================
def write_report(clim_12m, df_anom_corr, df_reg, df_sig, df_ew, df_regime, origins, imp_both, df_thresh, temp_bins_df):
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    lines = []
    lines.append("=" * 88)
    lines.append("RINGKASAN HASIL EKSPERIMEN UPGRADE V2 (TWEEDIE, 36 ORIGINS, EARLY WARNING, VPD)")
    lines.append("=" * 88)

    lines.append("\n--- 1. PROFIL KLIMATOLOGI BULANAN (JAN-DES, RATA-RATA 56 KAB/KOTA) ---")
    lines.append(clim_12m.round(3).to_string(index=False))

    lines.append("\n--- 2. KORELASI SPEARMAN MENTAH vs ANOMALI NON-MUSIMAN (DESEASONALIZED) ---")
    lines.append(df_anom_corr.round(4).to_string(index=False))

    lines.append(
        f"\n--- 3. AKURASI REGRESI ROLLING BACKTEST ({len(origins)} ORIGINS: "
        f"{origins[0].strftime('%Y-%m')} s.d. {origins[-1].strftime('%Y-%m')}) ---"
    )
    cols_r1 = ["horizon", "rmse_Uni_Log1p", "rmse_Clim_Log1p", "rmse_Uni_Tweedie", "rmse_Clim_Tweedie"]
    cols_r2 = ["horizon", "mae_Uni_Log1p", "mae_Clim_Log1p", "mae_Uni_Tweedie", "mae_Clim_Tweedie"]
    cols_r3 = ["horizon", "rmsle_Uni_Log1p", "rmsle_Clim_Log1p", "rmsle_Uni_Tweedie", "rmsle_Clim_Tweedie"]
    lines.append("\n[RMSE]")
    lines.append(df_reg[cols_r1].round(3).to_string(index=False))
    lines.append("\n[MAE]")
    lines.append(df_reg[cols_r2].round(3).to_string(index=False))
    lines.append("\n[RMSLE]")
    lines.append(df_reg[cols_r3].round(4).to_string(index=False))

    lines.append("\n--- 4. PENINGKATAN (%) & UJI SIGNIFIKANSI PAIRED WILCOXON (N=36 ORIGINS) ---")
    lines.append(df_sig.round(4).to_string(index=False))

    lines.append("\n--- 5. EVALUASI EARLY WARNING OPERASIONAL (OVERALL & PER HORIZON) ---")
    for lvl in ["Siaga (>=10)", "Kritis (>=25)"]:
        sub = df_ew[df_ew["level"] == lvl]
        lines.append(f"\nLevel {lvl}:")
        ew_cols = [
            "horizon", "event_rate_pct",
            "roc_Uni_Tweedie", "roc_Clim_Tweedie",
            "pr_Uni_Log1p", "pr_Clim_Log1p", "pr_Uni_Tweedie", "pr_Clim_Tweedie",
            "rec10_Uni_Tweedie", "rec10_Clim_Tweedie",
        ]
        lines.append(sub[ew_cols].round(4).to_string(index=False))

    lines.append("\n--- 6. PERFORMA PADA REZIM EL NINO 2023 vs NORMAL (2024-2026) ---")
    lines.append(df_regime.round(3).to_string(index=False))

    lines.append("\n--- 7. TOP 12 FITUR PALING BERPENGARUH (EXACT TREESHAP: TWEEDIE vs LOG1P) ---")
    lines.append(imp_both.head(12).round(4).to_string(index=False))

    lines.append("\n--- 8. STABILITAS AMBANG BATAS & BENTUK KURVA (TWEEDIE vs LOG1P) ---")
    lines.append(df_thresh.round(4).to_string(index=False))

    if temp_bins_df is not None:
        lines.append("\n--- 9. PROFIL BIN KURVA SHAP UNTUK TEMP_LAG1 (CEK MONOTONIK vs U-SHAPE) ---")
        lines.append(temp_bins_df[["x_med", "s_mean", "n"]].round(4).to_string(index=False))

    lines.append("=" * 88)
    out_txt = os.path.join(OUT_DIR, "summary_report_v2.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print(f"\n[SELESAI] Semua output V2 tersimpan di folder: '{OUT_DIR}/'")


def main():
    monthly = load_monthly_data(DB_PATH)
    clim_12m, df_anom_corr = run_seasonal_diagnostics(monthly)
    df_reg, df_sig, df_ew, df_regime, origins = run_exp2_upgraded(monthly)
    imp_both, df_thresh, temp_bins_df = run_exp3_upgraded(monthly)
    write_report(clim_12m, df_anom_corr, df_reg, df_sig, df_ew, df_regime, origins, imp_both, df_thresh, temp_bins_df)


if __name__ == "__main__":
    main()