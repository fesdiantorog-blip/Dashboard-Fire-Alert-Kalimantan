import os
import sqlite3
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI UTAMA (Sesuaikan jika path atau nama kolom berbeda)
# ==============================================================================
DB_PATH = "output_dw/dw_fire_tcl.db"
OUT_DIR = "paper_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Biarkan None untuk deteksi otomatis. Jika ingin manual, isi nama kolom persisnya.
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
# 1. UTILITAS DATABASE & PEMUATAN DATA BULANAN
# ==============================================================================
def inspect_database(conn):
    print("\n--- STRUKTUR DATABASE SQLITE ---")
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table';", conn
    )["name"].tolist()
    for t in tables:
        cols = pd.read_sql_query(f"PRAGMA table_info('{t}');", conn)["name"].tolist()
        print(f"Tabel '{t}': {cols}")
    return tables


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
        raise FileNotFoundError(
            f"Database tidak ditemukan di '{db_path}'. Ubah variabel DB_PATH."
        )

    conn = sqlite3.connect(db_path)
    tables = inspect_database(conn)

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
    c_reg = pick_col(
        cols, ["kabupaten", "kota", "wilayah", "regency", "district"], MANUAL_MAP["regency"]
    )
    c_fire = pick_col(
        cols, ["high_conf", "high_confidence", "hc", "fire_alert", "hotspot"], MANUAL_MAP["fire_hc"]
    )
    c_rain = pick_col(cols, ["prectot", "hujan", "rain", "precip"], MANUAL_MAP["rain"])
    c_temp = pick_col(cols, ["t2m", "suhu", "temp"], MANUAL_MAP["temp"])
    c_rh = pick_col(cols, ["rh2m", "kelembap", "kelembab", "humid", "rh"], MANUAL_MAP["rh"])

    print("\n--- KOLOM TERDETEKSI ---")
    print(f"Tanggal/Tahun/Bulan : {c_date} / {c_year} / {c_month}")
    print(f"Provinsi / Kab-Kota : {c_prov} / {c_reg}")
    print(f"Fire Alert (HC)     : {c_fire}")
    print(f"Hujan / Suhu / RH   : {c_rain} / {c_temp} / {c_rh}")

    required = {"regency": c_reg, "fire_hc": c_fire, "rain": c_rain, "temp": c_temp, "rh": c_rh}
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(
            f"Kolom berikut gagal dideteksi otomatis: {missing}. "
            "Silakan isi MANUAL_MAP di bagian atas skrip sesuai daftar kolom di atas."
        )

    if c_year and c_month:
        df["ym"] = pd.to_datetime(
            dict(year=df[c_year].astype(int), month=df[c_month].astype(int), day=1)
        )
    elif c_date:
        dt = pd.to_datetime(df[c_date])
        df["ym"] = dt.dt.to_period("M").dt.to_timestamp()
    else:
        raise ValueError("Kolom tanggal/tahun-bulan tidak ditemukan. Isi MANUAL_MAP.")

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
    monthly["year"] = monthly["ym"].dt.year
    monthly["month"] = monthly["ym"].dt.month

    print(
        f"\nData bulanan siap: {len(monthly):,} baris | "
        f"{monthly['kabupaten'].nunique()} kab/kota | "
        f"{monthly['provinsi'].nunique()} provinsi | "
        f"Periode: {monthly['ym'].min().strftime('%Y-%m')} s.d. {monthly['ym'].max().strftime('%Y-%m')}"
    )
    return monthly


def bh_fdr(pvals):
    """Koreksi False Discovery Rate Benjamini-Hochberg."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    qvals = np.full(n, np.nan)
    valid_mask = ~np.isnan(pvals)
    valid_p = pvals[valid_mask]
    m = len(valid_p)
    if m == 0:
        return qvals
    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    ranked_q = ranked_p * m / np.arange(1, m + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0.0, 1.0)
    out = np.empty(m)
    out[order] = ranked_q
    qvals[valid_mask] = out
    return qvals


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else np.nan
    return rmse, mae, wape


# ==============================================================================
# 2. TABEL 1: STATISTIK DESKRIPTIF PER PROVINSI
# ==============================================================================
def run_descriptive_stats(monthly):
    desc = (
        monthly.groupby("provinsi")
        .agg(
            n_kabupaten=("kabupaten", "nunique"),
            n_obs_bulanan=("fire_hc", "count"),
            total_fire_hc=("fire_hc", "sum"),
            mean_fire_hc=("fire_hc", "mean"),
            max_fire_hc=("fire_hc", "max"),
            mean_rain_mm=("rain", "mean"),
            mean_temp_c=("temp", "mean"),
            mean_rh_pct=("rh", "mean"),
        )
        .reset_index()
    )
    desc.to_csv(os.path.join(OUT_DIR, "table1_descriptive_stats.csv"), index=False)
    return desc


# ==============================================================================
# 3. EKSPERIMEN 1: ANALISIS EFEK TUNDA (TIME-LAG SPEARMAN & FDR)
# ==============================================================================
def run_exp1_time_lag(monthly):
    print("\n[EKSPERIMEN 1] Menghitung korelasi time-lag (tau = 0..6 bulan)...")
    prov_m = (
        monthly.groupby(["provinsi", "ym"], as_index=False)
        .agg(fire_hc=("fire_hc", "sum"), rain=("rain", "mean"), temp=("temp", "mean"), rh=("rh", "mean"))
        .sort_values(["provinsi", "ym"])
    )

    vars_info = [
        ("rain", "Curah Hujan (mm)"),
        ("rh", "Kelembapan (%)"),
        ("temp", "Suhu (°C)"),
    ]

    prov_rows = []
    for prov, g in prov_m.groupby("provinsi"):
        g = g.sort_values("ym").reset_index(drop=True)
        for col, label in vars_info:
            for lag in range(0, 7):
                x = g[col].shift(lag)
                y = g["fire_hc"]
                valid = pd.DataFrame({"x": x, "y": y}).dropna()
                if len(valid) > 10 and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
                    rho, pval = spearmanr(valid["x"], valid["y"])
                else:
                    rho, pval = np.nan, np.nan
                prov_rows.append(
                    {"provinsi": prov, "variable": col, "label": label, "lag": lag, "rho": rho, "pval": pval}
                )
        for win in [2, 3]:
            x = g["rain"].shift(1).rolling(win).sum()
            valid = pd.DataFrame({"x": x, "y": g["fire_hc"]}).dropna()
            rho, pval = spearmanr(valid["x"], valid["y"])
            prov_rows.append(
                {
                    "provinsi": prov,
                    "variable": f"rain_cum{win}m",
                    "label": f"Hujan Kumulatif {win} Bln",
                    "lag": win,
                    "rho": rho,
                    "pval": pval,
                }
            )

    df_prov_lag = pd.DataFrame(prov_rows)
    df_prov_lag["qval_fdr"] = bh_fdr(df_prov_lag["pval"])
    df_prov_lag["sig_fdr"] = df_prov_lag["qval_fdr"] < 0.05
    df_prov_lag.to_csv(os.path.join(OUT_DIR, "exp1_spearman_lag_by_province.csv"), index=False)

    # Plot Gambar 1: Heatmap Korelasi Lag 0..6 per Provinsi (Matplotlib murni)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    im = None
    for idx_ax, (ax, (col, title)) in enumerate(zip(axes, vars_info)):
        sub = df_prov_lag[df_prov_lag["variable"] == col]
        piv_rho = sub.pivot(index="provinsi", columns="lag", values="rho")
        piv_sig = sub.pivot(index="provinsi", columns="lag", values="sig_fdr")
        vals = piv_rho.values.astype(float)
        im = ax.imshow(vals, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")

        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                val = vals[i, j]
                if np.isfinite(val):
                    star = "*" if bool(piv_sig.iloc[i, j]) else ""
                    txt_color = "white" if abs(val) > 0.45 else "black"
                    ax.text(j, i, f"{val:.2f}{star}", ha="center", va="center", color=txt_color, fontsize=9)

        ax.set_xticks(range(len(piv_rho.columns)))
        ax.set_xticklabels(piv_rho.columns)
        if idx_ax == 0:
            ax.set_yticks(range(len(piv_rho.index)))
            ax.set_yticklabels(piv_rho.index)
            ax.set_ylabel("Provinsi", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Lag (Bulan)", fontsize=10)

    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Spearman ρ", fontsize=10)
    fig.suptitle("Korelasi Spearman Time-Lag Iklim vs High-Confidence Fire Alert (*FDR p < 0.05)", fontsize=12, fontweight="bold")
    plt.savefig(os.path.join(OUT_DIR, "fig1_lag_heatmap_province.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Analisis Lag Optimal di tingkat 56 Kabupaten/Kota
    reg_rows = []
    for (prov, kab), g in monthly.groupby(["provinsi", "kabupaten"]):
        g = g.sort_values("ym").reset_index(drop=True)
        for col, _ in vars_info:
            for lag in range(0, 7):
                x = g[col].shift(lag)
                y = g["fire_hc"]
                valid = pd.DataFrame({"x": x, "y": y}).dropna()
                if len(valid) > 12 and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
                    rho, pval = spearmanr(valid["x"], valid["y"])
                else:
                    rho, pval = np.nan, np.nan
                reg_rows.append(
                    {"provinsi": prov, "kabupaten": kab, "variable": col, "lag": lag, "rho": rho, "pval": pval}
                )
    df_reg_lag = pd.DataFrame(reg_rows)
    df_reg_lag["qval_fdr"] = bh_fdr(df_reg_lag["pval"])
    df_reg_lag["abs_rho"] = df_reg_lag["rho"].abs()

    opt_reg = (
        df_reg_lag.dropna(subset=["abs_rho"])
        .sort_values("abs_rho", ascending=False)
        .groupby(["provinsi", "kabupaten", "variable"], as_index=False)
        .first()
    )
    opt_reg.to_csv(os.path.join(OUT_DIR, "exp1_optimal_lag_by_regency.csv"), index=False)

    # Plot Gambar 2: Distribusi Lag Optimal di 56 Kabupaten/Kota (Matplotlib murni)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    bar_colors = plt.cm.viridis(np.linspace(0.2, 0.85, 7))
    for idx_ax, (ax, (col, title)) in enumerate(zip(axes, vars_info)):
        sub = opt_reg[opt_reg["variable"] == col]
        counts = sub["lag"].value_counts().reindex(range(0, 7), fill_value=0)
        ax.bar(counts.index, counts.values, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(0, 7))
        ax.set_title(f"Lag Optimal: {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Lag Optimal (Bulan)")
        if idx_ax == 0:
            ax.set_ylabel("Jumlah Kabupaten/Kota")
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(counts.values):
            if v > 0:
                ax.text(i, v + 0.5, str(int(v)), ha="center", fontsize=9, fontweight="bold")
    fig.suptitle("Distribusi Lag Iklim Paling Dominan pada 56 Kabupaten/Kota di Kalimantan", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_optimal_lag_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return df_prov_lag, opt_reg


# ==============================================================================
# 4. EKSPERIMEN 2: PERAMALAN MULTI-HORIZON (UNIVARIATE vs CLIMATE-LAG)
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

        g["rain_cum2m"] = g["rain"].rolling(2).sum()
        g["rain_cum3m"] = g["rain"].rolling(3).sum()
        g["rh_roll3m"] = g["rh"].rolling(3).mean()
        g["temp_roll3m"] = g["temp"].rolling(3).mean()
        groups.append(g)

    df = pd.concat(groups, ignore_index=True)

    uni_base = [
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
        "rain_cum2m", "rain_cum3m", "rh_roll3m", "temp_roll3m",
    ]

    return df, uni_base, uni_base + clim_feats


def run_exp2_forecasting(monthly):
    print("\n[EKSPERIMEN 2] Menjalankan Multi-Origin Rolling Backtest (h = 1..6 bulan)...")
    panel, uni_cols, clim_cols = build_panel_features(monthly)

    max_ym = panel["ym"].max()
    last_origin = (max_ym - pd.DateOffset(months=6)).to_period("M").to_timestamp()

    candidate_origins = [pd.Timestamp("2023-06-01"), pd.Timestamp("2024-06-01"), last_origin]
    origins = sorted(list({o for o in candidate_origins if o in set(panel["ym"]) and o <= last_origin}))
    print("Titik potong (origins) backtest:", [o.strftime("%Y-%m") for o in origins])

    preds_all = []
    xgb_params = dict(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    for h in range(1, 7):
        df_h = panel.copy()
        df_h["target_y"] = df_h.groupby(["provinsi", "kabupaten"])["fire_hc"].shift(-h)
        df_h["target_ym"] = df_h.groupby(["provinsi", "kabupaten"])["ym"].shift(-h)
        df_h = df_h.dropna(subset=["target_y", "target_ym"]).copy()

        t_month = df_h["target_ym"].dt.month
        df_h["target_sin_m"] = np.sin(2 * np.pi * t_month / 12.0)
        df_h["target_cos_m"] = np.cos(2 * np.pi * t_month / 12.0)

        for origin in origins:
            train = df_h[df_h["target_ym"] <= origin].dropna(subset=clim_cols + ["target_y"])
            test = df_h[df_h["ym"] == origin].dropna(subset=clim_cols + ["target_y"])
            if len(train) < 200 or len(test) == 0:
                continue

            y_train_log = np.log1p(train["target_y"].values)

            m_uni = xgb.XGBRegressor(**xgb_params)
            m_uni.fit(train[uni_cols].astype(float), y_train_log)
            p_uni = np.maximum(0.0, np.expm1(m_uni.predict(test[uni_cols].astype(float))))

            m_clim = xgb.XGBRegressor(**xgb_params)
            m_clim.fit(train[clim_cols].astype(float), y_train_log)
            p_clim = np.maximum(0.0, np.expm1(m_clim.predict(test[clim_cols].astype(float))))

            for i in range(len(test)):
                preds_all.append(
                    {
                        "origin": origin.strftime("%Y-%m"),
                        "target_ym": test["target_ym"].iloc[i].strftime("%Y-%m"),
                        "horizon": h,
                        "provinsi": test["provinsi"].iloc[i],
                        "kabupaten": test["kabupaten"].iloc[i],
                        "y_true": float(test["target_y"].iloc[i]),
                        "pred_univariate": float(p_uni[i]),
                        "pred_climate_lag": float(p_clim[i]),
                    }
                )

    df_preds = pd.DataFrame(preds_all)
    df_preds.to_csv(os.path.join(OUT_DIR, "exp2_predictions_detail.csv"), index=False)

    summary_rows = []
    for h in range(1, 7):
        sub = df_preds[df_preds["horizon"] == h]
        u_rmse, u_mae, u_wape = compute_metrics(sub["y_true"], sub["pred_univariate"])
        c_rmse, c_mae, c_wape = compute_metrics(sub["y_true"], sub["pred_climate_lag"])
        summary_rows.append(
            {
                "horizon": h,
                "rmse_univariate": u_rmse,
                "rmse_climate_lag": c_rmse,
                "rmse_improv_pct": (u_rmse - c_rmse) / u_rmse * 100.0 if u_rmse > 0 else 0.0,
                "mae_univariate": u_mae,
                "mae_climate_lag": c_mae,
                "mae_improv_pct": (u_mae - c_mae) / u_mae * 100.0 if u_mae > 0 else 0.0,
                "wape_univariate_pct": u_wape,
                "wape_climate_lag_pct": c_wape,
                "wape_improv_pct": (u_wape - c_wape) / u_wape * 100.0 if u_wape > 0 else 0.0,
            }
        )

    u_rmse, u_mae, u_wape = compute_metrics(df_preds["y_true"], df_preds["pred_univariate"])
    c_rmse, c_mae, c_wape = compute_metrics(df_preds["y_true"], df_preds["pred_climate_lag"])
    summary_rows.append(
        {
            "horizon": "Overall (1-6)",
            "rmse_univariate": u_rmse,
            "rmse_climate_lag": c_rmse,
            "rmse_improv_pct": (u_rmse - c_rmse) / u_rmse * 100.0 if u_rmse > 0 else 0.0,
            "mae_univariate": u_mae,
            "mae_climate_lag": c_mae,
            "mae_improv_pct": (u_mae - c_mae) / u_mae * 100.0 if u_mae > 0 else 0.0,
            "wape_univariate_pct": u_wape,
            "wape_climate_lag_pct": c_wape,
            "wape_improv_pct": (u_wape - c_wape) / u_wape * 100.0 if u_wape > 0 else 0.0,
        }
    )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(OUT_DIR, "exp2_forecast_comparison_horizon.csv"), index=False)

    plot_df = df_summary[df_summary["horizon"] != "Overall (1-6)"].copy()
    plot_df["horizon"] = plot_df["horizon"].astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(plot_df["horizon"], plot_df["rmse_univariate"], marker="o", lw=2, label="Model 1: Univariate XGBoost", color="#7f8c8d")
    axes[0].plot(plot_df["horizon"], plot_df["rmse_climate_lag"], marker="s", lw=2.2, label="Model 2: Climate-Lag XGBoost", color="#c0392b")
    axes[0].set_title("Perbandingan RMSE per Horizon", fontweight="bold")
    axes[0].set_xlabel("Horizon Peramalan (Bulan)")
    axes[0].set_ylabel("RMSE (Fire Alert)")
    axes[0].set_xticks(range(1, 7))
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(plot_df["horizon"], plot_df["mae_univariate"], marker="o", lw=2, label="Model 1: Univariate XGBoost", color="#7f8c8d")
    axes[1].plot(plot_df["horizon"], plot_df["mae_climate_lag"], marker="s", lw=2.2, label="Model 2: Climate-Lag XGBoost", color="#c0392b")
    axes[1].set_title("Perbandingan MAE per Horizon", fontweight="bold")
    axes[1].set_xlabel("Horizon Peramalan (Bulan)")
    axes[1].set_ylabel("MAE (Fire Alert)")
    axes[1].set_xticks(range(1, 7))
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("Evaluasi Multi-Origin Backtest: Univariate vs Climate-Lag XGBoost", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_horizon_error_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return df_summary, origins


# ==============================================================================
# 5. EKSPERIMEN 3: EXACT TREESHAP BAWAAN XGBOOST & AMBANG BATAS KRITIS
# ==============================================================================
def estimate_zero_crossing(x_vals, shap_vals, n_bins=18):
    tmp = pd.DataFrame({"x": x_vals, "s": shap_vals}).dropna()
    tmp["bin"] = pd.qcut(tmp["x"], q=n_bins, duplicates="drop")
    grouped = (
        tmp.groupby("bin", observed=False)
        .agg(x_med=("x", "median"), s_mean=("s", "mean"))
        .dropna()
        .reset_index(drop=True)
    )
    crossings = []
    for i in range(len(grouped) - 1):
        s1, s2 = grouped.loc[i, "s_mean"], grouped.loc[i + 1, "s_mean"]
        x1, x2 = grouped.loc[i, "x_med"], grouped.loc[i + 1, "x_med"]
        if (s1 <= 0 < s2) or (s1 >= 0 > s2):
            x_cross = x1 + (0 - s1) * (x2 - x1) / (s2 - s1)
            crossings.append(float(x_cross))
    return crossings[0] if crossings else np.nan, grouped


def plot_beeswarm_native(sv, X, top_features, save_path):
    """Plot SHAP Beeswarm bergaya publikasi menggunakan Matplotlib murni."""
    rng = np.random.default_rng(42)
    feats_plot = list(reversed(top_features))  # fitur terpenting di paling atas

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.axvline(0, color="#444444", lw=1.0, ls="--", zorder=1)

    sc = None
    for y_pos, feat in enumerate(feats_plot):
        col_idx = X.columns.get_loc(feat)
        s_vals = sv[:, col_idx]
        x_vals = X[feat].values

        lo, hi = np.percentile(x_vals, [5, 95])
        if hi > lo:
            c_norm = np.clip((x_vals - lo) / (hi - lo), 0.0, 1.0)
        else:
            c_norm = np.full(len(x_vals), 0.5, dtype=float)

        order = rng.permutation(len(s_vals))
        jitter = np.clip(rng.normal(0, 0.11, size=len(s_vals)), -0.28, 0.28)
        sc = ax.scatter(
            s_vals[order],
            y_pos + jitter[order],
            c=c_norm[order],
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            s=8,
            alpha=0.55,
            edgecolors="none",
            zorder=2,
        )

    ax.set_yticks(range(len(feats_plot)))
    ax.set_yticklabels(feats_plot, fontsize=10)
    ax.set_xlabel("Nilai SHAP (dampak terhadap prediksi log1p Fire Alert)", fontsize=10, fontweight="bold")
    ax.set_title("Kontribusi Fitur terhadap Prediksi High-Confidence Fire Alert (h=1) - TreeSHAP", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=30)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Rendah", "Tinggi"])
    cbar.set_label("Nilai Fitur Asli", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_exp3_shap(monthly):
    print("\n[EKSPERIMEN 3] Menghitung Exact TreeSHAP (bawaan XGBoost) & ambang batas...")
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
        "target_sin_m": "Month_Sin",
        "target_cos_m": "Month_Cos",
    }

    X = df1[clim_cols].rename(columns=rename_nice).astype(float)
    y_log = np.log1p(df1["target_y"].values)

    model = xgb.XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y_log)

    # Exact TreeSHAP bawaan C++ XGBoost (identik dengan shap.TreeExplainer)
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    sv = contribs[:, :-1]  # kolom terakhir adalah bias / base value

    imp_df = pd.DataFrame(
        {"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(os.path.join(OUT_DIR, "exp3_shap_global_importance.csv"), index=False)

    # Plot Gambar 4: SHAP Beeswarm Plot (Top 12 Fitur)
    top12 = imp_df["feature"].head(12).tolist()
    plot_beeswarm_native(sv, X, top12, os.path.join(OUT_DIR, "fig4_shap_beeswarm.png"))

    # Plot Gambar 5: SHAP Dependence & Ambang Batas Kritis
    key_vars = [
        ("Rain_Lag1 (mm)", "Curah Hujan t-1 (mm/bulan)"),
        ("Rain_Cum3m (mm)", "Curah Hujan Kumulatif 3 Bulan (mm)"),
        ("RH_Lag1 (%)", "Kelembapan Relatif t-1 (%)"),
        ("Temp_Lag1 (°C)", "Suhu Rata-rata t-1 (°C)"),
    ]

    thresh_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    axes = axes.ravel()

    for ax, (feat, xlabel) in zip(axes, key_vars):
        idx = X.columns.get_loc(feat)
        x_vals = X[feat].values
        s_vals = sv[:, idx]

        x_thresh, grouped = estimate_zero_crossing(x_vals, s_vals)
        thresh_rows.append(
            {
                "feature": feat,
                "estimated_threshold": x_thresh,
                "mean_abs_shap": float(np.abs(s_vals).mean()),
                "direction_above_threshold": (
                    "Meningkatkan risiko api"
                    if grouped["s_mean"].iloc[-1] > grouped["s_mean"].iloc[0]
                    else "Menurunkan risiko api"
                ),
            }
        )

        p01, p99 = np.percentile(x_vals, [1, 99])
        mask = (x_vals >= p01) & (x_vals <= p99)

        ax.scatter(x_vals[mask], s_vals[mask], alpha=0.18, s=10, color="#2980b9", edgecolors="none")
        ax.plot(grouped["x_med"], grouped["s_mean"], color="#c0392b", lw=2.3, label="Tren Rata-rata SHAP")
        ax.axhline(0, color="black", ls="--", lw=1)
        if pd.notna(x_thresh):
            ax.axvline(x_thresh, color="#27ae60", ls="--", lw=1.8, label=f"Ambang Batas ≈ {x_thresh:.1f}")
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
        ax.set_ylabel("Nilai SHAP (skala log1p)", fontsize=10)
        ax.set_title(f"SHAP Dependence: {feat}", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    fig.suptitle("Identifikasi Ambang Batas Kritis Meteorologis Pemicu Lonjakan Fire Alert (TreeSHAP)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_shap_dependence_thresholds.png"), dpi=300, bbox_inches="tight")
    plt.close()

    df_thresh = pd.DataFrame(thresh_rows)
    df_thresh.to_csv(os.path.join(OUT_DIR, "exp3_shap_thresholds.csv"), index=False)
    return imp_df, df_thresh


# ==============================================================================
# 6. GENERASI RINGKASAN LAPORAN UNTUK PENULISAN PAPER
# ==============================================================================
def write_summary_report(monthly, desc, df_prov_lag, opt_reg, df_fc, origins, imp_df, df_thresh):
    lines = []
    lines.append("=" * 72)
    lines.append("RINGKASAN HASIL EKSPERIMEN PAPER (OPSI 2: TIME-LAG & TREESHAP)")
    lines.append("=" * 72)
    lines.append(
        f"Dataset: {len(monthly):,} obs bulanan | {monthly['kabupaten'].nunique()} kab/kota | "
        f"{monthly['provinsi'].nunique()} provinsi | "
        f"Periode: {monthly['ym'].min().strftime('%Y-%m')} s.d. {monthly['ym'].max().strftime('%Y-%m')}\n"
    )

    lines.append("--- 1. STATISTIK DESKRIPTIF PER PROVINSI ---")
    lines.append(desc.to_string(index=False))
    lines.append("")

    lines.append("--- 2. KORELASI TIME-LAG TERKUAT PER PROVINSI (SPEARMAN) ---")
    for var in ["rain", "rh", "temp", "rain_cum2m", "rain_cum3m"]:
        sub = df_prov_lag[df_prov_lag["variable"] == var].copy()
        sub["abs_rho"] = sub["rho"].abs()
        best = sub.sort_values("abs_rho", ascending=False).groupby("provinsi", as_index=False).first()
        lines.append(f"\nVariabel: {var}")
        lines.append(best[["provinsi", "lag", "rho", "qval_fdr", "sig_fdr"]].to_string(index=False))
    lines.append("")

    lines.append("--- 3. SEBARAN LAG OPTIMAL PADA 56 KABUPATEN/KOTA ---")
    for var in ["rain", "rh", "temp"]:
        sub = opt_reg[opt_reg["variable"] == var]
        dist = sub["lag"].value_counts().sort_index().to_dict()
        med_rho = sub["rho"].median()
        lines.append(f"  {var:5s} -> Sebaran lag (bln: jml kab): {dist} | Median rho: {med_rho:.3f}")
    lines.append("")

    lines.append(f"--- 4. PERBANDINGAN AKURASI FORECASTING (Origins: {[o.strftime('%Y-%m') for o in origins]}) ---")
    lines.append(df_fc.to_string(index=False))
    lines.append("")

    lines.append("--- 5. TOP 10 FITUR PALING BERPENGARUH (TREESHAP GLOBAL) ---")
    lines.append(imp_df.head(10).to_string(index=False))
    lines.append("")

    lines.append("--- 6. ESTIMASI AMBANG BATAS KRITIS METEOROLOGIS (TREESHAP) ---")
    lines.append(df_thresh.to_string(index=False))
    lines.append("=" * 72)

    report_path = os.path.join(OUT_DIR, "summary_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print(f"\n[SELESAI] Semua tabel, grafik 300 DPI, dan laporan tersimpan di folder: '{OUT_DIR}/'")


def main():
    monthly = load_monthly_data(DB_PATH)
    desc = run_descriptive_stats(monthly)
    df_prov_lag, opt_reg = run_exp1_time_lag(monthly)
    df_fc, origins = run_exp2_forecasting(monthly)
    imp_df, df_thresh = run_exp3_shap(monthly)
    write_summary_report(monthly, desc, df_prov_lag, opt_reg, df_fc, origins, imp_df, df_thresh)


if __name__ == "__main__":
    main()