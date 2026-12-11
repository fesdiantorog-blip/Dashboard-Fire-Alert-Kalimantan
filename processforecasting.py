"""
Forecasting Fire Alert & Iklim (1–6 bulan ke depan) — versi 2 (Polars)

Alur:
    fact_fireclimate (harian) -> agregasi bulanan -> validasi (split kronologis
    70/15/15 + walk-forward) -> forecast -> simpan ke SQLite & CSV
    (forecast_fireclimate, forecast_metrics, forecast_backtest, forecast_validasi).

Jalankan dari root proyek (folder yang berisi src/):
    python processforecasting.py
    python processforecasting.py --skip-validasi --save-plot output_dw/cek_visual.png
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from contextlib import closing
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import polars.selectors as cs

# Redam warning cache Streamlit saat dijalankan sebagai skrip biasa
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

sys.path.insert(0, os.path.abspath("."))
from src import data, forecasting as fcst  # noqa: E402

# =============================================================================
# Konfigurasi
# =============================================================================
HORIZON = 6          # bulan ke depan
TEST = 6             # bulan terakhir untuk backtest
N_JOBS = -1          # -1 = semua core; 1 jika ingin tanpa paralel
OBJECTIVE = "blend"  # rata-rata "log" (log1p) dan "tweedie" (optimal untuk hujan & fire)

# Indeks iklim global (ONI/DMI). Tambahkan "dmi" bila ingin ikut dipakai; None = tanpa indeks global
IKLIM_GLOBAL_PATH = "data/iklim_global_kalimantan.csv"
IKLIM_GLOBAL_KOLOM: list[str] | None = ["oni"]

OUTPUT_DIR = "output_dw"

# Tampilkan semua kolom saat mencetak tabel Polars di terminal
pl.Config.set_tbl_cols(-1)


# =============================================================================
# Helper Konversi & SQLite
# =============================================================================
def to_polars(df: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    """Konversi DataFrame ke Polars, tangani kolom mixed-type, dan seragamkan 'bulan' ke pl.Date."""
    if isinstance(df, pl.DataFrame):
        pl_df = df
    else:
        df_clean = df.copy()
        for col in df_clean.columns:
            if df_clean[col].dtype == object:
                non_null = df_clean[col].dropna()
                if not non_null.empty and non_null.map(lambda x: isinstance(x, str)).any():
                    df_clean[col] = df_clean[col].astype("string")
        pl_df = pl.from_pandas(df_clean)

    if "bulan" in pl_df.columns and pl_df.schema["bulan"] != pl.Date:
        pl_df = pl_df.with_columns(pl.col("bulan").cast(pl.Date))
    return pl_df


def to_pandas(df: pl.DataFrame | pd.DataFrame) -> pd.DataFrame:
    """Konversi ke Pandas khusus untuk batas pemanggilan modul src/* yang masih berbasis Pandas."""
    pdf = df.to_pandas() if isinstance(df, pl.DataFrame) else df
    if "bulan" in pdf.columns:
        pdf["bulan"] = pd.to_datetime(pdf["bulan"])
    return pdf


def write_polars_to_sqlite(
    df: pl.DataFrame, table_name: str, con: sqlite3.Connection
) -> None:
    """Simpan Polars DataFrame ke SQLite (mode replace) tanpa dependensi SQLAlchemy."""
    date_cols = [
        c for c, dt in df.schema.items() if dt == pl.Date or isinstance(dt, pl.Datetime)
    ]
    if date_cols:
        df = df.with_columns(
            [pl.col(c).dt.strftime("%Y-%m-%d").alias(c) for c in date_cols]
        )

    def _sql_type(dtype: pl.DataType) -> str:
        if dtype.is_integer() or dtype == pl.Boolean:
            return "INTEGER"
        if dtype.is_float():
            return "REAL"
        return "TEXT"

    cols_def = ", ".join(f'"{c}" {_sql_type(dt)}' for c, dt in df.schema.items())
    col_names = ", ".join(f'"{c}"' for c in df.columns)
    placeholders = ", ".join(["?"] * df.width)

    cur = con.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    cur.execute(f'CREATE TABLE "{table_name}" ({cols_def})')
    cur.executemany(
        f'INSERT INTO "{table_name}" ({col_names}) VALUES ({placeholders})',
        df.iter_rows(),
    )
    con.commit()


def ringkas_metrik(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Hitung mean & median per variabel."""
    exprs: list[pl.Expr] = []
    for c in cols:
        exprs.append(pl.col(c).mean().round(2).alias(f"{c}_mean"))
        exprs.append(pl.col(c).median().round(2).alias(f"{c}_median"))
    return df.group_by("variabel").agg(exprs).sort("variabel")


# =============================================================================
# Visualisasi
# =============================================================================
def plot_satu_wilayah(
    wil: pl.DataFrame,
    monthly: pl.DataFrame,
    forecast: pl.DataFrame,
    save_path: str | None = None,
) -> None:
    """Plot histori 48 bulan terakhir + forecast untuk wilayah pertama."""
    wid = int(wil["id_wilayah"][0])
    label_wil = str(wil.filter(pl.col("id_wilayah") == wid)["label"][0])

    fig, axes = plt.subplots(2, 3, figsize=(17, 7))
    for ax, v in zip(axes.ravel(), fcst.VARS):
        h = monthly.filter(pl.col("id_wilayah") == wid).sort("bulan").tail(48)
        f = forecast.filter(
            (pl.col("id_wilayah") == wid) & (pl.col("variabel") == v)
        ).sort("bulan")

        ax.plot(h["bulan"].to_list(), h[v].to_list(), label="histori")
        ax.plot(f["bulan"].to_list(), f["nilai"].to_list(), "--o", label="forecast")
        ax.fill_between(
            f["bulan"].to_list(),
            f["batas_bawah"].to_list(),
            f["batas_atas"].to_list(),
            alpha=0.2,
        )
        ax.set_title(fcst.VAR_LABEL[v])
        ax.legend()

    axes.ravel()[-1].axis("off")
    fig.suptitle(label_wil)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Grafik tersimpan: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# =============================================================================
# Main Pipeline
# =============================================================================
def main(
    skip_validasi: bool = False,
    no_plot: bool = False,
    save_plot: str | None = None,
) -> None:
    print("DB:", data.DB_PATH, "| xgboost tersedia:", fcst.HAS_XGB)

    # -------------------------------------------------------------------------
    # 1. Agregasi bulanan
    # -------------------------------------------------------------------------
    monthly_all_raw = data.load_monthly()
    monthly_raw = data.drop_incomplete_last_month(monthly_all_raw)

    monthly_all = to_polars(monthly_all_raw)
    monthly = to_polars(monthly_raw)

    max_all = monthly_all["bulan"].max()
    min_train = monthly["bulan"].min()
    max_train = monthly["bulan"].max()

    print("Bulan terakhir (semua data)   :", max_all)
    print("Bulan terakhir (dipakai latih):", max_train)
    print(
        "Jumlah wilayah:",
        monthly["id_wilayah"].n_unique(),
        "| rentang:",
        min_train,
        "-",
        max_train,
    )
    print(monthly.head())

    # -------------------------------------------------------------------------
    # 2. Jalankan forecasting
    # -------------------------------------------------------------------------
    exog_for_fcst: Any = None
    if IKLIM_GLOBAL_KOLOM:
        raw_exog = fcst.load_iklim_global(IKLIM_GLOBAL_PATH)
        if isinstance(raw_exog, pl.DataFrame):
            date_col = [c for c in raw_exog.columns if c not in IKLIM_GLOBAL_KOLOM][0]
            exog_pl = raw_exog.select([date_col, *IKLIM_GLOBAL_KOLOM])
            last_exog = (
                exog_pl.drop_nulls()
                .select(pl.col(date_col).cast(pl.Date).max())
                .item()
            )
            exog_for_fcst = exog_pl
        else:
            exog_pd = raw_exog[IKLIM_GLOBAL_KOLOM]
            exog_pl = pl.from_pandas(exog_pd.reset_index())
            idx_name = exog_pl.columns[0]
            last_exog = (
                exog_pl.drop_nulls()
                .select(pl.col(idx_name).cast(pl.Date).max())
                .item()
            )
            exog_for_fcst = exog_pd

        print(
            "Indeks global dipakai:",
            IKLIM_GLOBAL_KOLOM,
            "| data terakhir ada:",
            last_exog,
        )

    # Bulan berjalan (belum lengkap) sebagai batas bawah prediksi bulan tersebut
    partial = monthly_all.filter(pl.col("bulan") > max_train)

    forecast_raw, metrics_raw, backtest_raw = fcst.run_forecast(
        to_pandas(monthly),
        horizon=HORIZON,
        test=TEST,
        n_jobs=N_JOBS,
        floor=to_pandas(partial),
        objective=OBJECTIVE,
        exog=exog_for_fcst,
    )

    forecast = to_polars(forecast_raw)
    metrics = to_polars(metrics_raw)
    backtest = to_polars(backtest_raw)

    print(forecast.shape, metrics.shape)
    print("Bulan forecast:", forecast["bulan"].min(), "->", forecast["bulan"].max())
    print(forecast.head())

    # -------------------------------------------------------------------------
    # 3. Evaluasi akurasi (backtest 1 bulan ke depan): MAE, Akurasi, RMSE
    # -------------------------------------------------------------------------
    cols = ["mae", "akurasi", "rmse"]
    sel = metrics.filter(pl.col("dipilih") == 1)
    print("\n== Metrik model terpilih (rata-rata & median seluruh wilayah) ==")
    print(ringkas_metrik(sel, cols))

    nv = metrics.filter(pl.col("model") == "seasonal_naive")
    print("\n== Pembanding seasonal naive (fire & high) ==")
    print(ringkas_metrik(nv, cols))

    print("\n== Jumlah series per model ==")
    series_per_model = (
        metrics.group_by(["variabel", "model"])
        .len()
        .pivot(on="model", index="variabel", values="len")
        .fill_null(0)
        .sort("variabel")
    )
    print(series_per_model)

    # -------------------------------------------------------------------------
    # 3b. Validasi split 70/15/15 + walk-forward
    # -------------------------------------------------------------------------
    wil = to_polars(data.load_wilayah())
    validasi: pl.DataFrame | None = None

    if not skip_validasi:
        prov = (
            wil.select(["id_wilayah", "PROVINSI"])
            .to_pandas()
            .set_index("id_wilayah")["PROVINSI"]
        )
        validasi_raw = fcst.evaluate_split(
            to_pandas(monthly), provinsi=prov, exog=exog_for_fcst
        )
        validasi = to_polars(validasi_raw)

        i_tr, i_va = fcst.split_bounds(monthly["bulan"].n_unique())
        bl = monthly["bulan"].unique().sort().to_list()
        print(
            f"\nLatih: {bl[0]} - {bl[i_tr - 1]} | "
            f"Validasi: {bl[i_tr]} - {bl[i_va - 1]} | "
            f"Uji: {bl[i_va]} - {bl[-1]}"
        )

        v = validasi.filter(
            (pl.col("horizon") == "semua") & (pl.col("level") == "kab")
        )
        pivot_val = (
            v.pivot(
                on="model",
                index=["variabel", "blok", "kelompok"],
                values="MAE",
                aggregate_function="mean",
            )
            .with_columns(cs.numeric().round(2))
            .sort(["variabel", "blok", "kelompok"])
        )
        print(pivot_val)

    # -------------------------------------------------------------------------
    # 4. Simpan hasil (SQLite + CSV)
    # -------------------------------------------------------------------------
    out = forecast.with_columns(pl.col("bulan").dt.strftime("%Y-%m-%d"))
    backtest_out = backtest.with_columns(pl.col("bulan").dt.strftime("%Y-%m-%d"))

    with closing(sqlite3.connect(data.DB_PATH)) as con:
        write_polars_to_sqlite(out, "forecast_fireclimate", con)
        write_polars_to_sqlite(metrics, "forecast_metrics", con)
        write_polars_to_sqlite(backtest_out, "forecast_backtest", con)
        if validasi is not None:
            write_polars_to_sqlite(validasi, "forecast_validasi", con)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out.write_csv(os.path.join(OUTPUT_DIR, "forecast_fireclimate.csv"))
    metrics.write_csv(os.path.join(OUTPUT_DIR, "forecast_metrics.csv"))
    backtest_out.write_csv(os.path.join(OUTPUT_DIR, "forecast_backtest.csv"))
    if validasi is not None:
        validasi.write_csv(os.path.join(OUTPUT_DIR, "forecast_validasi.csv"))

    saved_tables = "forecast_fireclimate, forecast_metrics, forecast_backtest"
    if validasi is not None:
        saved_tables += ", forecast_validasi"
    print(f"\nTersimpan: {saved_tables}")

    # -------------------------------------------------------------------------
    # 5. Cek visual satu wilayah
    # -------------------------------------------------------------------------
    if not no_plot:
        plot_satu_wilayah(wil, monthly, forecast, save_path=save_plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline Forecasting Fire Alert & Iklim (Polars)"
    )
    parser.add_argument(
        "--skip-validasi",
        action="store_true",
        help="Lewati tahap validasi walk-forward (bagian 3b) yang memakan waktu lama.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Jangan tampilkan/simpan grafik cek visual.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Simpan grafik ke file (mis. output_dw/cek_visual.png) alih-alih plt.show().",
    )
    args = parser.parse_args()
    main(
        skip_validasi=args.skip_validasi,
        no_plot=args.no_plot,
        save_plot=args.save_plot,
    )