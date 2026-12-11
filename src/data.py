"""Akses data warehouse (SQLite) untuk notebook & dashboard."""
import calendar
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("DW_DB_PATH", ROOT / "output_dw" / "dw_fire_tcl.db"))


def _cache(fn):
    try:
        import streamlit as st
        return st.cache_data(show_spinner=False)(fn)
    except Exception:
        return fn


def query(sql, params=()):
    with closing(sqlite3.connect(DB_PATH)) as con:
        return pd.read_sql(sql, con, params=params)


def table_exists(name):
    return not query("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).empty


def drop_incomplete_last_month(m: pd.DataFrame) -> pd.DataFrame:
    """Buang bulan terakhir jika datanya belum lengkap (mis. baru sampai tanggal 15)."""
    last = m["bulan"].max()
    if m.loc[m["bulan"] == last, "n_hari"].max() < calendar.monthrange(last.year, last.month)[1]:
        return m[m["bulan"] < last]
    return m


@_cache
def load_wilayah():
    # kolom geometry (WKT, besar) sengaja tidak dibaca agar dashboard tetap ringan
    w = query("SELECT id_wilayah, KODE_PROV, KODE_KK, KOTA, PROVINSI FROM dim_wilayah ORDER BY PROVINSI, KOTA")
    w["label"] = w["KOTA"] + " – " + w["PROVINSI"]
    return w


@_cache
def load_monthly():
    """Agregasi fact_fireclimate ke bulanan: fire/high/rainfall dijumlah, suhu/kelembaban dirata-rata."""
    m = query("""
        SELECT f.id_wilayah, substr(t.tanggal,1,7) || '-01' AS bulan, COUNT(*) AS n_hari,
               SUM(f.jumlah_fire_alert) AS fire, SUM(f.jumlah_high_confidence) AS high,
               AVG(f.temperature) AS temperature, SUM(f.rainfall) AS rainfall, AVG(f.humidity) AS humidity
        FROM fact_fireclimate f JOIN dim_tanggal t USING (id_tanggal)
        GROUP BY f.id_wilayah, substr(t.tanggal,1,7)""")
    m["bulan"] = pd.to_datetime(m["bulan"])
    return m


@_cache
def load_tcl():
    return query("""
        SELECT f.id_wilayah, t.tahun, d.driver, f.tree_cover_loss
        FROM fact_tcl f JOIN dim_tanggal t USING (id_tanggal) JOIN dim_drivers d USING (id_driver)""")


@_cache
def load_forecast():
    if not table_exists("forecast_fireclimate"):
        return None
    f = query("SELECT * FROM forecast_fireclimate")
    f["bulan"] = pd.to_datetime(f["bulan"])
    return f


@_cache
def load_metrics():
    return query("SELECT * FROM forecast_metrics") if table_exists("forecast_metrics") else None


@_cache
def load_daily():
    """fact_fireclimate harian per kab/kota: fire, high, temperature, rainfall (mm/hari), humidity."""
    x = query("""
        SELECT f.id_wilayah, t.tanggal, f.jumlah_fire_alert AS fire, f.jumlah_high_confidence AS high,
               f.temperature, f.rainfall, f.humidity
        FROM fact_fireclimate f JOIN dim_tanggal t USING (id_tanggal)""")
    x["tanggal"] = pd.to_datetime(x["tanggal"])
    return x


@_cache
def load_hotspots(ids, start, end, limit=20000):
    """Titik hotspot (fact_hotspot) pada wilayah `ids` dan rentang tanggal [start, end] (YYYY-MM-DD).
    Return (DataFrame berisi maks `limit` titik dengan FRP tertinggi, total titik yang memenuhi filter)."""
    ids = [int(i) for i in ids]
    ph = ",".join("?" * len(ids))
    base = (f"FROM fact_hotspot h JOIN dim_tanggal t USING (id_tanggal) "
            f"WHERE h.id_wilayah IN ({ph}) AND t.tanggal BETWEEN ? AND ?")
    args = (*ids, str(start), str(end))
    total = int(query("SELECT COUNT(*) AS n " + base, args)["n"][0])
    pts = query("SELECT h.latitude, h.longitude, h.confidence, h.frp, h.acq_time, t.tanggal " + base +
                " ORDER BY h.frp DESC LIMIT ?", (*args, int(limit)))
    return pts, total


@_cache
def load_backtest():
    if not table_exists("forecast_backtest"):
        return None
    b = query("SELECT * FROM forecast_backtest")
    b["bulan"] = pd.to_datetime(b["bulan"])
    return b


@_cache
def load_geojson(ids):
    """GeoJSON ringan (geometri disederhanakan) untuk wilayah `ids`; None bila dim_wilayah belum punya geometry."""
    from . import geo
    cols = [r for r in query("PRAGMA table_info(dim_wilayah)")["name"]]
    if "geometry" not in cols:
        return None
    ids = [int(i) for i in ids]
    rows = query(f"SELECT id_wilayah, geometry FROM dim_wilayah WHERE id_wilayah IN ({','.join('?' * len(ids))})", ids)
    fc = geo.to_geojson(zip(rows["id_wilayah"], rows["geometry"]))
    return fc if fc["features"] else None
