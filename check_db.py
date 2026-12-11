"""Periksa database warehouse SQLite sebelum dipakai dashboard.
    py check_db.py                      -> memeriksa output_dw/dw_fire_tcl.db (atau DW_DB_PATH)
    py check_db.py "C:\\lokasi\\dw.db"   -> memeriksa file tertentu"""
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from src import data
from load_existing_dw import REQUIRED

path = Path(sys.argv[1]) if len(sys.argv) > 1 else data.DB_PATH
print("Database:", path)
if not path.exists():
    sys.exit("TIDAK DITEMUKAN. Salin file .db ke folder output_dw\\ dengan nama dw_fire_tcl.db, "
             "atau jalankan: py check_db.py \"path\\ke\\file.db\"")

ok = True
with closing(sqlite3.connect(path)) as con:
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("Tabel di database:", tables)
    cols = {}
    for t in REQUIRED:
        if t not in tables:
            print(f"[X] tabel {t} tidak ada"); ok = False; continue
        cols[t] = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        miss = [c for c in REQUIRED[t] if c not in cols[t]]
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"[{'X' if miss else 'OK'}] {t}: {n:,} baris" + (f" | kolom kurang: {miss} (ada: {cols[t]})" if miss else ""))
        ok &= not miss
    if ok:
        if "tahun" not in cols["dim_tanggal"]:
            print("[X] dim_tanggal tidak punya kolom 'tahun' (dibutuhkan untuk TCL)"); ok = False
        for fact, k, dim in [("fact_fireclimate", "id_wilayah", "dim_wilayah"), ("fact_fireclimate", "id_tanggal", "dim_tanggal"),
                             ("fact_tcl", "id_wilayah", "dim_wilayah"), ("fact_tcl", "id_tanggal", "dim_tanggal"),
                             ("fact_tcl", "id_driver", "dim_drivers")]:
            bad = con.execute(f"SELECT COUNT(*) FROM {fact} f LEFT JOIN {dim} d ON f.{k}=d.{k} WHERE d.{k} IS NULL").fetchone()[0]
            print(f"[{'X' if bad else 'OK'}] FK {fact}.{k} -> {dim}: {bad} baris yatim"); ok &= bad == 0
        r = con.execute("SELECT MIN(t.tanggal), MAX(t.tanggal) FROM fact_fireclimate f JOIN dim_tanggal t USING(id_tanggal)").fetchone()
        y = con.execute("SELECT MIN(t.tahun), MAX(t.tahun) FROM fact_tcl f JOIN dim_tanggal t USING(id_tanggal)").fetchone()
        print("Rentang fire & iklim:", r, "| rentang TCL (tahun):", y)
    if ok and "geometry" in cols["dim_wilayah"]:
        g = con.execute("SELECT COUNT(*), SUM(geometry IS NOT NULL) FROM dim_wilayah").fetchone()
        print(f"[{'OK' if g[0] == g[1] else 'X'}] dim_wilayah.geometry: terisi {g[1]} dari {g[0]} wilayah")
    if ok and "fact_hotspot" in tables:
        n = con.execute("SELECT COUNT(*) FROM fact_hotspot").fetchone()[0]
        print(f"[OK] fact_hotspot: {n:,} baris (titik hotspot)")
        for k, dim in [("id_wilayah", "dim_wilayah"), ("id_tanggal", "dim_tanggal")]:
            bad = con.execute(f"SELECT COUNT(*) FROM fact_hotspot f LEFT JOIN {dim} d ON f.{k}=d.{k} WHERE d.{k} IS NULL").fetchone()[0]
            print(f"[{'X' if bad else 'OK'}] FK fact_hotspot.{k} -> {dim}: {bad} baris yatim"); ok &= bad == 0
    elif ok:
        print("fact_hotspot: belum ada (jalankan etl_fact_hotspot.ipynb bila ingin peta titik)")
    print("Tabel forecast:", "ADA" if "forecast_fireclimate" in tables else "belum ada (jalankan forecasting.ipynb)")
print("\nHASIL:", "SIAP dipakai dashboard" if ok else "ADA MASALAH, perbaiki yang bertanda [X]")
