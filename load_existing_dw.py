"""Muat file dimensi & fact yang SUDAH ADA (CSV) ke database SQLite yang dibaca dashboard.

Pemakaian (dari root proyek):
    python load_existing_dw.py --dir lokasi/folder/csv
Nama file yang dicari:  dim_wilayah.csv, dim_tanggal.csv, dim_drivers.csv, fact_fireclimate.csv, fact_tcl.csv
(huruf besar/kecil pada nama file tidak masalah; ubah FILES di bawah bila nama file Anda berbeda)
"""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src import data

FILES = {t: f"{t}.csv" for t in ["dim_wilayah", "dim_tanggal", "dim_drivers", "fact_fireclimate", "fact_tcl"]}

# kolom wajib per tabel (nama kanonik yang dipakai dashboard)
REQUIRED = {
    "dim_wilayah": ["id_wilayah", "KODE_PROV", "KODE_KK", "KOTA", "PROVINSI"],
    "dim_tanggal": ["id_tanggal", "tanggal"],              # 'tahun' dibuat otomatis dari tanggal bila belum ada
    "dim_drivers": ["id_driver", "driver"],
    "fact_fireclimate": ["id_wilayah", "id_tanggal", "jumlah_fire_alert", "jumlah_high_confidence",
                         "temperature", "rainfall", "humidity"],
    "fact_tcl": ["id_wilayah", "id_tanggal", "id_driver", "tree_cover_loss"],
}
# nama alternatif -> nama kanonik (berlaku untuk semua tabel)
ALIASES = {"id_waktu": "id_tanggal", "prvinsi": "PROVINSI", "provinsi": "PROVINSI", "kota": "KOTA",
           "kode_prov": "KODE_PROV", "kode_kk": "KODE_KK", "date": "tanggal", "year": "tahun"}


def read_table(folder: Path, table: str) -> pd.DataFrame:
    hits = [p for p in folder.iterdir() if p.name.lower() == FILES[table].lower()]
    if not hits:
        raise FileNotFoundError(f"{FILES[table]} tidak ditemukan di {folder}")
    df = pd.read_csv(hits[0])
    canon = {c.lower(): c for c in REQUIRED[table]}
    ren = {}
    for c in df.columns:
        key = c.strip().lower()
        if key in canon: ren[c] = canon[key]
        elif key in ALIASES: ren[c] = ALIASES[key]
    df = df.rename(columns=ren)
    missing = [c for c in REQUIRED[table] if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: kolom wajib tidak ada {missing}. Kolom di file Anda: {list(df.columns)}")
    return df


def main(folder: Path):
    t = {name: read_table(folder, name) for name in FILES}

    # dim_tanggal: pastikan 'tanggal' berformat YYYY-MM-DD dan ada 'tahun'
    dt = t["dim_tanggal"]
    dt["tanggal"] = pd.to_datetime(dt["tanggal"])
    if "tahun" not in dt.columns:
        dt["tahun"] = dt["tanggal"].dt.year
    dt["tanggal"] = dt["tanggal"].dt.strftime("%Y-%m-%d")

    # validasi integritas referensial & grain
    for fact, keys in {"fact_fireclimate": ["id_wilayah", "id_tanggal"],
                       "fact_tcl": ["id_wilayah", "id_tanggal", "id_driver"]}.items():
        for k, dim in {"id_wilayah": "dim_wilayah", "id_tanggal": "dim_tanggal", "id_driver": "dim_drivers"}.items():
            if k in t[fact].columns:
                bad = (~t[fact][k].isin(t[dim][k])).sum()
                assert bad == 0, f"{fact}.{k}: {bad} baris tidak ada di {dim}"
        dup = t[fact].duplicated(keys).sum()
        assert dup == 0, f"{fact}: {dup} baris duplikat pada grain {keys}"
    print("Validasi FK & grain: OK")

    data.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(data.DB_PATH)) as con:
        for name, df in t.items():
            df.to_sql(name, con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_fc ON fact_fireclimate(id_wilayah, id_tanggal)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_tcl ON fact_tcl(id_wilayah, id_tanggal, id_driver)")
        con.commit()
    print(f"Tersimpan di {data.DB_PATH}:", {n: len(d) for n, d in t.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="output_dw", help="folder berisi CSV dimensi & fact")
    main(Path(ap.parse_args().dir))
