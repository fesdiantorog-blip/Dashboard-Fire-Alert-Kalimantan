"""Komponen UI bersama untuk dashboard Streamlit."""
import streamlit as st

from . import data

ALL_KOTA = "Semua kab/kota"


def require_db():
    if not data.DB_PATH.exists():
        st.error(f"Database warehouse tidak ditemukan: `{data.DB_PATH}`. "
                 "Jalankan `etl_fact_constellation.ipynb` atau `load_existing_dw.py` terlebih dahulu "
                 "(atau set variabel lingkungan DW_DB_PATH).")
        st.stop()


def scope_filter(wil, col_prov, col_kota, key, collapsed=False):
    """Filter provinsi (wajib) + kab/kota (opsional). Kab/kota kosong = agregat seluruh kab/kota di provinsi.
    Return dict: prov, ids (cakupan terpilih), prov_ids (semua kab/kota di provinsi), label, is_kota."""
    lv = "collapsed" if collapsed else "visible"
    prov = col_prov.selectbox("Provinsi", sorted(wil["PROVINSI"].unique()), key=f"{key}_prov", label_visibility=lv)
    sub = wil[wil["PROVINSI"] == prov]
    kota = col_kota.selectbox("Kabupaten/Kota", [ALL_KOTA] + sub["KOTA"].tolist(), key=f"{key}_kota", label_visibility=lv)
    prov_ids = [int(i) for i in sub["id_wilayah"]]
    if kota == ALL_KOTA:
        return dict(prov=prov, ids=prov_ids, prov_ids=prov_ids, label=prov, is_kota=False)
    wid = int(sub.loc[sub["KOTA"] == kota, "id_wilayah"].iloc[0])
    return dict(prov=prov, ids=[wid], prov_ids=prov_ids, label=f"{kota}, {prov}", is_kota=True)
