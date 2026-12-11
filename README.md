# Dashboard Fire Alert Kalimantan

Data Warehouse, forecasting 1–6 bulan (XGBoost / ETS), prioritas wilayah (AHP-SAW), dan dashboard Streamlit
untuk 56 kabupaten/kota di Kalimantan. Proyek skripsi Program Studi Sistem Informasi, Universitas Tarumanagara.

## Struktur
```
app/Home.py, app/pages/        dashboard Streamlit: Monitoring, Forecasting, Ranking
src/                           ahp_saw.py, forecasting.py, data.py, views.py, charts.py, theme.py, ui.py, ...
etl.ipynb                      ETL dari 4 CSV mentah -> output_dw/dw_fire_tcl.db
processforecasting.py          forecasting 1-6 bulan + validasi (70/15/15 dan walk-forward) -> tabel forecast_*
run_paper_experiments*.py      eksperimen evaluasi model
load_existing_dw.py, check_db.py   muat dan periksa isi database
output_dw/                     dw_fire_tcl.db (Git LFS) dan CSV hasil forecasting
data/                          CSV mentah (FireAlert_Kalimantan.csv tidak disertakan, lihat di bawah)
```

## Data mentah
Folder `data/` berisi `Climate_Kalimantan.csv`, `TreeCoverLoss_Kalimantan.csv`, dan `BatasAdministrasi_Kalimantan.csv`.
`FireAlert_Kalimantan.csv` (sekitar 213 MB) tidak ada di repositori karena melebihi batas ukuran file GitHub.
Letakkan file tersebut di `data/` hanya jika ingin menjalankan ulang ETL. Dashboard sendiri hanya membaca
`output_dw/dw_fire_tcl.db`.

## Menjalankan dashboard
```
git lfs install
git clone https://github.com/fesdiantorog-blip/Dashboard-Fire-Alert-Kalimantan.git
cd Dashboard-Fire-Alert-Kalimantan
pip install -r requirements.txt
streamlit run app/Home.py
```
Database di lokasi lain: set variabel lingkungan `DW_DB_PATH`.

## Menjalankan ulang pipeline (opsional)
```
# 1. jalankan etl.ipynb                 -> output_dw/dw_fire_tcl.db
# 2. python check_db.py
# 3. python processforecasting.py       -> tabel forecast_* di database dan CSV
# 4. streamlit run app/Home.py
```

## Skema fact constellation
`fact_fireclimate` (kab/kota x hari) · `fact_hotspot` (1 titik) · `fact_tcl` (kab/kota x tahun x driver),
berbagi `dim_wilayah` dan `dim_tanggal`; `dim_drivers` dipakai `fact_tcl`.

## Catatan
Fire alert adalah indikator frekuensi deteksi panas dari satelit, bukan luas area terbakar. Hasil forecasting dibaca
sebagai arah kecenderungan, bukan kepastian kejadian kebakaran.
