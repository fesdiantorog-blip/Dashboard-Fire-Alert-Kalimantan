"""[LEGACY] Forecasting per-wilayah (rekursif). Dipakai hanya untuk suhu, hujan, kelembaban oleh src/forecasting.py (v2).
Evaluasi: backtest pada `test` bulan terakhir (data latih = periode awal, data uji = periode akhir, tanpa diacak).
Metrik evaluasi: MAE, RMSE, Akurasi (100 - WAPE; stabil walau ada titik aktual bernilai 0)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

VARS = ["fire", "high", "temperature", "rainfall", "humidity"]
VAR_LABEL = {
    "fire": "Fire Alert (hotspot/bulan)",
    "high": "High Confidence (hotspot/bulan)",
    "temperature": "Suhu (°C)",
    "rainfall": "Curah Hujan (mm/bulan)",
    "humidity": "Kelembaban (%)",
}
LOG_VARS = {"fire", "high", "rainfall"}   # non-negatif & miring -> dimodelkan pada skala log1p
SEASON = 12
MODEL_NAME = "xgboost"

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:  # xgboost belum terpasang
    XGBRegressor, HAS_XGB = None, False

# Hyperparameter XGBoost: sengaja kecil/konservatif karena tiap series hanya ~100-300 titik bulanan.
XGB_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=2, reg_lambda=1.0, objective="reg:squarederror", n_jobs=1, random_state=42, verbosity=0)
XGB_LAGS = (1, 2, 3, 6, 12)
XGB_MIN_ROWS = 24      # minimal baris latih setelah lag dibuat


def _fwd(v, name):
    return np.log1p(np.clip(v, 0, None)) if name in LOG_VARS else np.asarray(v, float)


def _post(v, name):
    v = np.asarray(v, float)
    if name in LOG_VARS:
        return np.clip(np.expm1(v), 0, None)
    if name == "humidity":
        return np.clip(v, 0, 100)
    return v


def seasonal_naive(y, h, m=SEASON):
    y = np.asarray(y, float)
    if len(y) >= m:
        base = y[-m:]
        mean = np.array([base[i % m] for i in range(h)])
        resid = y[m:] - y[:-m]
    else:
        mean = np.repeat(y.mean() if len(y) else 0.0, h)
        resid = y - y.mean() if len(y) > 1 else np.array([0.0])
    sigma = float(np.std(resid)) if len(resid) > 1 else 0.0
    return mean, mean - 1.96 * sigma, mean + 1.96 * sigma


def _xgb_features(hist, month):
    """Fitur satu titik waktu dari riwayat `hist` (array, sudah pada skala model) dan nomor bulan 1-12."""
    h = np.asarray(hist, float)
    f = [h[-l] for l in XGB_LAGS]
    f += [h[-3:].mean(), h[-12:].mean(), np.sin(2 * np.pi * month / SEASON), np.cos(2 * np.pi * month / SEASON)]
    return f


def xgb_forecast(y, h, m=SEASON, start_month=None):
    """XGBoost dengan lag (1,2,3,6,12), rata-rata bergulir 3/12 bulan, dan bulan (sin/cos).
    Forecast bersifat rekursif: prediksi bulan t dipakai sebagai lag bulan t+1.
    `y` pada skala model (log1p untuk fire/high/rainfall). `start_month` = bulan kalender (1-12) dari y[0];
    bila None dianggap Januari. Interval 95% = prediksi ± 1.96 * sigma residual in-sample, melebar sesuai sqrt(langkah)."""
    if not HAS_XGB:
        raise RuntimeError("xgboost belum terpasang")
    y = np.asarray(y, float)
    lag_max = max(XGB_LAGS)
    if len(y) - lag_max < XGB_MIN_ROWS:
        raise ValueError("data terlalu pendek untuk XGBoost")
    sm = 1 if start_month is None else int(start_month)
    month_of = lambda i: (sm - 1 + i) % SEASON + 1          # bulan kalender indeks ke-i

    X = np.array([_xgb_features(y[:i], month_of(i)) for i in range(lag_max, len(y))])
    t = y[lag_max:]
    model = XGBRegressor(**XGB_PARAMS).fit(X, t)
    sigma = float(np.std(t - model.predict(X)))

    hist = list(y)
    mean = np.empty(h)
    for k in range(h):
        mean[k] = float(model.predict(np.array([_xgb_features(hist, month_of(len(hist)))]))[0])
        hist.append(mean[k])
    band = 1.96 * sigma * np.sqrt(np.arange(1, h + 1))
    return mean, mean - band, mean + band


def compute_metrics(actual, pred):
    """MAE, RMSE, Akurasi(%) = 100 - WAPE, dibatasi minimal 0. WAPE = sum|aktual-prediksi| / sum(aktual) x 100
    (NaN bila total aktual 0)."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    tot = float(np.abs(actual).sum())
    akurasi = float(max(0.0, 100.0 - np.abs(err).sum() / tot * 100)) if tot > 1e-9 else np.nan
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2))), akurasi


def forecast_series(y, name, h=6, test=6, start_month=None):
    """Backtest XGBoost pada `test` bulan terakhir -> fit ulang pada seluruh data -> forecast h bulan.
    Bila series terlalu pendek untuk XGBoost (atau xgboost belum terpasang), dipakai seasonal naive sebagai cadangan
    agar kab/kota tetap punya forecast; barisnya diberi nama model 'seasonal_naive'."""
    y = np.asarray(y, float)
    yt = _fwd(y, name)
    use_xgb = HAS_XGB and len(y) - max(XGB_LAGS) >= XGB_MIN_ROWS
    scores, bt, model = {}, None, MODEL_NAME
    if use_xgb:
        if len(y) - test - max(XGB_LAGS) >= XGB_MIN_ROWS:                       # cukup data untuk backtest
            try:
                pred = _post(xgb_forecast(yt[:-test], test, start_month=start_month)[0], name)
                scores[MODEL_NAME] = compute_metrics(y[-test:], pred)             # (mae, rmse, akurasi)
                bt = (y[-test:], pred)                                            # (aktual, prediksi) uji
            except Exception:
                pass
        try:
            mean, lo, hi = xgb_forecast(yt, h, start_month=start_month)
        except Exception:
            use_xgb = False
    if not use_xgb:
        model, bt, scores = "seasonal_naive", None, {}
        mean, lo, hi = seasonal_naive(yt, h)
    return dict(model=model, mean=_post(mean, name), lo=_post(lo, name), hi=_post(hi, name), scores=scores, bt=bt)


def _one_wilayah(wid, g, full, future, horizon, test):
    g = g.set_index("bulan").reindex(full)
    res, n_latih = {}, {}
    for v in VARS:
        if v not in g.columns:
            continue
        s = g[v].fillna(0) if v in ("fire", "high") else g[v].interpolate(limit_direction="both")
        if s.isna().all():
            continue
        res[v], n_latih[v] = forecast_series(s.to_numpy(), v, horizon, test, start_month=full[0].month), int(len(s))
    if "fire" in res and "high" in res:            # high confidence tidak boleh melebihi total fire alert
        f, h = res["fire"], res["high"]
        h["mean"] = np.minimum(h["mean"], f["mean"])
        h["hi"] = np.minimum(h["hi"], f["hi"])
        h["lo"] = np.minimum(h["lo"], h["mean"])
    bt_pairs = {v: [np.asarray(r["bt"][0], float), np.asarray(r["bt"][1], float)] for v, r in res.items() if r["bt"] is not None}
    if "fire" in bt_pairs and "high" in bt_pairs:
        bt_pairs["high"][1] = np.minimum(bt_pairs["high"][1], bt_pairs["fire"][1])
    rows, mets, bts = [], [], []
    for v, (act, prd) in bt_pairs.items():
        bts.append(pd.DataFrame({"id_wilayah": wid, "variabel": v, "bulan": full[-len(act):], "aktual": act,
                                 "prediksi": prd, "model": res[v]["model"]}))
    for v, r in res.items():
        rows.append(pd.DataFrame({"id_wilayah": wid, "variabel": v, "bulan": future, "nilai": r["mean"],
                                  "batas_bawah": r["lo"], "batas_atas": r["hi"], "model": r["model"]}))
        # satu baris metrik per model kandidat; dipilih=1 untuk model yang dipakai pada forecast
        for k, (mae, rmse, akurasi) in (r["scores"] or {r["model"]: (np.nan, np.nan, np.nan)}).items():
            mets.append({"id_wilayah": wid, "variabel": v, "model": k, "mae": mae, "akurasi": akurasi, "rmse": rmse,
                         "dipilih": int(k == r["model"]), "n_bulan_latih": n_latih[v]})
    return rows, mets, bts


def run_forecast(monthly: pd.DataFrame, horizon=6, test=6, n_jobs=1):
    """Return (forecast, metrik, backtest). monthly: kolom id_wilayah, bulan, fire, high, temperature, rainfall, humidity (bulan lengkap saja)."""
    m = monthly.copy()
    m["bulan"] = pd.to_datetime(m["bulan"])
    full = pd.date_range(m["bulan"].min(), m["bulan"].max(), freq="MS")
    future = pd.date_range(full[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    out = Parallel(n_jobs=n_jobs)(
        delayed(_one_wilayah)(wid, g, full, future, horizon, test) for wid, g in m.groupby("id_wilayah"))
    fc = pd.concat([d for rows, _, _ in out for d in rows], ignore_index=True)
    mt = pd.DataFrame([x for _, mets, _ in out for x in mets])
    parts = [d for _, _, bts in out for d in bts]
    bt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["id_wilayah", "variabel", "bulan", "aktual", "prediksi", "model"])
    return fc, mt, bt
