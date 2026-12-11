"""Forecasting v2.1:
- fire, high, dan rainfall memakai model PANEL global (1 model untuk seluruh kab/kota),
  prediksi LANGSUNG per horizon 1-6 bulan, fitur Climate-Lag + indeks global (ONI/DMI).
- temperature & humidity memakai Holt-Winters (ETS) per wilayah dengan backtest 1-step walk-forward.
- Antarmuka `run_forecast(...)` -> (forecast, metrik, backtest) & `compute_metrics` tetap sama untuk dashboard.
"""
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .forecasting_legacy import VARS, VAR_LABEL, compute_metrics, HAS_XGB, XGBRegressor

try:
    from sklearn.ensemble import HistGradientBoostingRegressor as _HGB
    HAS_SK = True
except Exception:
    _HGB, HAS_SK = None, False

PANEL_VARS = ("fire", "high", "rainfall")
CLIM_SMOOTH_VARS = ("temperature", "humidity")
HORIZONS = tuple(range(1, 7))
DEFAULT_EXOG_DELAY = {"oni": 1, "dmi": 3, "roni": 0}
MIN_HIST = 36            # bulan awal hanya dipakai sebagai riwayat fitur
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
CALIB_ORIGINS = 30       # jumlah origin walk-forward terakhir untuk kalibrasi pita ketidakpastian


# ------------------------------------------------------------------ data panel
class Panel:
    """Larik [wilayah x bulan] untuk fire, high, hujan, suhu, RH, VPD, dan indeks global."""

    def __init__(self, monthly, exog=None, exog_delay=None):
        m = monthly.copy()
        self.delay = dict(DEFAULT_EXOG_DELAY if exog_delay is None else exog_delay)
        m["bulan"] = pd.to_datetime(m["bulan"])
        self.months = pd.date_range(m["bulan"].min(), m["bulan"].max(), freq="MS")
        self.ids = sorted(m["id_wilayah"].unique())
        self.N, self.R = len(self.months), len(self.ids)

        def piv(c, zero):
            p = m.pivot(index="id_wilayah", columns="bulan", values=c).reindex(index=self.ids, columns=self.months)
            return (p.fillna(0) if zero else p.interpolate(axis=1, limit_direction="both").fillna(0)).to_numpy(float)

        self.F, self.H = piv("fire", True), piv("high", True)
        self.RN, self.TP, self.HU = piv("rainfall", False), piv("temperature", False), piv("humidity", False)
        es = 0.6108 * np.exp(17.27 * self.TP / (self.TP + 237.3))        # Tetens
        self.VPD = es * (1 - self.HU / 100.0)
        self.LF = np.log1p(np.clip(self.F, 0, None))
        self.LH = np.log1p(np.clip(self.H, 0, None))
        self.LR = np.log1p(np.clip(self.RN, 0, None))

        # Indeks iklim global (ONI / DMI): mendukung Pandas DataFrame maupun Polars DataFrame
        self.EX = {}
        if exog is not None:
            if hasattr(exog, "to_pandas"):
                ep = exog.to_pandas()
                date_col = [c for c in ep.columns if c not in self.delay][0]
                e = ep.set_index(date_col)
            else:
                e = exog.copy()
            e.index = pd.to_datetime(e.index)
            for c in e.columns:
                # ffill agar nilai terakhir yang sudah rilis tetap terbaca tanpa bocor ke masa depan
                self.EX[c] = e[c].reindex(self.months).ffill().to_numpy(float)

    def month_of(self, t):
        return (self.months[0].month - 1 + t) % 12 + 1


def _features(P, s, h):
    """Fitur lintas variabel pada origin s untuk horizon h (bebas kebocoran masa depan)."""
    t, f = s + h, {}
    for nm, X in (("lf", P.LF), ("lh", P.LH), ("lr", P.LR), ("tp", P.TP), ("hu", P.HU), ("vpd", P.VPD)):
        lags = (0, 1, 2, 5, 11) if nm in ("lf", "lh", "lr") else (0, 1, 2, 5)
        for l in lags:
            f[f"{nm}_{l}"] = X[:, s - l]
        f[f"{nm}_m3"] = X[:, s - 2:s + 1].mean(1)
        f[f"{nm}_std3"] = X[:, s - 2:s + 1].std(1)
        f[f"{nm}_m12"] = X[:, s - 11:s + 1].mean(1)

    # Akumulasi hujan & anomali tahunan lintas variabel (YoY)
    f["rain_cum2"] = P.RN[:, s - 1:s + 1].sum(1)
    f["rain_cum3"] = P.RN[:, s - 2:s + 1].sum(1)
    f["lr_anom"] = P.LR[:, s - 2:s + 1].mean(1) - P.LR[:, s - 14:s - 11].mean(1)
    f["hu_anom"] = P.HU[:, s - 2:s + 1].mean(1) - P.HU[:, s - 14:s - 11].mean(1)
    f["tp_anom"] = P.TP[:, s - 2:s + 1].mean(1) - P.TP[:, s - 14:s - 11].mean(1)

    # Klimatologi bulan-sama tahun lalu & level dasar 3 tahun per wilayah
    for nm, X in (("lf", P.LF), ("lh", P.LH), ("lr", P.LR), ("tp", P.TP), ("hu", P.HU)):
        s1 = X[:, t - 12]
        s2 = X[:, t - 24] if t - 24 >= 0 else s1
        s3 = X[:, t - 36] if t - 36 >= 0 else s2
        f[f"{nm}_sea1"], f[f"{nm}_sea2"], f[f"{nm}_seam"] = s1, s2, (s1 + s2 + s3) / 3.0
        f[f"{nm}_lvl36"] = X[:, max(0, s - 35):s + 1].mean(1)

    # Indeks iklim global (ENSO ONI / DMI) dengan jeda publikasi
    for nm, x in P.EX.items():
        dl = P.delay.get(nm, 0)
        for l in (0, 1, 2, 5):
            f[f"{nm}_{l}"] = np.full(P.R, x[s - dl - l])
        f[f"{nm}_d3"] = np.full(P.R, x[s - dl] - x[s - dl - 3])

    mo = P.month_of(t)
    f["h"] = np.full(P.R, h)
    f["msin"] = np.full(P.R, np.sin(2 * np.pi * mo / 12))
    f["mcos"] = np.full(P.R, np.cos(2 * np.pi * mo / 12))

    d = pd.DataFrame(f)
    d["rid"] = np.arange(P.R)
    d["wil_cat"] = pd.Categorical(np.arange(P.R), categories=np.arange(P.R))
    d["s"], d["t"] = s, t
    return d


def build_examples(P, horizons=HORIZONS):
    """Semua pasangan (origin s, horizon h) yang targetnya sudah diketahui (t <= N-1)."""
    rows = []
    for h in horizons:
        for s in range(MIN_HIST, P.N - h):
            d = _features(P, s, h)
            d["yf"] = P.F[:, s + h]
            d["yh"] = P.H[:, s + h]
            d["yr"] = np.clip(P.RN[:, s + h], 0, None)
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def _feature_cols(d, backend="xgboost"):
    exclude = {"rid", "s", "t", "yf", "yh", "yr"}
    if backend != "xgboost":
        exclude.add("wil_cat")
    return [c for c in d.columns if c not in exclude]


def _target_col(var):
    return {"fire": "yf", "high": "yh", "rainfall": "yr"}[var]


def _sea1_col(var):
    return {"fire": "lf_sea1", "high": "lh_sea1", "rainfall": "lr_sea1"}[var]


# ------------------------------------------------------------------ model
def _backend(backend="auto"):
    if backend == "auto":
        backend = "xgboost" if HAS_XGB else "hgb"
    if backend == "xgboost" and not HAS_XGB:
        backend = "hgb"
    if backend == "hgb" and not HAS_SK:
        raise ImportError("Perlu xgboost atau scikit-learn.")
    return backend


def _fit_predict(objective, backend, Xtr, ytr, Xte, seed=0):
    """Mendukung 'log', 'tweedie', 'sqrt', dan 'blend' (rata-rata log + tweedie)."""
    if objective == "blend":
        p_log = _fit_predict("log", backend, Xtr, ytr, Xte, seed=seed)
        p_twd = _fit_predict("tweedie", backend, Xtr, ytr, Xte, seed=seed + 1)
        return 0.5 * (p_log + p_twd)

    if backend == "xgboost":
        base = dict(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=8,
            reg_alpha=1.0,
            reg_lambda=3.0,
            tree_method="hist",
            enable_categorical=True,
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        )
        if objective == "log":
            mdl = XGBRegressor(objective="reg:squarederror", **base).fit(Xtr, np.log1p(ytr))
            return np.clip(np.expm1(mdl.predict(Xte)), 0, None)
        if objective == "sqrt":
            mdl = XGBRegressor(objective="reg:squarederror", **base).fit(Xtr, np.sqrt(np.clip(ytr, 0, None)))
            return np.square(np.clip(mdl.predict(Xte), 0, None))
        mdl = XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.35, **base).fit(Xtr, ytr)
        return np.clip(mdl.predict(Xte), 0, None)

    base = dict(max_iter=300, learning_rate=0.04, max_depth=3, min_samples_leaf=20, l2_regularization=2.0, random_state=seed)
    if objective == "log":
        return np.clip(np.expm1(_HGB(**base).fit(Xtr, np.log1p(ytr)).predict(Xte)), 0, None)
    if objective == "sqrt":
        return np.square(np.clip(_HGB(**base).fit(Xtr, np.sqrt(np.clip(ytr, 0, None))).predict(Xte), 0, None))
    return np.clip(_HGB(loss="poisson", **base).fit(Xtr, ytr).predict(Xte), 0, None)


def _fit_predict_direct(objective, backend, tr_df, y_col, te_df, cols):
    """Melatih model terpisah per horizon `h` (Direct Multi-Step) agar bebas penumpukan error rekursif."""
    preds = np.zeros(len(te_df), dtype=float)
    for idx_h, h_val in enumerate(sorted(te_df["h"].unique())):
        m_te = (te_df["h"] == h_val).to_numpy()
        tr_h = tr_df[tr_df["h"] == h_val]
        if len(tr_h) < 100:
            tr_h = tr_df
        preds[m_te] = _fit_predict(objective, backend, tr_h[cols], tr_h[y_col].to_numpy(), te_df.loc[m_te, cols], seed=idx_h)
    return preds


def _post_panel(var, p):
    p = np.clip(np.asarray(p, float), 0, None)
    # Hotspot berupa cacah kejadian: nilai pecahan < 0.5 dibulatkan ke 0 agar tidak menumpuk error saat musim hujan
    if var in ("fire", "high"):
        p = np.where(p < 0.5, 0.0, p)
    return p


def walk_forward(P, d, var, origins, objective="blend", backend="auto", block=None):
    """Untuk tiap origin s: latih memakai baris dengan t <= s, prediksi horizon dari origin itu secara direct."""
    backend = _backend(backend)
    y = _target_col(var)
    sea_col = _sea1_col(var)
    cols = _feature_cols(d, backend)
    out = []
    for s in origins:
        te = d[d["s"] == s]
        if block is not None:
            te = te[(te["t"] >= block[0]) & (te["t"] <= block[1])]
        tr = d[d["t"] <= s]
        if te.empty or len(tr) < 500:
            continue
        p = _post_panel(var, _fit_predict_direct(objective, backend, tr, y, te, cols))
        out.append(pd.DataFrame(dict(
            s=s,
            h=te["h"].to_numpy(),
            t=te["t"].to_numpy(),
            rid=te["rid"].to_numpy(),
            a=te[y].to_numpy(),
            p=p,
            naive=np.expm1(te[sea_col].to_numpy()),
        )))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["s", "h", "t", "rid", "a", "p", "naive"])


# ------------------------------------------------------------------ metrik & validasi
def _metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    e = a - p
    return dict(
        n=len(a),
        MAE=float(np.abs(e).mean()),
        RMSE=float(np.sqrt((e ** 2).mean())),
        WAPE=float(np.abs(e).sum() / max(a.sum(), 1e-9) * 100),
        Akurasi=float(max(0.0, 100 - np.abs(e).sum() / a.sum() * 100)) if a.sum() > 0 else np.nan,
        bias=float((p.sum() - a.sum()) / max(a.sum(), 1e-9) * 100),
    )


def split_bounds(N, train=TRAIN_FRAC, val=VAL_FRAC):
    """Indeks bulan: latih [0, i_tr), validasi [i_tr, i_va), uji [i_va, N)."""
    return int(N * train), int(N * (train + val))


def detect_extreme(P, var="fire", factor=3.0, window=24):
    """Bulan 'lonjakan ekstrem': total bulan > factor x maksimum total `window` bulan sebelumnya."""
    arr = {"fire": P.F, "high": P.H, "rainfall": P.RN}[var]
    tot = arr.sum(0)
    ext = np.zeros(P.N, bool)
    for t in range(window, P.N):
        ext[t] = tot[t] > factor * max(tot[t - window:t].max(), 1.0)
    return ext


def evaluate_split(monthly, provinsi=None, objectives=("log", "tweedie"), backend="auto", exog=None, exog_delay=None):
    """Evaluasi walk-forward pada blok validasi dan uji (split 70/15/15) untuk fire, high, dan rainfall."""
    P = Panel(monthly, exog, exog_delay)
    d = build_examples(P)
    i_tr, i_va = split_bounds(P.N)
    blocks = {"validasi": (i_tr, i_va - 1), "uji": (i_va, P.N - 1)}
    pv = None if provinsi is None else np.array([provinsi.get(i, "?") for i in P.ids])
    rows = []
    for var in PANEL_VARS:
        ext = detect_extreme(P, var)
        for bname, (b0, b1) in blocks.items():
            origins = range(max(MIN_HIST, b0 - 6), min(b1, P.N - 2) + 1)
            preds = {}
            for obj in objectives:
                preds[obj] = walk_forward(P, d, var, origins, obj, backend, block=(b0, b1))
            base = preds[objectives[0]]
            if len(objectives) >= 2:
                preds["rata2_log_tweedie"] = base.assign(
                    p=(preds["log"]["p"].to_numpy() + preds["tweedie"]["p"].to_numpy()) / 2
                )
            preds["seasonal_naive"] = base.assign(p=base["naive"])
            for model, o in preds.items():
                o = o.assign(ext=ext[o["t"].to_numpy()])
                for grp, oo in (("semua", o), ("tanpa_ekstrem", o[~o["ext"]])):
                    if oo.empty:
                        continue
                    levels = [("kab", oo, ["rid", "s", "h"])]
                    if pv is not None:
                        levels.append(("provinsi", oo.assign(prov=pv[oo["rid"].to_numpy()]), ["prov", "t", "h"]))
                    levels.append(("total", oo, ["t", "h"]))
                    for lv, x, keys in levels:
                        g = x if lv == "kab" else x.groupby(keys)[["a", "p"]].sum().reset_index()
                        for hh in list(HORIZONS) + ["semua"]:
                            gg = g if hh == "semua" else g[g["h"] == hh]
                            if len(gg):
                                rows.append(dict(
                                    variabel=var, blok=bname, kelompok=grp, level=lv, horizon=hh, model=model,
                                    **_metrics(gg["a"], gg["p"]),
                                ))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ETS untuk suhu & kelembaban
def _ets_fit_forecast(y, h, var_name):
    s = pd.Series(np.asarray(y, float))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(s) >= 24:
                fit = ExponentialSmoothing(
                    s, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
                    initialization_method="estimated",
                ).fit(optimized=True)
                fc = fit.forecast(h).to_numpy()
                resid = s.to_numpy()[12:] - fit.fittedvalues.to_numpy()[12:]
            else:
                fc = np.repeat(float(s.iloc[-1]), h)
                resid = np.diff(s.to_numpy())
    except Exception:
        base = s.to_numpy()[-12:] if len(s) >= 12 else s.to_numpy()
        fc = np.array([base[i % len(base)] for i in range(h)])
        resid = np.diff(s.to_numpy())

    sigma = float(np.std(resid)) if len(resid) > 1 else 0.0
    band = 1.96 * sigma * np.sqrt(np.arange(1, h + 1))
    lo, hi = fc - band, fc + band
    if var_name == "humidity":
        fc, lo, hi = np.clip(fc, 0, 100), np.clip(lo, 0, 100), np.clip(hi, 0, 100)
    return fc, lo, hi


def _smooth_clim_forecast(monthly, horizon, test, n_jobs):
    """Holt-Winters (ETS) per wilayah untuk suhu & kelembaban dengan backtest 1-step walk-forward."""
    m = monthly.copy()
    m["bulan"] = pd.to_datetime(m["bulan"])
    full = pd.date_range(m["bulan"].min(), m["bulan"].max(), freq="MS")
    future = pd.date_range(full[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    def _one_wil(wid, g):
        g = g.set_index("bulan").reindex(full)
        fc_rows, met_rows, bt_rows = [], [], []
        for v in CLIM_SMOOTH_VARS:
            if v not in g.columns:
                continue
            s = g[v].interpolate(limit_direction="both")
            if s.isna().all():
                continue
            y = s.to_numpy(float)

            preds_ets, preds_nv, actuals, bt_dates = [], [], [], []
            start_idx = max(24, len(y) - test)
            for idx in range(start_idx, len(y)):
                p1, _, _ = _ets_fit_forecast(y[:idx], 1, v)
                preds_ets.append(float(p1[0]))
                preds_nv.append(float(y[idx - 12]) if idx >= 12 else float(y[:idx].mean()))
                actuals.append(float(y[idx]))
                bt_dates.append(full[idx])

            act_arr, ets_arr, nv_arr = np.array(actuals), np.array(preds_ets), np.array(preds_nv)
            mae_e, rmse_e, aku_e = compute_metrics(act_arr, ets_arr)
            mae_n, rmse_n, aku_n = compute_metrics(act_arr, nv_arr)

            use_ets = mae_e <= mae_n
            chosen_name = "ets" if use_ets else "seasonal_naive"
            chosen_bt = ets_arr if use_ets else nv_arr

            bt_rows.append(pd.DataFrame({
                "id_wilayah": wid, "variabel": v, "bulan": bt_dates,
                "aktual": act_arr, "prediksi": chosen_bt, "model": chosen_name,
            }))
            met_rows.append({
                "id_wilayah": wid, "variabel": v, "model": "ets",
                "mae": mae_e, "akurasi": aku_e, "rmse": rmse_e,
                "dipilih": int(use_ets), "n_bulan_latih": len(y),
            })
            met_rows.append({
                "id_wilayah": wid, "variabel": v, "model": "seasonal_naive",
                "mae": mae_n, "akurasi": aku_n, "rmse": rmse_n,
                "dipilih": int(not use_ets), "n_bulan_latih": len(y),
            })

            if use_ets:
                mean, lo, hi = _ets_fit_forecast(y, horizon, v)
            else:
                base = y[-12:]
                mean = np.array([base[i % 12] for i in range(horizon)])
                sigma = float(np.std(y[12:] - y[:-12])) if len(y) > 12 else 0.0
                lo, hi = mean - 1.96 * sigma, mean + 1.96 * sigma
                if v == "humidity":
                    mean, lo, hi = np.clip(mean, 0, 100), np.clip(lo, 0, 100), np.clip(hi, 0, 100)

            fc_rows.append(pd.DataFrame({
                "id_wilayah": wid, "variabel": v, "bulan": future,
                "nilai": mean, "batas_bawah": lo, "batas_atas": hi, "model": chosen_name,
            }))
        return fc_rows, met_rows, bt_rows

    out = Parallel(n_jobs=n_jobs)(delayed(_one_wil)(wid, g) for wid, g in m.groupby("id_wilayah"))
    fc = pd.concat([d for r, _, _ in out for d in r], ignore_index=True)
    mt = pd.DataFrame([x for _, r, _ in out for x in r])
    bt = pd.concat([d for _, _, r in out for d in r], ignore_index=True)
    return fc, mt, bt


# ------------------------------------------------------------------ forecast produksi
def _panel_forecast(monthly, horizon, test, objective, backend, floor, exog=None, exog_delay=None):
    P = Panel(monthly, exog, exog_delay)
    d = build_examples(P, horizons=tuple(range(1, max(6, horizon) + 1)))
    backend = _backend(backend)
    mdl_name = f"{backend}-panel" + ("" if objective == "log" else f"-{objective}")
    cols = _feature_cols(d, backend)
    origins = range(max(MIN_HIST, P.N - 1 - CALIB_ORIGINS), P.N - 1)
    fut = pd.date_range(P.months[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    fut_feat = pd.concat([_features(P, P.N - 1, h) for h in range(1, horizon + 1)], ignore_index=True)

    fc, bts, mets, preds_f = [], [], [], {}
    for var in PANEL_VARS:
        y = _target_col(var)
        wf = walk_forward(P, d, var, origins, objective, backend)
        res = (np.log1p(wf["a"]) - np.log1p(wf["p"])).groupby(wf["h"])
        q10, q90 = res.quantile(0.10).to_dict(), res.quantile(0.90).to_dict()

        p = _post_panel(var, _fit_predict_direct(objective, backend, d, y, fut_feat, cols))
        hs = fut_feat["h"].to_numpy()
        lp = np.log1p(p)
        lo = np.expm1(lp + np.array([q10.get(h, -0.5) for h in hs])).clip(0)
        hi = np.expm1(lp + np.array([q90.get(h, 0.5) for h in hs]))
        rid = fut_feat["rid"].to_numpy()
        preds_f[var] = (p, np.minimum(lo, p), np.maximum(hi, p), hs, rid)

        # Backtest dashboard: prediksi 1 bulan ke depan (walk-forward) pada `test` bulan terakhir
        b = wf[(wf["h"] == 1) & (wf["t"] >= P.N - test)]
        bts.append(pd.DataFrame(dict(
            id_wilayah=np.array(P.ids)[b["rid"]],
            variabel=var,
            bulan=P.months[b["t"].to_numpy()],
            aktual=b["a"].to_numpy(),
            prediksi=b["p"].to_numpy(),
            model=mdl_name,
            _naive=b["naive"].to_numpy(),
        )))

    # Konsistensi fisik: high confidence <= fire alert
    hm = np.minimum(preds_f["high"][0], preds_f["fire"][0])
    hh_ = np.minimum(preds_f["high"][2], preds_f["fire"][2])
    preds_f["high"] = (hm, np.minimum(preds_f["high"][1], hm), hh_, preds_f["high"][3], preds_f["high"][4])

    bt_f, bt_h, bt_r = bts
    bt_h = bt_h.merge(
        bt_f[["id_wilayah", "bulan", "prediksi"]].rename(columns={"prediksi": "pf"}),
        on=["id_wilayah", "bulan"],
        how="left",
    )
    bt_h["prediksi"] = np.minimum(bt_h["prediksi"], bt_h["pf"]).where(bt_h["pf"].notna(), bt_h["prediksi"])
    bts = [bt_f, bt_h.drop(columns="pf"), bt_r]

    for var, (p, lo, hi, hs, rid) in preds_f.items():
        df = pd.DataFrame(dict(
            id_wilayah=np.array(P.ids)[rid],
            variabel=var,
            bulan=fut[hs - 1],
            nilai=p,
            batas_bawah=lo,
            batas_atas=hi,
            model=mdl_name,
        ))
        if floor is not None and len(floor) and var in floor.columns:
            fl = floor[["id_wilayah", "bulan", var]].rename(columns={var: "_mtd"})
            fl = fl.assign(bulan=pd.to_datetime(fl["bulan"]))
            df = df.merge(fl, on=["id_wilayah", "bulan"], how="left")
            m_ = df["_mtd"].notna()
            for c in ("nilai", "batas_bawah", "batas_atas"):
                df.loc[m_, c] = np.maximum(df.loc[m_, c], df.loc[m_, "_mtd"])
            df = df.drop(columns="_mtd")
        fc.append(df)

    for bt in bts:
        var = bt["variabel"].iloc[0]
        for wid, g in bt.groupby("id_wilayah"):
            for nm, col, sel in ((mdl_name, "prediksi", 1), ("seasonal_naive", "_naive", 0)):
                if col in g and len(g):
                    mae, rmse, akurasi = compute_metrics(g["aktual"], g[col])
                    mets.append(dict(
                        id_wilayah=wid, variabel=var, model=nm,
                        mae=mae, akurasi=akurasi, rmse=rmse, dipilih=sel, n_bulan_latih=P.N,
                    ))

    bts = [b.drop(columns="_naive") for b in bts]
    return pd.concat(fc, ignore_index=True), pd.DataFrame(mets), pd.concat(bts, ignore_index=True)


def run_forecast(monthly: pd.DataFrame, horizon=6, test=6, n_jobs=1, floor=None, objective="blend", backend="auto", exog=None, exog_delay=None):
    """Return (forecast, metrik, backtest) dengan kolom yang sama persis untuk dashboard."""
    m = monthly.copy()
    m["bulan"] = pd.to_datetime(m["bulan"])
    fc, mt, bt = _panel_forecast(m, horizon, test, objective, backend, floor, exog, exog_delay)
    fc2, mt2, bt2 = _smooth_clim_forecast(m, horizon=horizon, test=test, n_jobs=n_jobs)
    return (
        pd.concat([fc, fc2], ignore_index=True),
        pd.concat([mt, mt2], ignore_index=True),
        pd.concat([bt, bt2], ignore_index=True),
    )


def load_roni_ascii(path, nama="roni"):
    seas = "DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ".split()
    rows = []
    for ln in open(path):
        p = ln.split()
        if len(p) >= 3 and p[0] in seas:
            end = seas.index(p[0]) + 2
            rows.append((pd.Timestamp(int(p[1]), 1, 1) + pd.DateOffset(months=end - 1), float(p[2])))
    return pd.DataFrame(rows, columns=["bulan", nama]).set_index("bulan").sort_index()


def load_iklim_global(path, kolom=("oni", "dmi")):
    d = pd.read_csv(path)
    d.index = pd.to_datetime(dict(year=d["Tahun"], month=d["Bulan"], day=1))
    return pd.DataFrame({k: d[k.upper()] for k in kolom}, index=d.index)