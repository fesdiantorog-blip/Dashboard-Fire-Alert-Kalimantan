"""AHP (bobot kriteria) + SAW (skor & perangkingan)."""
import numpy as np
import pandas as pd

# type: benefit = makin besar makin prioritas | cost = makin kecil makin prioritas (makin rawan)
CRITERIA = [
    {"key": "high",        "label": "Forecast High Confidence",                    "type": "benefit"},
    {"key": "temperature", "label": "Forecast Rata-rata Suhu",                     "type": "benefit"},
    {"key": "rainfall",    "label": "Forecast Rata-rata Curah Hujan",              "type": "cost"},
    {"key": "humidity",    "label": "Forecast Rata-rata Kelembaban",               "type": "cost"},
    {"key": "tcl_prev",    "label": "TCL akibat Wildfire tahun sebelumnya",        "type": "benefit"},
]
KEYS = [c["key"] for c in CRITERIA]
TYPES = [c["type"] for c in CRITERIA]

# Random Index (Saaty) untuk n = 1..10
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
# Skala Saaty: 1/9 ... 1 ... 9
SAATY = [1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# Perbandingan berpasangan bawaan (baris i vs kolom j, i<j); index mengikuti urutan CRITERIA
DEFAULT_PAIRS = {
    (0, 1): 3, (0, 2): 3, (0, 3): 3, (0, 4): 2,
    (1, 2): 1, (1, 3): 1, (1, 4): 1/2,
    (2, 3): 1, (2, 4): 1/2,
    (3, 4): 1/2,
}


def pairwise_matrix(pairs: dict, n: int) -> np.ndarray:
    """Bangun matriks resiprokal dari segitiga atas {(i, j): nilai}."""
    A = np.ones((n, n))
    for (i, j), v in pairs.items():
        A[i, j] = v
        A[j, i] = 1.0 / v
    return A


def ahp_weights(A):
    """Return (bobot, lambda_max, CI, CR) dengan metode principal eigenvector."""
    A = np.asarray(A, float)
    n = A.shape[0]
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lmax = float(vals[k].real)
    ci = (lmax - n) / (n - 1) if n > 1 else 0.0
    ri = RI.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return w, lmax, ci, cr


def build_criteria(forecast: pd.DataFrame, tcl_prev: pd.Series, horizon: int) -> pd.DataFrame:
    """Ubah tabel forecast (long) menjadi matriks keputusan: 1 baris = 1 wilayah, 5 kriteria.

    high dijumlahkan selama horizon; temperature, rainfall, humidity dirata-rata.
    tcl_prev: Series index id_wilayah (hektar TCL akibat wildfire). Wilayah tanpa data dianggap 0.
    """
    f = forecast.copy()
    f["bulan"] = pd.to_datetime(f["bulan"])
    months = sorted(f["bulan"].unique())[:horizon]
    f = f[f["bulan"].isin(months)]
    how = {"high": "sum", "rainfall": "mean", "temperature": "mean", "humidity": "mean"}
    parts = [f[f["variabel"] == v].groupby("id_wilayah")["nilai"].agg(fn).rename(v) for v, fn in how.items()]
    X = pd.concat(parts, axis=1).dropna()
    X["tcl_prev"] = tcl_prev.reindex(X.index).fillna(0.0)
    return X[KEYS]


def saw(X: pd.DataFrame, weights, types=TYPES) -> pd.DataFrame:
    """Normalisasi SAW + skor + ranking.

    benefit: r = x / max(x)
    cost   : r = min(x) / x  (min dihitung dari nilai > 0; nilai 0 dianggap terbaik -> r = 1)
    """
    R = pd.DataFrame(index=X.index)
    for col, t in zip(X.columns, types):
        x = X[col].astype(float)
        if t == "benefit":
            mx = x.max()
            R[col] = x / mx if mx > 0 else 0.0
        else:
            r = pd.Series(1.0, index=x.index)
            pos = x > 0
            if pos.any():
                r[pos] = x[pos].min() / x[pos]
            R[col] = r
    score = (R * np.asarray(weights, float)).sum(axis=1)
    out = R.add_prefix("r_")
    out["skor"] = score
    out["rank"] = score.rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank")


def province_criteria(X: pd.DataFrame, wil: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan matriks keputusan kab/kota menjadi tingkat provinsi.
    high & TCL dijumlahkan (total beban provinsi); suhu, hujan, kelembaban dirata-rata."""
    m = X.join(wil.set_index("id_wilayah")["PROVINSI"])
    out = m.groupby("PROVINSI").agg(high=("high", "sum"), temperature=("temperature", "mean"),
                                    rainfall=("rainfall", "mean"), humidity=("humidity", "mean"),
                                    tcl_prev=("tcl_prev", "sum"))
    return out[KEYS]
