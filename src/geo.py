"""Ubah geometry WKT (POLYGON/MULTIPOLYGON 2D) menjadi GeoJSON ringan untuk peta (tanpa library geospasial)."""
import math
import re


def _ring(txt):
    return [[float(a), float(b)] for a, b in (p.split()[:2] for p in txt.split(","))]


def parse_wkt(s):
    """Return daftar poligon; poligon = daftar ring (ring pertama = luar); ring = daftar [x, y]."""
    s = s.strip()
    if s.upper().startswith("MULTIPOLYGON"):
        body = s[s.index("("):][3:-3]
        return [[_ring(r) for r in re.split(r"\)\s*,\s*\(", p)] for p in re.split(r"\)\)\s*,\s*\(\(", body)]
    body = s[s.index("("):][2:-2]
    return [[_ring(r) for r in re.split(r"\)\s*,\s*\(", body)]]


def decimate(ring, max_vertices):
    """Kurangi jumlah titik (ambil tiap k titik) agar peta ringan; ring tetap tertutup."""
    if len(ring) <= max_vertices:
        return ring
    step = math.ceil(len(ring) / max_vertices)
    out = ring[::step]
    if out[-1] != out[0]:
        out.append(out[0])
    return out


def to_geojson(rows, max_vertices=300):
    """rows: iterable (id_wilayah, wkt). Hasil: FeatureCollection; properties.id_wilayah = id."""
    feats = []
    for wid, wkt in rows:
        if not wkt:
            continue
        polys = []
        for poly in parse_wkt(wkt):
            rings = [decimate(r, max_vertices) for r in poly]
            rings = [r for r in rings if len(r) >= 4]
            if rings:
                polys.append(rings)
        if polys:
            feats.append({"type": "Feature", "id": int(wid), "properties": {"id_wilayah": int(wid)},
                          "geometry": {"type": "MultiPolygon", "coordinates": polys}})
    return {"type": "FeatureCollection", "features": feats}


def bounds(fc):
    xs, ys = [], []
    for f in fc["features"]:
        for poly in f["geometry"]["coordinates"]:
            for x, y in poly[0]:
                xs.append(x); ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None
