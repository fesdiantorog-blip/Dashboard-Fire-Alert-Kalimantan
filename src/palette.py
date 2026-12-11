"""Warna dan konstanta tampilan (tanpa dependensi)."""
RED, RED_DARK = "#C81414", "#A30F0F"
PRIMARY = RED
INK, MUTED, FAINT, LINE, GRID = "#1F2937", "#64748B", "#94A3B8", "#E7ECF2", "#EEF1F5"
CARD_SHADOW = "#E3E9F0"
PILL_BG, PILL_TXT = "#B5D98A", "#2E5A14"

# warna data (grafik)
FIRE, FIRE_SOFT = "#F97316", "rgba(249,115,22,0.10)"
HIGH = "#B91C1C"
RAIN, HUM = "#2563EB", "#16A34A"
TCL, TCL_FIRE = "#6BB26B", "#DC2626"
RANK_TOP, RANK_REST = RED, "#EDA6A6"

# gaya kartu KPI (latar pastel, bayangan tebal berwarna, warna garis mini)
KPI = {
    "rain": dict(bg="#E6F0FE", shadow="#4D6E9E", spark="#4A7DFF"),
    "hum":  dict(bg="#E7FBE7", shadow="#6BAF5B", spark="#1F7A0E"),
    "fire": dict(bg="#FFAB85", shadow="#A55A55", spark="#8A3B3B"),
}
# suhu: (batas atas, gaya) -> biru / kuning / orange
TEMP_BANDS = [
    (26.0, dict(bg="#E6F0FE", shadow="#5B8BD6", spark="#4A7DFF", label="Sejuk (< 26 °C)")),
    (30.0, dict(bg="#FEF6D9", shadow="#E5D04B", spark="#F2C94C", label="Hangat (26–30 °C)")),
    (999.0, dict(bg="#FFE7D1", shadow="#E08A3C", spark="#F28C28", label="Panas (> 30 °C)")),
]

# fire alert harian: indikator bahaya 4 tingkat (hijau -> kuning -> oranye -> merah)
FIRE_LEVELS = {
    "aman": dict(
        bg="#E7FBE7", shadow="#6BAF5B", spark="#1F7A0E",
        badge_bg="#16A34A", badge_txt="#FFFFFF", label="Aman",
    ),
    "waspada": dict(
        bg="#FEF6D9", shadow="#E5D04B", spark="#D97706",
        badge_bg="#D97706", badge_txt="#FFFFFF", label="Waspada",
    ),
    "bahaya": dict(
        bg="#FFE7D1", shadow="#E08A3C", spark="#EA580C",
        badge_bg="#EA580C", badge_txt="#FFFFFF", label="Bahaya",
    ),
    "ekstrem": dict(
        bg="#FFD6D6", shadow="#C81414", spark="#B91C1C",
        badge_bg="#C81414", badge_txt="#FFFFFF", label="Ekstrem",
    ),
}

# skala warna kontinu untuk Heatmap & Choropleth Fire Alert (hijau -> kuning -> merah)
FIRE_SCALE = [
    [0.00, "#DCFCE7"],
    [0.25, "#86EFAC"],
    [0.50, "#FDE047"],
    [0.75, "#F97316"],
    [1.00, "#B91C1C"],
]
# warna penyebab (driver) tree cover loss; dicocokkan dari kata kunci pada nama driver
DRIVER_COLORS = [("wildfire", "#DC2626"), ("permanent", "#F59E0B"), ("hard", "#FB7185"), ("logging", "#22C55E"),
                 ("shifting", "#FACC15"), ("settlement", "#8B5CF6"), ("natural", "#64748B")]
DRIVER_FALLBACK = ["#0EA5E9", "#14B8A6", "#A855F7", "#84CC16", "#F472B6"]
DRIVER_ID = {"wildfire": "Kebakaran liar", "permanent": "Pertanian permanen", "hard": "Komoditas keras",
             "logging": "Penebangan hutan", "shifting": "Perladangan berpindah",
             "settlement": "Permukiman & infrastruktur", "natural": "Gangguan alam lainnya"}


def driver_color(name, i=0):
    n = str(name).lower()
    for key, col in DRIVER_COLORS:
        if key in n:
            return col
    return DRIVER_FALLBACK[i % len(DRIVER_FALLBACK)]


def driver_label(name):
    n = str(name).lower()
    for key, lab in DRIVER_ID.items():
        if key in n:
            return lab
    return str(name)
