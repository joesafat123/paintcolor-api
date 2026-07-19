"""
Data pigmen dasar dan resep campuran warna cat kendaraan.
Berdasarkan prinsip pencampuran warna cat industri otomotif (MEJIKUHIBINUI).
Semua warna dapat dihasilkan dari kombinasi pigmen primer + sekunder.

Pigmen ID:
  P-001: Putih
  P-002: Hitam
  P-003: Merah Terang
  P-004: Merah Tua
  P-005: Biru
  P-006: Hijau
  P-007: Kuning
  P-008: Kuning Tanah
  P-009: Orange
  P-010: Violet
  P-011: Pearl Putih
  P-012: Aluminium Silver
"""

import numpy as np

# ==============================================================
# DATA WARNA KATALOG — (L*, a*, b*, resep pigmen [id: persen])
# Nilai L*a*b* diperoleh dari konversi RGB standar warna cat
# ==============================================================
KATALOG_WARNA = [
    # kode, nama, L*, a*, b*, {pigmen_id: persen}
    ("PC-001", "Putih",            95.2, -0.5,  2.1,  {"P-001": 100.0}),
    ("PC-002", "Hitam",            12.3,  0.2, -0.8,  {"P-002": 100.0}),
    ("PC-003", "Merah Terang",     45.1, 52.3, 28.7,  {"P-003": 85.0, "P-001": 10.0, "P-007": 5.0}),
    ("PC-004", "Merah Tua",        28.4, 38.6, 18.2,  {"P-004": 70.0, "P-002": 20.0, "P-003": 10.0}),
    ("PC-005", "Biru",             32.5, 10.4,-48.2,  {"P-005": 80.0, "P-002": 15.0, "P-010": 5.0}),
    ("PC-006", "Biru Muda",        55.8,  2.1,-38.4,  {"P-005": 60.0, "P-001": 35.0, "P-010": 5.0}),
    ("PC-007", "Hijau",            48.7,-35.2, 28.4,  {"P-006": 75.0, "P-007": 15.0, "P-002": 10.0}),
    ("PC-008", "Hijau Muda",       65.3,-28.4, 22.1,  {"P-006": 50.0, "P-001": 40.0, "P-007": 10.0}),
    ("PC-009", "Kuning",           82.4, -5.8, 72.3,  {"P-007": 90.0, "P-001": 10.0}),
    ("PC-010", "Kuning Tua",       72.1,  5.2, 58.4,  {"P-007": 60.0, "P-008": 30.0, "P-003": 10.0}),
    ("PC-011", "Orange",           62.3, 35.8, 57.4,  {"P-009": 70.0, "P-003": 20.0, "P-007": 10.0}),
    ("PC-012", "Orange Tua",       48.5, 42.1, 45.2,  {"P-003": 45.0, "P-007": 35.0, "P-002": 20.0}),
    ("PC-013", "Ungu",             35.2, 28.4,-35.6,  {"P-010": 55.0, "P-003": 30.0, "P-005": 15.0}),
    ("PC-014", "Ungu Muda",        55.8, 22.1,-28.4,  {"P-010": 40.0, "P-001": 40.0, "P-003": 20.0}),
    ("PC-015", "Abu-abu Terang",   72.5, -0.3, -1.2,  {"P-001": 85.0, "P-002": 15.0}),
    ("PC-016", "Abu-abu Tua",      42.8,  0.1, -0.8,  {"P-001": 55.0, "P-002": 45.0}),
    ("PC-017", "Coklat",           38.4, 14.2, 18.6,  {"P-004": 50.0, "P-008": 30.0, "P-002": 20.0}),
    ("PC-018", "Coklat Muda",      58.2, 12.4, 22.3,  {"P-008": 50.0, "P-001": 30.0, "P-004": 20.0}),
    ("PC-019", "Silver Metalik",   68.5, -0.4, -3.2,  {"P-012": 70.0, "P-001": 25.0, "P-002": 5.0}),
    ("PC-020", "Putih Pearl",      92.4, -0.8,  1.8,  {"P-011": 60.0, "P-001": 40.0}),
    ("PC-021", "Biru Metalik",     42.3,  5.8,-32.4,  {"P-012": 40.0, "P-005": 45.0, "P-002": 15.0}),
    ("PC-022", "Merah Metalik",    38.6, 44.2, 22.1,  {"P-012": 30.0, "P-003": 55.0, "P-002": 15.0}),
    ("PC-023", "Hijau Metalik",    48.2,-28.4, 18.6,  {"P-012": 35.0, "P-006": 50.0, "P-002": 15.0}),
    ("PC-024", "Emas / Gold",      72.8, 10.4, 48.6,  {"P-012": 30.0, "P-007": 45.0, "P-008": 25.0}),
    ("PC-025", "Krem",             88.4,  2.1, 12.4,  {"P-001": 80.0, "P-008": 12.0, "P-007": 8.0}),
    ("PC-026", "Hijau Army",       35.6,-15.2, 12.8,  {"P-006": 45.0, "P-008": 35.0, "P-002": 20.0}),
    ("PC-027", "Biru Navy",        22.4,  5.6,-28.4,  {"P-005": 65.0, "P-002": 35.0}),
    ("PC-028", "Merah Maroon",     28.6, 32.4, 14.2,  {"P-004": 60.0, "P-010": 20.0, "P-002": 20.0}),
    ("PC-029", "Tosca",            55.8,-22.4,-12.6,  {"P-006": 45.0, "P-005": 40.0, "P-001": 15.0}),
    ("PC-030", "Magenta",          48.6, 58.4,-18.2,  {"P-003": 50.0, "P-010": 40.0, "P-001": 10.0}),
]

PIGMEN_LIST = [
    ("P-001", "Putih"),
    ("P-002", "Hitam"),
    ("P-003", "Merah Terang"),
    ("P-004", "Merah Tua"),
    ("P-005", "Biru"),
    ("P-006", "Hijau"),
    ("P-007", "Kuning"),
    ("P-008", "Kuning Tanah"),
    ("P-009", "Orange"),
    ("P-010", "Violet"),
    ("P-011", "Pearl Putih"),
    ("P-012", "Aluminium Silver"),
]

def get_training_data():
    """
    Kembalikan X (L*, a*, b*) dan Y (array persentase tiap pigmen)
    untuk keperluan pelatihan model machine learning.
    """
    pigmen_ids = [p[0] for p in PIGMEN_LIST]
    X, Y = [], []
    for item in KATALOG_WARNA:
        _, _, L, a, b, resep = item
        X.append([L, a, b])
        row = [resep.get(pid, 0.0) for pid in pigmen_ids]
        Y.append(row)
    return np.array(X, dtype=float), np.array(Y, dtype=float), pigmen_ids

def augment_data(X, Y, n_interp=3):
    """
    Data augmentation: interpolasi linear antar pasangan warna.
    Dari N data asli, hasilkan titik baru di posisi 25%, 50%, 75%
    antara setiap pasangan warna.
    """
    X_aug, Y_aug = list(X), list(Y)
    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            for alpha in [0.25, 0.50, 0.75]:
                x_new = X[i] * (1 - alpha) + X[j] * alpha
                y_new = Y[i] * (1 - alpha) + Y[j] * alpha
                X_aug.append(x_new)
                Y_aug.append(y_new)
    return np.array(X_aug), np.array(Y_aug)
