"""
Melatih model Ensemble (K-NN, MLP, XGBoost, Random Forest)
untuk memprediksi komposisi pigmen dari nilai L*, a*, b*.
Model disimpan ke file model_ensemble.pkl menggunakan joblib.
"""

import numpy as np
import joblib
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler
from pigmen_data import get_training_data, augment_data, PIGMEN_LIST

print("Memuat data pelatihan...")
X_raw, Y_raw, pigmen_ids = get_training_data()
print(f"  Data asli: {X_raw.shape[0]} sampel, {Y_raw.shape[1]} pigmen")

print("Melakukan data augmentation...")
X, Y = augment_data(X_raw, Y_raw)
print(f"  Setelah augmentasi: {X.shape[0]} sampel")

# Normalisasi fitur
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ── Model 1: K-NN ─────────────────────────────────────────
print("Melatih K-NN...")
knn = KNeighborsRegressor(n_neighbors=5, weights='distance', metric='euclidean')
knn.fit(X_scaled, Y)

# ── Model 2: MLP ──────────────────────────────────────────
print("Melatih MLP...")
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp.fit(X_scaled, Y)

# ── Model 3: XGBoost (pakai GradientBoostingRegressor multi-output) ──
print("Melatih XGBoost (GradientBoosting)...")
xgb_base = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)
xgb = MultiOutputRegressor(xgb_base, n_jobs=-1)
xgb.fit(X_scaled, Y)

# ── Model 4: Random Forest ────────────────────────────────
print("Melatih Random Forest...")
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_scaled, Y)

# ── Simpan model ──────────────────────────────────────────
print("Menyimpan model ke model_ensemble.pkl...")
bundle = {
    "knn": knn,
    "mlp": mlp,
    "xgb": xgb,
    "rf":  rf,
    "scaler": scaler,
    "pigmen_ids": pigmen_ids,
    "pigmen_list": PIGMEN_LIST,
}
joblib.dump(bundle, "model_ensemble.pkl")
print("Model berhasil disimpan.")

# ── Tes prediksi cepat ────────────────────────────────────
print("\n=== Tes prediksi untuk warna merah (L=39, a=55, b=32) ===")
test = scaler.transform([[39, 55, 32]])
y_knn = knn.predict(test)[0]
y_mlp = mlp.predict(test)[0]
y_xgb = xgb.predict(test)[0]
y_rf  = rf.predict(test)[0]
y_avg = (y_knn + y_mlp + y_xgb + y_rf) / 4
y_avg = np.clip(y_avg, 0, None)

# Normalisasi agar total 100%
total = y_avg.sum()
if total > 0:
    y_avg = y_avg / total * 100

print("Hasil prediksi ensemble (top 5 pigmen):")
pairs = sorted(zip(pigmen_ids, y_avg), key=lambda x: x[1], reverse=True)
for pid, pct in pairs[:5]:
    nama = next(n for p, n in PIGMEN_LIST if p == pid)
    print(f"  {pid} ({nama}): {pct:.1f}%")
