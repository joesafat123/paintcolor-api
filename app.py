"""
Server Flask — Estimasi Komposisi Pigmen Cat Kendaraan
Endpoint:
  POST /api/estimasi  — prediksi pigmen dari L*, a*, b*
  POST /api/bandingkan — perbandingan hasil tiap model (untuk pengujian)
  GET  /api/health    — cek server aktif
"""

from flask import Flask, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

# Muat model saat server start
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_ensemble.pkl")
bundle = joblib.load(MODEL_PATH)

knn     = bundle["knn"]
mlp     = bundle["mlp"]
xgb     = bundle["xgb"]
rf      = bundle["rf"]
scaler  = bundle["scaler"]
pigmen_ids   = bundle["pigmen_ids"]
pigmen_list  = bundle["pigmen_list"]

# Dict: id -> nama
pigmen_nama = {pid: nama for pid, nama in pigmen_list}

def prediksi_ensemble(L, a, b, ambang_persen=3.0):
    """
    Jalankan 4 model, rata-ratakan hasilnya (Ensemble Averaging).
    Kembalikan list pigmen dengan persentase >= ambang_persen, diurutkan desc.
    """
    X = scaler.transform([[L, a, b]])

    y_knn = np.clip(knn.predict(X)[0], 0, None)
    y_mlp = np.clip(mlp.predict(X)[0], 0, None)
    y_xgb = np.clip(xgb.predict(X)[0], 0, None)
    y_rf  = np.clip(rf.predict(X)[0],  0, None)

    y_avg = (y_knn + y_mlp + y_xgb + y_rf) / 4
    y_avg = np.clip(y_avg, 0, None)

    total = y_avg.sum()
    if total > 0:
        y_avg = y_avg / total * 100

    hasil = []
    for pid, pct in zip(pigmen_ids, y_avg):
        if pct >= ambang_persen:
            hasil.append({
                "kode_pigmen":  pid,
                "nama_pigmen":  pigmen_nama[pid],
                "persentase":   round(float(pct), 1)
            })

    hasil.sort(key=lambda x: x["persentase"], reverse=True)
    return hasil


# ── ENDPOINT UTAMA ───────────────────────────────────────
@app.route("/api/estimasi", methods=["POST"])
def estimasi():
    """
    Input JSON: {"L": 39.0, "a": 55.0, "b": 32.0}
    Output JSON: {
      "status": "ok",
      "mode": "Online",
      "pigmen": [
        {"kode_pigmen": "P-003", "nama_pigmen": "Merah Terang", "persentase": 44.7},
        ...
      ]
    }
    """
    try:
        data = request.get_json(force=True)
        L = float(data["L"])
        a = float(data["a"])
        b = float(data["b"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"status": "error", "pesan": f"Format data tidak valid: {e}"}), 400

    hasil = prediksi_ensemble(L, a, b)
    return jsonify({
        "status": "ok",
        "mode":   "Online",
        "input":  {"L": L, "a": a, "b": b},
        "pigmen": hasil
    })


# ── ENDPOINT PERBANDINGAN (untuk pengujian BAB 4) ────────
@app.route("/api/bandingkan", methods=["POST"])
def bandingkan():
    """
    Kembalikan hasil tiap model secara terpisah (untuk evaluasi akurasi).
    """
    try:
        data = request.get_json(force=True)
        L = float(data["L"])
        a = float(data["a"])
        b = float(data["b"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"status": "error", "pesan": str(e)}), 400

    X = scaler.transform([[L, a, b]])

    def fmt(y_raw):
        y = np.clip(y_raw, 0, None)
        total = y.sum()
        if total > 0:
            y = y / total * 100
        return [
            {"kode_pigmen": pid, "nama_pigmen": pigmen_nama[pid], "persentase": round(float(p), 1)}
            for pid, p in zip(pigmen_ids, y) if p >= 3.0
        ]

    return jsonify({
        "status":   "ok",
        "input":    {"L": L, "a": a, "b": b},
        "knn":      sorted(fmt(knn.predict(X)[0]), key=lambda x: x["persentase"], reverse=True),
        "mlp":      sorted(fmt(mlp.predict(X)[0]), key=lambda x: x["persentase"], reverse=True),
        "xgb":      sorted(fmt(xgb.predict(X)[0]), key=lambda x: x["persentase"], reverse=True),
        "rf":       sorted(fmt(rf.predict(X)[0]),  key=lambda x: x["persentase"], reverse=True),
        "ensemble": sorted(fmt(((np.clip(knn.predict(X)[0],0,None)+np.clip(mlp.predict(X)[0],0,None)+np.clip(xgb.predict(X)[0],0,None)+np.clip(rf.predict(X)[0],0,None))/4)), key=lambda x: x["persentase"], reverse=True),
    })


# ── ENDPOINT HEALTH CHECK ─────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "pesan": "Server aktif", "model": "Ensemble (KNN+MLP+XGB+RF)"})


if __name__ == "__main__":
    print("Server Flask Paint Color berjalan di port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=False)
