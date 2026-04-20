import os
import time
import json
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import numpy as np
from PIL import Image
import tensorflow as tf

# -------------------
# BASIC CONFIG
# -------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "models", "ragi_cnn.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "models", "class_indices.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMAGE_SIZE = (128, 128)
ALLOWED_EXT = {"png", "jpg", "jpeg"}

SENSOR_FIELDS = ["soil_moisture", "air_temp", "air_humidity", "soil_temp", "npk"]

# -------------------
# APP INIT
# -------------------
app = Flask(__name__, static_folder=".")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

latest_readings = {}   # node_id -> latest sensor reading
history = {}           # node_id -> list of readings

# -------------------
# LOAD CNN MODEL
# -------------------
print("🔁 Loading CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_INDICES_PATH) as f:
    class_indices = json.load(f)
idx_to_label = {v: k for k, v in class_indices.items()}

# -------------------
# DISEASE KNOWLEDGE BASE
# -------------------
DISEASE_INFO = {
    "healthy": {
        "title": "Healthy Ragi Leaf",
        "description": "No disease symptoms detected.",
        "controls": []
    },
    "downy": {
        "title": "Downy Mildew",
        "description": "Fungal disease favored by high humidity and cool weather.",
        "controls": [
            "Seed treatment with Metalaxyl 35% WS @ 6 g/kg seed",
            "Foliar spray: Metalaxyl + Mancozeb @ 2 g/L",
            "Improve field drainage",
            "Avoid overhead irrigation"
        ]
    },
    "mottle": {
        "title": "Mottle Disease (Viral)",
        "description": "Virus transmitted mainly by aphids.",
        "controls": [
            "Remove infected plants",
            "Spray Imidacloprid 0.3 ml/L",
            "Use resistant varieties"
        ]
    },
    "smut": {
        "title": "Smut Disease",
        "description": "Seed-borne fungal disease affecting ear heads.",
        "controls": [
            "Seed treatment with Carbendazim @ 2 g/kg",
            "Crop rotation",
            "Use certified seeds"
        ]
    },
    "wilt": {
        "title": "Wilt Disease",
        "description": "Soil-borne fungal disease causing sudden wilting.",
        "controls": [
            "Soil application of Trichoderma viride",
            "Improve drainage",
            "Avoid water stagnation"
        ]
    },
    "seedling": {
        "title": "Seedling Blight / Damping Off",
        "description": "Occurs in nursery stage due to excess moisture.",
        "controls": [
            "Raised nursery beds",
            "Avoid excess watering",
            "Copper fungicide drenching"
        ]
    },
    "non_ragi": {
        "title": "Non-Ragi Leaf",
        "description": "Uploaded image does not belong to ragi crop.",
        "controls": []
    }
}

# -------------------
# SENSOR STORAGE
# -------------------
def add_sensor_reading(node_id, data):
    ts = int(time.time())
    reading = {
        "node_id": node_id,
        "timestamp": ts,
        "timestamp_iso": datetime.fromtimestamp(ts).isoformat()
    }

    for k in SENSOR_FIELDS:
        reading[k] = float(data.get(k, 0))

    latest_readings[node_id] = reading
    history.setdefault(node_id, []).append(reading)

    if len(history[node_id]) > 200:
        history[node_id] = history[node_id][-200:]

# -------------------
# ENV ANALYSIS
# -------------------
def analyze_env(sensor):
    if not sensor:
        return {"risk": "unknown", "issues": []}

    risk = "low"
    issues = []

    if sensor["air_humidity"] > 85:
        risk = "high"
        issues.append("High humidity favors fungal diseases")

    if sensor["soil_moisture"] > 80:
        risk = "high"
        issues.append("Waterlogging detected")

    return {"risk": risk, "issues": issues}

# -------------------
# RECOMMENDATION ENGINE
# -------------------
def build_recommendation(disease_code, sensor):
    base = DISEASE_INFO.get(disease_code, DISEASE_INFO["healthy"])
    env = analyze_env(sensor)

    return {
        "disease_title": base["title"],
        "disease_description": base["description"],
        "environment_summary": f"Environment risk level estimated as: {env['risk'].upper()}",
        "environment_issues": env["issues"],
        "extra_notes": base["controls"]
    }

# -------------------
# ROUTES
# -------------------
@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")

@app.route("/uploads/<name>")
def uploads(name):
    return send_from_directory(UPLOAD_FOLDER, name)

# ✅ ESP32 SENSOR ENDPOINT (FIXED)
@app.route("/api/sensor-data", methods=["POST"])
def api_sensor_data():
    data = request.get_json(force=True)
    node_id = data.get("node_id", "node_01")
    add_sensor_reading(node_id, data)
    return jsonify({"status": "ok"})

# ✅ DASHBOARD POLLING ENDPOINT
@app.route("/api/latest/<node_id>")
def api_latest(node_id):
    return jsonify(latest_readings.get(node_id, {"status": "empty"}))

# ✅ IMAGE DETECTION
@app.route("/api/detect", methods=["POST"])
def api_detect():
    file = request.files["image"]
    node_id = request.form.get("node_id", "node_01")

    fname = f"{int(time.time())}_{secure_filename(file.filename)}"
    path = os.path.join(UPLOAD_FOLDER, fname)
    file.save(path)

    img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
    arr = np.expand_dims(np.array(img) / 255.0, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    label = idx_to_label[idx]
    confidence = float(preds[idx])

    disease_code = label.lower()
    sensor = latest_readings.get(node_id)
    rec = build_recommendation(disease_code, sensor)

    return jsonify({
        "status": "ok",
        "raw_label": label,
        "disease_code": disease_code,
        "confidence": round(confidence, 3),
        "sensor_used": sensor is not None,
        "recommendation": rec,
        "image_url": f"/uploads/{fname}"
    })

# -------------------
# RUN
# -------------------
if __name__ == "__main__":
    print("🌱 Phytobiome server running on http://0.0.0.0:5001")
    app.run(host="0.0.0.0", port=5001, debug=True)