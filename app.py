import io, json, os
import gdown
from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
species_path = os.path.join(MODELS_DIR, "species_best.keras")
if not os.path.exists(species_path):
    gdown.download("https://drive.google.com/uc?id=10yWnxTbM4E-K6nI-0_vCpGKq3B8S5eNM", species_path, quiet=False)

species_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "species_best.keras"))
health_path = os.path.join(MODELS_DIR, "health_best.keras")
if not os.path.exists(health_path):
    gdown.download("https://drive.google.com/uc?id=1LESoMs8Jb7RYcWa9ESpyOGWihKdN3Rfi", health_path, quiet=False)

health_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "health_best.keras"))

with open(os.path.join(MODELS_DIR, "species_labels.json"), "r", encoding="utf-8") as f:
    species_labels = json.load(f)
with open(os.path.join(MODELS_DIR, "health_labels.json"), "r", encoding="utf-8") as f:
    health_labels = json.load(f)

def prepare_image(file_storage):
    img = Image.open(io.BytesIO(file_storage.read())).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
    return preprocess_input(arr)

def top_predictions(probs, labels, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [{"label": labels[int(i)], "confidence": round(float(probs[int(i)]) * 100, 2)} for i in order]

@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    if request.method == "POST":
                file = request.files.get("image") or request.files.get("leaf") or request.files.get("file")

        if not file or not file.filename:
            error = "Please upload a leaf image first."
        else:
            try:
                x = prepare_image(file)
                result = {
                    "species_top": top_predictions(species_model.predict(x, verbose=0)[0], species_labels, k=3),
                    "health_top": top_predictions(health_model.predict(x, verbose=0)[0], health_labels, k=3),
                }
            except Exception as exc:
                error = f"Could not analyze image: {exc}"
    return render_template("index.html", result=result, error=error)

@app.route("/healthz")
def healthz():
    return "ok", 200
