"""Flask version: serves the website and the same model as an API.

    python api/app.py        then open http://localhost:5000
    curl -F image=@xray.jpg http://localhost:5000/api/predict
"""
import json
import threading
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CUT = json.loads((ROOT / "model/metrics.json").read_text())["threshold"]
net = tf.lite.Interpreter(model_content=b"".join(p.read_bytes() for p in sorted(ROOT.glob("model/*.part?"))))
net.allocate_tensors()
XRAY = net.get_input_details()[0]["index"]
SCORE = next(o["index"] for o in net.get_output_details() if o["shape"].size == 0)      # the other output is the 7x7 map
lock = threading.Lock()                       # the interpreter handles one image at a time

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


@app.get("/")
@app.get("/<path:name>")
def site(name="index.html"):
    return send_from_directory(ROOT / "docs", name)


@app.post("/api/predict")
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Send the X-ray as a form file called 'image'."), 400
    try:
        img = Image.open(file.stream).convert("L").resize((224, 224), Image.BILINEAR)
    except (OSError, Image.DecompressionBombError):
        return jsonify(error="That file is not a picture."), 400
    with lock:
        net.set_tensor(XRAY, np.asarray(img, np.float32)[None, ..., None])
        net.invoke()
        score = float(net.get_tensor(SCORE))
    return jsonify(score=round(score, 4), threshold=CUT, pneumonia=score >= CUT,
                   note="Student project, not a medical test.")


if __name__ == "__main__":
    app.run(port=5000)
