# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 03:07:34 2026

@author: Prabhat Rai
"""

from flask import Flask, render_template, request
import cv2
from werkzeug.utils import secure_filename
import os

from fix_model import build_model

# ---------------- CONFIG ----------------
IMG_SIZE = 70
UPLOAD_FOLDER = "static/uploads"
LABELS = ["With Mask", "Without Mask"]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- LOAD MODEL ----------------
model = build_model()
model.load_weights("face_mask.h5")

# ---------------- IMAGE PREPROCESS ----------------
def prepare_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return img

# ---------------- ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_url = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            filename = secure_filename(file.filename)
            path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(path)

            img = prepare_image(path)
            pred = model.predict(img)[0][0]

            prediction = LABELS[int(round(pred))]
            confidence = round(float(pred if pred > 0.5 else 1 - pred) * 100, 2)

            # Pass image path to frontend
            image_url = f"/{path}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_url=image_url
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
