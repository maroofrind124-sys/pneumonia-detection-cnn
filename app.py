from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

# Load trained model (place pneumonia_cnn_model.keras in same folder as this file)
MODEL_PATH = "pneumonia_cnn_model.keras"
model = load_model(MODEL_PATH)

IMG_SIZE = (150, 150)
THRESHOLD = 0.6  # same threshold used during evaluation

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------------------------------------------
# Helper function: Check if the uploaded image looks
# like a grayscale chest X-ray (and not a random photo,
# graph, screenshot, etc.)
#
# X-ray images are almost grayscale: for most pixels,
# the R, G, and B values are very close to each other.
# Random colorful images (charts, photos) will have a
# much lower 'grayscale ratio'.
# ---------------------------------------------------
def is_likely_xray(img_path, threshold=0.85):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img.resize((100, 100)))

    r = arr[:, :, 0].astype(int)
    g = arr[:, :, 1].astype(int)
    b = arr[:, :, 2].astype(int)

    diff = np.abs(r - g) + np.abs(g - b) + np.abs(r - b)
    grayscale_ratio = np.mean(diff < 15)

    return grayscale_ratio > threshold, grayscale_ratio


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Step A: Validate that the image looks like a chest X-ray
    valid, ratio = is_likely_xray(filepath)
    if not valid:
        return jsonify({
            "error": "This doesn't appear to be a valid chest X-ray image. Please upload an X-ray."
        }), 400

    # Step B: Preprocess image
    img = image.load_img(filepath, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = float(model.predict(img_array)[0][0])

    if prediction > THRESHOLD:
        label = "PNEUMONIA"
        confidence = prediction
    else:
        label = "NORMAL"
        confidence = 1 - prediction

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 2)
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
