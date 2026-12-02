"""
MoodScan — Face-based Mood Detector
Flask backend: face detection (OpenCV Haar Cascade) + emotion classification
(pretrained mini_XCEPTION CNN, trained on FER2013) -> mapped to 4 mood buckets:
Fresh, Happy, Sad, Not Well.

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import base64
import random
import time
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load models once at startup
# ---------------------------------------------------------------------------
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
EMOTION_MODEL_PATH = "models/fer2013_mini_XCEPTION.102-0.66.hdf5"
emotion_model = load_model(EMOTION_MODEL_PATH, compile=False)
EMOTION_TARGET_SIZE = emotion_model.input_shape[1:3]  # (64, 64)

# Class order the mini_XCEPTION model was trained with (FER2013)
RAW_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Map the 7 raw FER2013 emotions -> Pritam's 4 mood buckets
MOOD_MAP = {
    "happy": "Happy",
    "neutral": "Fresh",
    "surprise": "Fresh",
    "sad": "Sad",
    "angry": "Not Well",
    "disgust": "Not Well",
    "fear": "Not Well",
}

MOOD_META = {
    "Fresh":    {"emoji": "🌿", "color": "#39ffe0", "label": "Fresh & Calm"},
    "Happy":    {"emoji": "😄", "color": "#ffd23f", "label": "Happy"},
    "Sad":      {"emoji": "😔", "color": "#4a8fe7", "label": "Sad"},
    "Not Well": {"emoji": "😣", "color": "#ff4d6d", "label": "Not Well / Stressed"},
}

# ---------------------------------------------------------------------------
# Suggestions shown when mood is Sad or Not Well
# ---------------------------------------------------------------------------
SAD_SUGGESTIONS = [
    "Step outside for 5 minutes — sunlight and fresh air genuinely shift mood.",
    "Call or message one person you trust. You don't have to explain everything, just say hi.",
    "Play one song that always lifts you up. Just one, on purpose.",
    "Drink a full glass of water and eat something — low energy often masquerades as sadness.",
    "Write down what's bothering you in 3 lines. Naming it takes away some of its weight.",
    "Do a 2-minute breathing exercise: inhale 4s, hold 4s, exhale 6s. Repeat 5 times.",
    "Give yourself permission to do nothing for 15 minutes. Rest isn't a waste of time.",
    "Look back at one thing you built or finished recently. It happened because of you.",
]

NOT_WELL_SUGGESTIONS = [
    "Take a proper break from the screen for 10 minutes — stand up, stretch, look far away.",
    "Check if you've eaten and slept enough today. Stress hits harder on an empty tank.",
    "Unclench your jaw and shoulders right now — tension builds up without us noticing.",
    "Step away from whatever's frustrating you for 15 minutes before going back to it.",
    "Talk to someone about what's stressing you out, even briefly. It helps more than it seems.",
    "Try box breathing: 4s in, 4s hold, 4s out, 4s hold. Do it for one minute.",
    "If this feeling sticks around for days, it's worth talking to a doctor or counsellor — that's a normal, smart thing to do, not a big deal.",
]

GROUNDING_LINE = "Whatever the scan shows, it's one moment, not a verdict on your day."


def pick_suggestions(mood: str, n: int = 3):
    pool = SAD_SUGGESTIONS if mood == "Sad" else NOT_WELL_SUGGESTIONS
    return random.sample(pool, k=min(n, len(pool)))


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def decode_base64_image(data_url: str) -> np.ndarray:
    """Convert a 'data:image/jpeg;base64,...' string into a BGR OpenCV image."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def detect_largest_face(bgr_image: np.ndarray):
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    # pick the largest detected face (closest to camera)
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return gray[y : y + h, x : x + w], (int(x), int(y), int(w), int(h))


def predict_emotion(face_gray: np.ndarray):
    face = cv2.resize(face_gray, EMOTION_TARGET_SIZE)
    face = face.astype("float32") / 255.0
    face = (face - 0.5) * 2.0  # match training preprocessing
    face = np.expand_dims(face, axis=(0, -1))  # -> (1, 64, 64, 1)
    preds = emotion_model.predict(face, verbose=0)[0]
    return {RAW_EMOTIONS[i]: float(preds[i]) for i in range(len(RAW_EMOTIONS))}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "No image received"}), 400

    try:
        bgr_image = decode_base64_image(image_data)
    except Exception:
        return jsonify({"error": "Could not decode image"}), 400

    result = detect_largest_face(bgr_image)
    if result is None:
        return jsonify({"face_detected": False, "message": "No face detected. Face the camera directly with good lighting."})

    face_gray, box = result
    probs = predict_emotion(face_gray)
    raw_emotion = max(probs, key=probs.get)
    confidence = round(probs[raw_emotion] * 100, 1)
    mood = MOOD_MAP[raw_emotion]
    meta = MOOD_META[mood]

    response = {
        "face_detected": True,
        "box": box,
        "raw_emotion": raw_emotion,
        "mood": mood,
        "mood_label": meta["label"],
        "emoji": meta["emoji"],
        "color": meta["color"],
        "confidence": confidence,
        "probabilities": {k: round(v * 100, 1) for k, v in probs.items()},
        "timestamp": time.time(),
    }

    if mood in ("Sad", "Not Well"):
        response["suggestions"] = pick_suggestions(mood)
        response["grounding_line"] = GROUNDING_LINE

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
