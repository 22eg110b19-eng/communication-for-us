from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import json, cv2, base64
import mediapipe as mp

app = Flask(__name__, static_folder="static", template_folder="static")

# Load model + labels
model = tf.keras.models.load_model("model.h5")
with open("labels.json", "r") as f:
    labels = json.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    image_data = data["image"].split(",")[1]
    image_bytes = base64.b64decode(image_data)
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            landmarks = []
            for lm in handLms.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            prediction = model.predict(np.array([landmarks]))
            class_id = int(np.argmax(prediction))
            return jsonify({"prediction": labels[class_id]})

    return jsonify({"prediction": "No hand detected"})

if __name__ == "__main__":
    app.run(debug=True)
