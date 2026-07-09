import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATHS = ["railway_cnn_model.keras", "railway_cnn_model.h5"]
ESP32_STREAM_URLS = [
    "http://10.245.152.234:81/stream",
    "http://10.245.152.234:81/stream?type=0",
]


def load_trained_model():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"Loading model from {path}")
            return load_model(path, compile=False)
    raise FileNotFoundError("No trained model found. Train the model first.")


def open_camera():
    for url in ESP32_STREAM_URLS:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✅ Connected to ESP32-CAM: {url}")
                return cap, "ESP32-CAM"
            cap.release()

    for index in range(3):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✅ Connected to local webcam (index {index})")
                return cap, "Webcam"
            cap.release()

    raise RuntimeError("Unable to connect to ESP32-CAM or local webcam")


def preprocess_frame(frame):
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def predict_label(model, frame):
    input_tensor = preprocess_frame(frame)
    prediction = float(model(input_tensor, training=False)[0][0].numpy())

    if prediction >= 0.5:
        return "Safe", prediction * 100.0, (0, 255, 0)
    return "Crack detected", (1.0 - prediction) * 100.0, (0, 0, 255)


model = load_trained_model()
cap, camera_name = open_camera()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to receive frame")
        break

    label, confidence, color = predict_label(model, frame)

    cv2.putText(frame, f"{label}: {confidence:.1f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Camera: {camera_name}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, "Railway Crack Detector", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("Railway Crack Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()