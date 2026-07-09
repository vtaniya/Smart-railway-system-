import os
import time
import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATHS = ["railway_cnn_model.keras", "railway_cnn_model.h5"]
STREAM_URLS = [
    "http://10.245.152.234:81/stream",
    "http://10.245.152.234:81/stream?type=0",
]
RECONNECT_DELAY_SECONDS = 1.0


def load_trained_model():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"Loading model from {path}")
            return load_model(path, compile=False)
    raise FileNotFoundError("No trained model found. Train the model first.")


def open_camera():
    for url in STREAM_URLS:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            print(f"✅ Connected to ESP32-CAM: {url}")
            return cap

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        print("✅ Connected to local webcam")
        return cap

    raise RuntimeError("Unable to connect to ESP32-CAM or local webcam")


def preprocess_frame(frame):
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def classify_frame(model, frame):
    input_tensor = preprocess_frame(frame)
    prediction = float(model(input_tensor, training=False)[0][0].numpy())

    safe_prob = prediction
    crack_prob = 1.0 - prediction

    if safe_prob >= 0.5:
        label = f"SAFE: {safe_prob * 100:.1f}%"
        color = (0, 255, 0)
    else:
        label = f"CRACK DETECTED: {crack_prob * 100:.1f}%"
        color = (0, 0, 255)

    return label, color


def run_detection_loop(model):
    cap = None
    print("Press 'q' to quit")

    try:
        while True:
            if cap is None:
                try:
                    cap = open_camera()
                except RuntimeError as exc:
                    print(f"⚠️ {exc}. Retrying in {RECONNECT_DELAY_SECONDS} second(s)...")
                    time.sleep(RECONNECT_DELAY_SECONDS)
                    continue

            ret, frame = cap.read()
            if not ret or frame is None:
                print("⚠️ Lost camera stream. Reconnecting...")
                if cap is not None:
                    cap.release()
                cap = None
                continue

            label, color = classify_frame(model, frame)
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, "Railway Crack Detector", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Railway Crack Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Detection loop stopped by user")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    model = load_trained_model()
    run_detection_loop(model)