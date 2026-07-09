import os
import time
import cv2
import numpy as np
import requests
from tensorflow.keras.models import load_model

MODEL_PATHS = ["railway_cnn_model.keras", "railway_cnn_model.h5"]


def load_trained_model():
    for p in MODEL_PATHS:
        if os.path.exists(p):
            print("Loading model from", p)
            return load_model(p, compile=False)
    raise FileNotFoundError("Model not found. Put railway_cnn_model.keras or .h5 in the folder")


def preprocess_frame(frame):
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def predict_probs(model, frame):
    x = preprocess_frame(frame)
    out = model.predict(x, verbose=0)
    out = np.asarray(out)
    if out.ndim == 2 and out.shape[1] == 1:
        safe = float(out[0, 0])
        crack = 1.0 - safe
    elif out.ndim == 2 and out.shape[1] == 2:
        crack = float(out[0, 0])
        safe = float(out[0, 1])
    else:
        safe = float(out.ravel()[0])
        crack = 1.0 - safe
    return crack, safe


def main():
    url = os.getenv('ESP32_URL')
    if not url:
        ip = os.getenv('ESP32_IP', '10.170.255.234')
        url = f'http://{ip}/capture'
    print('Using camera URL:', url)

    model = load_trained_model()

    print("Press 'q' in the image window to quit")
    try:
        while True:
            try:
                r = requests.get(url, timeout=5)
                if r.status_code != 200 or not r.content:
                    print('Failed to fetch frame, status', r.status_code)
                    time.sleep(0.5)
                    continue
                arr = np.frombuffer(r.content, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    print('Invalid image received')
                    time.sleep(0.5)
                    continue

                crack, safe = predict_probs(model, frame)
                if crack >= safe:
                    label = f'Crack detected: {crack * 100:.1f}%'
                    color = (0, 0, 255)
                else:
                    label = f'Safe: {safe * 100:.1f}%'
                    color = (0, 255, 0)

                cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.imshow('Live Detection', frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except KeyboardInterrupt:
                break
            except Exception as e:
                print('Error fetching or decoding frame:', e)
                time.sleep(0.5)
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
