import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ==========================
# Load Trained CNN Model
# ==========================
model = load_model("railway_cnn_model.h5")

# ==========================
# ESP32-CAM Stream URL
# ==========================
url = "http://10.245.152.234:81/stream"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("❌ Cannot connect to ESP32-CAM!")
    exit()

print("✅ Connected to ESP32-CAM")
print("Press 'q' to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("❌ Failed to receive frame")
        break

    # --------------------------
    # Prepare image for CNN
    # --------------------------
    img = cv2.resize(frame, (128, 128))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    # --------------------------
    # Predict
    # --------------------------
    prediction = model.predict(img, verbose=0)[0][0]

    if prediction > 0.5:
        label = "SAFE"
        color = (0, 255, 0)
    else:
        label = "DANGER! CRACK DETECTED"
        color = (0, 0, 255)

    # --------------------------
    # Display Prediction
    # --------------------------
    cv2.rectangle(frame, (10, 10), (450, 70), (0, 0, 0), -1)

    cv2.putText(
        frame,
        label,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        3,
    )

    cv2.imshow("Railway Crack Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()