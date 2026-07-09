import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model(
    "railway_cnn_model.h5"
)

img = image.load_img(
    "test.jpg",
    target_size=(128,128)
)

img = image.img_to_array(img)

img = img / 255.0

img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

print("Prediction Value:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("SAFE TRACK")
else:
    print("CRACK DETECTED")