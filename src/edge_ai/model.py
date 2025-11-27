import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Load dataset (placeholder - replace with your Kaggle dataset)
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "recycle_data/train", image_size=(128, 128), batch_size=32)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "recycle_data/val", image_size=(128, 128), batch_size=32)

# Build a lightweight CNN
model = models.Sequential([
    layers.Rescaling(1./255),
    layers.Conv2D(16, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train_ds, validation_data=val_ds, epochs=5)
model.save("recycle_model.h5")

converter = tf.lite.TFLiteConverter.from_saved_model("recycle_model.h5")
tflite_model = converter.convert()

with open("recycle_model.tflite", "wb") as f:
    f.write(tflite_model)

import numpy as np
import tensorflow as tf
from PIL import Image

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="recycle_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load image
img = Image.open("sample_plastic.jpg").resize((128,128))
img = np.array(img, dtype=np.float32) / 255.0
img = np.expand_dims(img, axis=0)

interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()
prediction = interpreter.get_tensor(output_details[0]['index'])

print("Predicted class:", np.argmax(prediction))
