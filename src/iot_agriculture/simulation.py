# edge_train_and_convert.py
# Requires: tensorflow (2.x), numpy
# Run in Colab or on a machine with TensorFlow installed.

import tensorflow as tf
import numpy as np
import os

# ---- Config ----
TRAIN_SUBSET = 20000        # reduce for speed / resource limits
EPOCHS = 5                  # increase to improve accuracy
BATCH_SIZE = 64
MODEL_NAME = "fashion_edge_small"
OUTPUT_DIR = "/content"     # change to '/mnt/data' or local path if desired

# ---- Load data ----
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# Optional: use a smaller subset for quick iteration
x_train = x_train[:TRAIN_SUBSET]
y_train = y_train[:TRAIN_SUBSET]

# ---- Model definition (small, edge-friendly) ----
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28,28,1)),
        tf.keras.layers.Conv2D(16, 3, activation='relu'),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    return model

model = create_model()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---- Train ----
history = model.fit(x_train, y_train, validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE)

# ---- Evaluate ----
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("Test accuracy:", test_acc)

# ---- Save Keras model ----
keras_path = os.path.join(OUTPUT_DIR, MODEL_NAME + ".h5")
model.save(keras_path)
print("Saved Keras model to:", keras_path)

# ---- Convert to TFLite (float32) ----
tflite_path = os.path.join(OUTPUT_DIR, MODEL_NAME + ".tflite")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(tflite_path, "wb") as f:
    f.write(tflite_model)
print("Saved TFLite model to:", tflite_path, "size:", os.path.getsize(tflite_path))

# ---- Quantize (post-training dynamic range quantization) ----
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant_path = os.path.join(OUTPUT_DIR, MODEL_NAME + "_quant.tflite")
tflite_quant = converter.convert()
with open(tflite_quant_path, "wb") as f:
    f.write(tflite_quant)
print("Saved quantized TFLite model to:", tflite_quant_path, "size:", os.path.getsize(tflite_quant_path))

# ---- Quick TFLite inference test (optional) ----
interpreter = tf.lite.Interpreter(model_path=tflite_quant_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# run inference on first 100 test images and compute accuracy
correct = 0
for i in range(100):
    img = x_test[i:i+1].astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    pred = np.argmax(output)
    if pred == y_test[i]:
        correct += 1
print("TFLite sample accuracy (100 imgs):", correct/100.0)

# ---- Save a short deployment README ----
readme = f"""
Model: {MODEL_NAME}
Test accuracy (float Keras eval): {test_acc:.4f}
Keras model path: {keras_path}
TFLite model path: {tflite_path}
Quantized TFLite model path: {tflite_quant_path}
To deploy: copy quantized TFLite to Raspberry Pi, install tflite-runtime, run inference on camera frames.
"""
with open(os.path.join(OUTPUT_DIR, MODEL_NAME + "_README.txt"), "w") as fh:
    fh.write(readme)
print("Wrote README to output dir.")
