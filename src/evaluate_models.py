# ======================================================
# 📊 Evaluate All Fashion MNIST Models and Compare Results
# ======================================================

import tensorflow as tf
from tensorflow.keras import datasets
import numpy as np
import os

# 1️⃣ Load test data
(_, _), (test_images, test_labels) = datasets.fashion_mnist.load_data()

# 2️⃣ Prepare data for both Dense and CNN models
test_images_dense = test_images / 255.0
test_images_cnn = test_images.reshape(-1, 28, 28, 1) / 255.0

# 3️⃣ Dictionary of models (name → path, data type)
models_info = {
    "Dense": ("models/fashion_dense_model.h5", test_images_dense),
    "CNN": ("models/fashion_cnn_model.h5", test_images_cnn),
    "Dropout": ("models/fashion_dropout_model.h5", test_images_cnn)
}

results = {}

# 4️⃣ Evaluate each model
for name, (path, x_data) in models_info.items():
    if not os.path.exists(path):
        print(f"⚠️ Model file not found: {path}")
        continue

    print(f"\n🔍 Evaluating {name} model...")
    model = tf.keras.models.load_model(path)
    loss, acc = model.evaluate(x_data, test_labels, verbose=0)
    results[name] = acc
    print(f"{name} Accuracy: {acc * 100:.2f}%")

# 5️⃣ Find best model
if results:
    best_model = max(results, key=results.get)
    print("\n🏆 Best Model:", best_model)
    print(f"✅ Accuracy: {results[best_model] * 100:.2f}%")

# 6️⃣ Save the best model to a separate file
    best_model_path = models_info[best_model][0]  # path of the best model
    best_model_save_path = "models/best_model.h5"
    model = tf.keras.models.load_model(best_model_path)
    model.save(best_model_save_path)
    print(f"💾 Best model saved to: {best_model_save_path}")
else:
    print("\n❌ No models found to evaluate.")
