# ======================================================
# 📊 Predict Fashion MNIST Class for New Input Image
# ======================================================

import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import os

# 1️⃣ Fashion MNIST class labels
class_labels = [
    "T-shirt/top",   # 0
    "Trouser",       # 1
    "Pullover",      # 2
    "Dress",         # 3
    "Coat",          # 4
    "Sandal",        # 5
    "Shirt",         # 6
    "Sneaker",       # 7
    "Bag",           # 8
    "Ankle boot"     # 9
]

# 2️⃣ Load the best saved model
best_model_path = "models/best_model.h5"
if not os.path.exists(best_model_path):
    print(f"❌ Best model not found at {best_model_path}. Make sure to run the evaluation script first.")
    exit()

model = load_model(best_model_path)
print(f"✅ Loaded best model from {best_model_path}")

# 3️⃣ Ask user for image path
image_path = input("Enter the path of the 28x28 grayscale image: ")

# 4️⃣ Try to open the image
try:
    img = Image.open(image_path).convert('L')  # convert to grayscale
except:
    print("❌ Error: cannot open image. Make sure the path is correct.")
    exit()

# 5️⃣ Resize image to 28x28 if not already
img = img.resize((28,28))

# 6️⃣ Convert image to numpy array
img_array = np.array(img)

# 7️⃣ Normalize the pixel values (0-1)
img_array = img_array / 255.0

# 8️⃣ Add batch and channel dimensions for CNN
img_array = np.expand_dims(img_array, axis=0)  # batch dimension
img_array = np.expand_dims(img_array, axis=-1) # channel dimension

# 9️⃣ Make prediction
pred = model.predict(img_array)
pred_class = np.argmax(pred, axis=1)[0]
pred_label = class_labels[pred_class]

# 🔟 Print predicted class label
print(f"🏷️ Predicted class: {pred_label} (class {pred_class})")
