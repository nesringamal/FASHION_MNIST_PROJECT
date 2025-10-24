from tensorflow.keras.datasets import fashion_mnist
from PIL import Image
import os

# Load Fashion MNIST test data
(_, _), (test_images, test_labels) = fashion_mnist.load_data()

# Folder to save images (تأكد من المسار كامل لتجنب مشاكل path)
save_dir = "C:/Users/Nesrin Gamal/DEPI DS Track/FASHION_MNIST_PROJECT/test_images"
os.makedirs(save_dir, exist_ok=True)  # لو المجلد مش موجود، ينشئه

# Save first 20 images as example
for i in range(20):
    img = Image.fromarray(test_images[i])  # convert numpy array to image
    file_path = f"{save_dir}/image_{i}_label_{test_labels[i]}.png"
    img.save(file_path)
    print(f"✅ Saved {file_path}")

print(f"🎉 All images saved to {save_dir}")
