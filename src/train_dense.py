# ==============================================
# 👕 Fashion MNIST - Simple Dense Model Training
# ==============================================

import tensorflow as tf
from tensorflow.keras import layers, models, datasets
import matplotlib.pyplot as plt
import os

# Create folders if not exist
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1️⃣ Load Fashion MNIST dataset
(train_images, train_labels), (test_images, test_labels) = datasets.fashion_mnist.load_data()

# 2️⃣ Normalize images (scale pixel values between 0 and 1)
train_images = train_images / 255.0
test_images = test_images / 255.0

# 3️⃣ Define a simple Dense Neural Network model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),       # Flatten 28x28 image → 784 vector
    layers.Dense(128, activation='relu'),       # Hidden layer with ReLU activation
    layers.Dense(10, activation='softmax')      # Output layer for 10 classes
])

# 4️⃣ Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5️⃣ Train the model
history = model.fit(train_images, train_labels,
                    epochs=5,
                    validation_split=0.1,
                    batch_size=32)

# 6️⃣ Save trained model
model.save('models/fashion_dense_model.h5')

# 7️⃣ Plot training accuracy and validation accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Dense Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('results/dense_accuracy.png')
plt.close()

print("✅ Dense model trained and saved successfully!")
