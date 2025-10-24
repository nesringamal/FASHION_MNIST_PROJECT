# ==============================================
# 🧠 Fashion MNIST - CNN Model Training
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

# 2️⃣ Reshape images to include channel dimension (28x28x1)
train_images = train_images.reshape(-1, 28, 28, 1) / 255.0
test_images = test_images.reshape(-1, 28, 28, 1) / 255.0

# 3️⃣ Define a CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  # Convolution layer 1
    layers.MaxPooling2D((2, 2)),                                            # Pooling layer 1
    layers.Conv2D(64, (3, 3), activation='relu'),                           # Convolution layer 2
    layers.MaxPooling2D((2, 2)),                                            # Pooling layer 2
    layers.Flatten(),                                                       # Flatten for Dense layers
    layers.Dense(64, activation='relu'),                                    # Fully connected layer
    layers.Dense(10, activation='softmax')                                  # Output layer (10 classes)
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
model.save('models/fashion_cnn_model.h5')

# 7️⃣ Plot accuracy curves
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('results/cnn_accuracy.png')
plt.close()

print("✅ CNN model trained and saved successfully!")
