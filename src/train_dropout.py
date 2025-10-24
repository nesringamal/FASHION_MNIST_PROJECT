# ====================================================
# 🎯 Fashion MNIST - CNN Model with Dropout Training
# ====================================================

import tensorflow as tf
from tensorflow.keras import layers, models, datasets
import matplotlib.pyplot as plt
import os

# Create folders if not exist
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1️⃣ Load Fashion MNIST dataset
(train_images, train_labels), (test_images, test_labels) = datasets.fashion_mnist.load_data()

# 2️⃣ Reshape and normalize images
train_images = train_images.reshape(-1, 28, 28, 1) / 255.0
test_images = test_images.reshape(-1, 28, 28, 1) / 255.0

# 3️⃣ Define CNN model with Dropout layers
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  # Conv layer 1
    layers.MaxPooling2D((2, 2)),                                            # Pooling 1
    layers.Dropout(0.25),                                                   # Dropout (reduces overfitting)
    
    layers.Conv2D(64, (3, 3), activation='relu'),                           # Conv layer 2
    layers.MaxPooling2D((2, 2)),                                            # Pooling 2
    layers.Dropout(0.25),                                                   # Another dropout
    
    layers.Flatten(),                                                       # Flatten to vector
    layers.Dense(128, activation='relu'),                                   # Dense layer
    layers.Dropout(0.5),                                                    # Dropout before output
    layers.Dense(10, activation='softmax')                                  # Output layer (10 classes)
])

# 4️⃣ Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5️⃣ Train model
history = model.fit(train_images, train_labels,
                    epochs=8,                  # More epochs for better results
                    validation_split=0.1,
                    batch_size=64)

# 6️⃣ Save trained model
model.save('models/fashion_dropout_model.h5')

# 7️⃣ Plot accuracy curve
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN + Dropout Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('results/dropout_accuracy.png')
plt.close()

print("✅ CNN + Dropout model trained and saved successfully!")
