#!/usr/bin/env python
# coding: utf-8

# # Assignment Deep Learning 
# ## Nesrin Gamal

# In[1]:


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt


# In[2]:


# Load Fashion MNIST dataset
fashion_mnist = keras.datasets.fashion_mnist
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()


# In[3]:


print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)


# In[4]:


# Normalize the pixel values (0–255) to (0–1)
x_train = x_train / 255.0
x_test = x_test / 255.0


# In[5]:


# Define class names for better visualization
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


# In[6]:


plt.figure(figsize=(8,8))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(x_train[i], cmap='viridis')   # lowercase x_train
    plt.title(class_names[y_train[i]], fontsize=9)    # lowercase y_train
    plt.axis('off')

plt.tight_layout()
plt.show()


# In[7]:


# Build the neural network model
model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),        # Flatten image to vector
    layers.Dense(128, activation='relu'),        # Hidden layer
    layers.Dropout(0.2),                         # Dropout for regularization
    layers.Dense(10, activation='softmax')       # Output layer (10 classes)
])


# In[8]:


# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# In[9]:


# Train the model
history = model.fit(x_train, y_train, epochs=10, validation_split=0.1)


# In[10]:


train_acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
print("Final Training Accuracy:", train_acc[-1])
print("Final Validation Accuracy:", val_acc[-1])


# In[11]:


# Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("Test accuracy:", test_acc)


# In[12]:


plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy Curve')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Curve')
plt.legend()
plt.show()


# In[13]:


model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),     
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),               
    layers.Dropout(0.3),                       
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(10, activation='softmax')    
])


# In[14]:


optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# In[15]:


early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)


# In[16]:


history = model.fit(
    x_train, y_train,
    epochs=25,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)


# In[17]:


train_acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
print("Final Training Accuracy:", train_acc[-1])
print("Final Validation Accuracy:", val_acc[-1])


# In[18]:


# Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("Test accuracy:", test_acc)


# In[19]:


plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy Curve')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Curve')
plt.legend()
plt.show()


# In[20]:


#  Final Improved CNN for Fashion MNIST
##  Ensure the data has the correct 4D shape (N, 28, 28, 1)

if len(x_train.shape) == 3:
    x_train = x_train[..., tf.newaxis]
    x_test = x_test[..., tf.newaxis]
elif len(x_train.shape) == 5:
    x_train = x_train.squeeze()
    x_train = x_train[..., tf.newaxis]
    x_test = x_test.squeeze()
    x_test = x_test[..., tf.newaxis]

print(" Data shape:", x_train.shape)


# In[21]:


#  Data Augmentation - to generate more diverse images
datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=10,       # random rotations (±10 degrees)
    width_shift_range=0.1,   # horizontal shift
    height_shift_range=0.1,  # vertical shift
    horizontal_flip=True     # random horizontal flips
)
datagen.fit(x_train)


# In[22]:


# Build a deeper CNN model with BatchNorm and Dropout
model = keras.Sequential([
    # Block 1
    layers.Conv2D(32, (3,3), padding='same', input_shape=(28,28,1)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    # Block 2
    layers.Conv2D(64, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    # Block 3
    layers.Conv2D(128, (3,3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.3),

    # Fully connected layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')  # 10 output classes
])


# In[23]:


#  Compile the model
optimizer = keras.optimizers.Adam(learning_rate=0.0005)

model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# In[24]:


#  Setup callbacks for better training control
# Reduce learning rate when the model stops improving
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

# Stop training when validation loss doesn't improve
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


# In[25]:


# Train the model using augmented data
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=40,
    validation_data=(x_test, y_test),
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)


# In[26]:


train_acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
print("Final Training Accuracy:", train_acc[-1])
print("Final Validation Accuracy:", val_acc[-1])


# In[27]:


# Evaluate 
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n Test Accuracy: {test_acc:.4f}")


# In[28]:


# Plot accuracy and loss curves
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy Curve')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

