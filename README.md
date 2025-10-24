# 👗 Fashion MNIST Classification Project

This project uses deep learning models to classify images from the [Fashion MNIST dataset](https://github.com/zalandoresearch/fashion-mnist).  
The dataset consists of 70,000 grayscale images of 10 fashion categories (e.g., shoes, shirts, bags).

---

## 🧠 Project Overview
The goal of this project is to build and compare multiple neural network architectures to accurately classify fashion items into one of 10 categories.

---

## 🗂️ Repository Structure
```
📦 FASHION_MNIST_PROJECT
├── train_dense.py          # Model using Dense layers
├── train_cnn.py            # Model using Convolutional Neural Network
├── train_dropout.py        # Model using Dropout for regularization
├── evaluate_model.py       # Model evaluation script
├── predict_input.py        # Script for manual prediction from user input
├── requirements.txt        # Dependencies
└── README.md               # Project documentation
```

---

## 🚀 Features
- Compare different deep learning architectures:
  - Fully Connected (Dense) Network  
  - Convolutional Neural Network (CNN)  
  - Dropout-enhanced Network
- Model evaluation and accuracy comparison
- User input prediction through terminal
- Automatic visualization of training performance (loss and accuracy)

---

## 🧩 Dataset
**Fashion MNIST** is a dataset of Zalando’s article images:
- **Training set:** 60,000 images  
- **Test set:** 10,000 images  
- **Image size:** 28×28 grayscale  
- **Classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

---

## 🛠️ Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/YourUsername/FASHION_MNIST_PROJECT.git
   cd FASHION_MNIST_PROJECT
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate   # on Windows
   source venv/bin/activate  # on macOS/Linux
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️‍♂️ Training the Models
To train each model separately:
```bash
python train_dense.py
python train_cnn.py
python train_dropout.py
```

After training, models and metrics will be saved automatically in the project folder.

---

## 🧾 Evaluation
Evaluate trained models on the test set:
```bash
python evaluate_model.py
```

---

## 🔮 Prediction
Make a prediction from a single image input:
```bash
python predict_input.py
```
You will be prompted to enter the path to an image, and the model will output the predicted label.

---

## 📊 Results
| Model              | Test Accuracy | Notes                     |
|--------------------|----------------|----------------------------|
| Dense Network      | ~87%           | Simple fully connected     |
| CNN                | ~91%           | Best performing            |
| Dropout Network    | ~89%           | Reduced overfitting        |

*(Results may vary slightly depending on training parameters.)*

---

## 📈 Future Improvements
- Implement data augmentation  
- Add confusion matrix visualization  
- Deploy model with Streamlit or Flask web app  

---

## 🧑‍💻 Author
**Nesrin Gamal**  
📧 [Your Email Here]  
🔗 [GitHub Profile](https://github.com/YourUsername)

---

## 🪪 License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
