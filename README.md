# PulmoScan — Pneumonia Detection from Chest X-Rays using CNN

A deep learning web application that detects **Pneumonia** from chest X-ray images using a Convolutional Neural Network (CNN) built with TensorFlow/Keras. The project includes a complete training pipeline (Google Colab notebook) and a Flask-based web app for real-time predictions.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-orange)
![Flask](https://img.shields.io/badge/Flask-Backend-black)

## 🩺 Overview

This project classifies chest X-ray images into two categories:
- **NORMAL**
- **PNEUMONIA**

The model is trained on the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle, using a custom CNN architecture with ReLU activations.

## 🧠 Model Architecture

The CNN follows the standard architecture:

```
Input Layer → [Conv2D → ReLU → MaxPooling] × 4 → Flatten → Dropout → Dense (ReLU) → Output (Sigmoid)
```

| Layer Type | Details |
|---|---|
| Input | 150x150 RGB images |
| Convolution + ReLU | 4 blocks (32 → 64 → 128 → 128 filters) |
| Pooling | Max Pooling (2x2) after each conv block |
| Fully Connected | Dense layer (512 units, ReLU) |
| Output | Dense layer (1 unit, Sigmoid) — binary classification |

**Techniques used to handle class imbalance and improve generalization:**
- Data augmentation (rotation, zoom, horizontal flip)
- `class_weight` balancing (dataset has more PNEUMONIA images than NORMAL)
- Dropout (0.5) to reduce overfitting
- Early stopping based on validation loss
- Custom prediction threshold tuning (0.6 instead of default 0.5)

## 📊 Results

| Metric | Score |
|---|---|
| Test Accuracy | ~89% |
| NORMAL Recall | 0.77 |
| PNEUMONIA Recall | 0.96 |
| Macro Avg F1-score | 0.88 |

## 📁 Project Structure

```
pneumonia-detection/
│
├── Pneumonia_Detection_CNN.ipynb   # Full training pipeline (Google Colab)
├── app.py                          # Flask backend
├── pneumonia_cnn_model.keras       # Trained model
├── requirements.txt                # Python dependencies
├── templates/
│   └── index.html                  # Frontend (HTML/CSS/JS)
└── README.md
```

## 🚀 Running the Web App Locally

1. **Clone the repository**
```bash
git clone https://github.com/<your-username>/pneumonia-detection.git
cd pneumonia-detection
```

2. **Create a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the app**
```bash
python app.py
```

5. Open your browser and go to:
```
http://127.0.0.1:5000
```

## 🖥️ Web App Features

- Drag-and-drop / click-to-upload X-ray image
- Real-time prediction with confidence score
- Built-in validation to flag non-X-ray images
- Session-based prediction history

## ⚠️ Known Limitations

- The model is trained **only** on chest X-rays. Other types of medical images (e.g., bone/limb X-rays) may be misclassified, as the model wasn't trained to recognize "non-chest" inputs.
- This project is for **educational/demonstration purposes only** and is **not a certified diagnostic tool**.

## 🛠️ Built With

- TensorFlow / Keras — Model training
- Flask — Backend API
- HTML/CSS/JavaScript — Frontend
- scikit-learn — Evaluation metrics (confusion matrix, classification report)

## 📌 Future Improvements

- Add a secondary "Chest X-ray vs Other" gatekeeper classifier
- Deploy on cloud (Render / HuggingFace Spaces)
- Multi-class classification (Viral vs Bacterial Pneumonia)

## 📄 License

This project is for educational purposes. Dataset credit: [Kaggle - Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
