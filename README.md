# 🌿 PlantVillage AI — Plant Disease Detection

**An AI-powered plant disease detection system built using Deep Learning and Computer Vision.**

PlantVillage AI allows users to upload an image of a plant leaf and automatically identify the plant, detect potential diseases, and determine whether the plant is healthy or diseased.

Powered by a custom-trained **PyTorch CNN model**, a **FastAPI backend**, and a modern **React frontend**, the application provides predictions, confidence scores, and the top 3 prediction results through an interactive web interface.

---

## ✨ Features

- **AI-Powered Disease Detection:** Identifies plant diseases using a trained Convolutional Neural Network (CNN).
- **Image-Based Classification:** Upload JPG or PNG images of plant leaves.
- **Plant Identification:** Predicts the plant category from the uploaded image.
- **Health Classification:** Determines whether the plant is healthy or diseased.
- **Confidence Score:** Displays the model's prediction confidence.
- **Top-3 Predictions:** Provides the three most likely classification results.
- **Interactive Web Interface:** Modern frontend built with React and Tailwind CSS.
- **REST API:** FastAPI backend for model inference and prediction services.
- **Model Information:** Provides access to model metrics, parameters, and training visualizations.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | Convolutional Neural Network (CNN) |
| Backend | FastAPI |
| Frontend | React.js, Vite |
| Styling | Tailwind CSS |
| Animations | Motion for React |
| Model Training | Google Colab |
| API Testing | Pytest |

---

## 📂 Project Structure

```text
PlantVillage-AI/
│
├── backend/
│   ├── main.py
│   └── predictor.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── models/
│   ├── plant_model.pth
│   ├── class_names.json
│   ├── metrics.json
│   └── graphs/
│
├── training/
│   ├── plantvillage_cnn.ipynb
│   └── model_training.py
│
├── tests/
│   └── pytest tests
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

Follow these instructions to run PlantVillage AI locally.

### 1. Clone the Repository

```bash
git clone https://github.com/whoiszain/PlantVillage-AI.git

cd PlantVillage-AI
```

### 2. Backend Setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn backend.main:app --reload --port 8000
```

Backend API:

```text
http://localhost:8000
```

API Documentation:

```text
http://localhost:8000/docs
```

### 3. Frontend Setup

Open another terminal:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

## 🧠 Model Training

The deep learning model is trained using the PyTorch framework.

Training is performed using Google Colab with GPU acceleration.

To train the model:

1. Open `training/plantvillage_cnn.ipynb` in Google Colab.
2. Enable GPU acceleration.
3. Execute the notebook cells.
4. Export the trained model and associated files.
5. Place the exported files inside the `models/` directory.

Required model files:

- `plant_model.pth` — Trained CNN model.
- `class_names.json` — Class labels.
- `metrics.json` — Model evaluation information.

---

## 🔌 API Endpoints

The backend exposes the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/predict` | Predicts plant disease from an uploaded image. |
| GET | `/api/model-info` | Returns model information and evaluation metrics. |
| GET | `/api/model-assets/{name}` | Provides training graphs and confusion matrix assets. |
| GET | `/api/health` | Checks API health status. |

### Prediction API

**Endpoint:**

```text
POST /api/predict
```

**Input:** JPG or PNG image uploaded through the `file` multipart field.

**Output includes:**
- Plant classification
- Disease prediction
- Healthy/diseased status
- Prediction confidence
- Top-3 predictions

---

## 🧪 Testing

Run the project tests using Pytest:

```bash
pip install pytest

pytest tests -v
```

---

## 🌐 Production Deployment

The application can be deployed using platforms such as:

- Render
- Railway
- Hugging Face Spaces (Docker)
- VPS hosting

For production-style execution, first build the React frontend:

```bash
cd frontend

npm install
npm run build

cd ..
```

Then start the FastAPI server:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

The backend serves both the API and the built frontend.

---

## 🎯 Project Objectives

This project demonstrates practical implementation of:

- Deep Learning and CNN-based image classification.
- Computer Vision applications in agriculture.
- Model training and inference using PyTorch.
- Building REST APIs using FastAPI.
- Integrating machine learning models with React applications.
- Developing an end-to-end AI-powered web application.

---

## 👨‍💻 Author

**Zain Ali**

AI & Machine Learning Student

Project: [PlantVillage-AI](https://github.com/whoiszain/PlantVillage-AI)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built with ❤️ using Deep Learning and AI.**
