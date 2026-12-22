# 🌿 PlantVillage AI

Upload a leaf photo and get the plant, disease, healthy/diseased status, confidence and top-3 predictions.
**Stack:** PyTorch CNN · FastAPI · React (Vite) · Tailwind CSS · Motion for React.

## Structure
```text
backend/    main.py (FastAPI API), predictor.py (model + inference)
frontend/   React + Tailwind + Motion app (Vite)
models/     plant_model.pth, class_names.json, metrics.json, graphs (from Colab training)
training/   plantvillage_cnn.ipynb, model_training.py
tests/      pytest tests and a real-image spot checker
```

## 1. Train (Google Colab)
Run `training/plantvillage_cnn.ipynb` on a GPU runtime and copy the exported files into `models/`.

## 2. Run in development (two terminals)
```bash
# Terminal 1: API, from the project root
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000

# Terminal 2: website
cd frontend
npm install
npm run dev          # opens http://localhost:5173
```
API docs: http://localhost:8000/docs

## 3. Run as one server (production style)
```bash
cd frontend && npm install && npm run build && cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 8000      # serves the site and the API on :8000
```

## 4. Tests
```bash
pip install pytest
pytest tests -v
```

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/predict` | multipart field `file` (JPG/PNG) → plant, disease, healthy, confidence, top 3 |
| GET | `/api/model-info` | metrics, parameters, class list |
| GET | `/api/model-assets/{name}` | training graph and confusion matrix |
| GET | `/api/health` | status |

## Deploy
Build the frontend, then host the repo on any Python host (Render, Railway, a VPS, Hugging Face Spaces with Docker) with start command
`uvicorn backend.main:app --host 0.0.0.0 --port $PORT`. Commit `models/plant_model.pth` (about 51 MB).
