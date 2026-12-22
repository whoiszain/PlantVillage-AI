"""Model loading, preprocessing and inference for PlantVillage AI."""
import io
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "plant_model.pth"
CLASSES_PATH = ROOT / "models" / "class_names.json"
METRICS_PATH = ROOT / "models" / "metrics.json"
MAX_BYTES = 10 * 1024 * 1024


class PlantCNN(nn.Module):
    """Must stay identical to the class in training/model_training.py."""

    def __init__(self, num_classes: int, dropout: float = 0.5):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(dropout / 2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def parse_class_name(raw: str) -> tuple[str, str, bool]:
    """Turn a folder name like 'Tomato__Tomato_YellowLeaf__Curl_Virus' into (plant, disease, is_healthy)."""
    parts = [p for p in re.split(r"_{2,}", raw) if p]
    if len(parts) == 1:                                   # e.g. 'Tomato_Early_blight'
        parts = raw.split("_", 1) if "_" in raw else [raw, "unknown"]
    plant, condition = parts[0], " ".join(parts[1:])
    if plant.lower().startswith("pepper") and condition.lower().startswith("bell "):
        plant, condition = plant + " bell", condition[5:]
    if condition.lower().startswith(plant.lower() + "_"):
        condition = condition[len(plant) + 1:]
    clean = lambda s: re.sub(r"\s+", " ", s.replace("_", " ")).strip()
    plant, condition = clean(plant), clean(condition)
    healthy = "healthy" in condition.lower()
    return plant, ("Healthy" if healthy else condition[:1].upper() + condition[1:]), healthy


def load_image(data: bytes) -> Image.Image:
    """Validate raw upload bytes and return an RGB image. Raises ValueError with a user-facing message."""
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("The image is larger than 10 MB. Upload a smaller file.")
    try:
        Image.open(io.BytesIO(data)).verify()             # detects truncated / corrupt files
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ValueError("This file could not be read as an image. Upload a valid JPG or PNG.") from None
    if min(img.size) < 32:
        raise ValueError("The image is too small. Upload one at least 32 x 32 pixels.")
    return img


class Predictor:
    def __init__(self):
        if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
            raise FileNotFoundError("Model files not found in the models/ folder.")
        meta = json.loads(CLASSES_PATH.read_text())
        self.class_names = meta["class_names"]
        self.device = torch.device("cpu")
        size = meta.get("image_size", 224)
        # Same preprocessing as the training evaluation transform.
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(meta.get("mean", [0.485, 0.456, 0.406]), meta.get("std", [0.229, 0.224, 0.225])),
        ])
        self.model = PlantCNN(len(self.class_names))
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.eval()
        self.metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, img: Image.Image, top_k: int = 3) -> dict:
        x = self.transform(img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(x), dim=1)[0]
        conf, idx = probs.topk(min(top_k, len(self.class_names)))
        top = []
        for c, i in zip(conf.tolist(), idx.tolist()):
            plant, disease, healthy = parse_class_name(self.class_names[i])
            top.append({"plant": plant, "disease": disease, "healthy": healthy, "confidence": 100 * c})
        return {**top[0], "top": top}
