# %% [markdown]
# # PlantVillage AI: CNN training
# Trains a custom 3-block CNN on the PlantVillage dataset (KaggleHub download, ImageFolder loading),
# evaluates it, and exports `plant_model.pth`, `class_names.json` and `metrics.json` for the Streamlit app.
# Runtime: **Runtime > Change runtime type > GPU** in Google Colab.

# %%
import json, os, random, time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import kagglehub

# %% [markdown]
# ## 1. Configuration
# Everything tunable lives here. `EPOCHS` and `OUT_DIR` can be overridden with environment variables.

# %%
SEED, IMG_SIZE, BATCH_SIZE, LR = 42, 224, 32, 1e-3
EPOCHS = int(os.environ.get("EPOCHS", 15))
PATIENCE = 5                                    # early-stopping patience (epochs without val improvement)
OUT_DIR = Path(os.environ.get("OUT_DIR", "models"))
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet statistics
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("Device:", DEVICE)

# %% [markdown]
# ## 2. Download the dataset and locate the class folders
# The Kaggle archive nests the images in different folders depending on the version, so no path is hardcoded.
# We walk the download and pick the directory that holds the most image-containing sub-folders (one per class).

# %%
IMG_EXT = {".jpg", ".jpeg", ".png"}

def find_class_root(base) -> Path:
    best, best_n = None, 0
    for d, subdirs, _ in os.walk(base):
        d = Path(d)
        n = sum(1 for s in subdirs
                if any(f.suffix.lower() in IMG_EXT for f in (d / s).iterdir() if f.is_file()))
        if n > best_n:
            best, best_n = d, n
    if best is None:
        raise RuntimeError(f"No image class folders found under {base}")
    return best

download_path = kagglehub.dataset_download("emmarex/plantdisease")
DATA_ROOT = find_class_root(download_path)
print("Dataset root:", DATA_ROOT)

# %% [markdown]
# ## 3. Transforms, 70/15/15 split and data loaders
# Training images get random rotation and horizontal flips; validation and test images are only resized and normalised.
# The same file list is wrapped twice so each split gets its own transform.

# %%
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

base_ds = datasets.ImageFolder(DATA_ROOT)
class_names = base_ds.classes
NUM_CLASSES = len(class_names)
print(f"{len(base_ds)} images, {NUM_CLASSES} classes")

g = torch.Generator().manual_seed(SEED)
perm = torch.randperm(len(base_ds), generator=g).tolist()
n_train, n_val = int(0.70 * len(perm)), int(0.15 * len(perm))
splits = {"train": perm[:n_train], "val": perm[n_train:n_train + n_val], "test": perm[n_train + n_val:]}

train_ds = Subset(datasets.ImageFolder(DATA_ROOT, transform=train_tf), splits["train"])
val_ds = Subset(datasets.ImageFolder(DATA_ROOT, transform=eval_tf), splits["val"])
test_ds = Subset(datasets.ImageFolder(DATA_ROOT, transform=eval_tf), splits["test"])

loader_kw = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=DEVICE.type == "cuda")
train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
val_loader = DataLoader(val_ds, **loader_kw)
test_loader = DataLoader(test_ds, **loader_kw)
print({k: len(v) for k, v in splits.items()})

# %% [markdown]
# ## 4. Model
# Three Conv-ReLU-MaxPool blocks (32, 64, 128 filters), flatten, two fully connected layers with dropout, then the output layer.
# **Keep this class identical to the one in `app/predictor.py`**, otherwise the saved weights will not load.

# %%
class PlantCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.5):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))   # 224 -> 28
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(dropout / 2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = PlantCNN(NUM_CLASSES).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params:,}")

# %% [markdown]
# ## 5. Training loop
# Adam + CrossEntropyLoss. The best epoch by validation accuracy is kept, and training stops early if it stops improving.

# %%
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def run_epoch(loader, train: bool):
    model.train(train)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, 100 * correct / total

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val, best_state, bad_epochs = 0.0, None, 0

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tl, ta = run_epoch(train_loader, True)
    vl, va = run_epoch(val_loader, False)
    for k, v in zip(history, (tl, vl, ta, va)):
        history[k].append(v)
    print(f"Epoch {epoch:02d}/{EPOCHS} | train {tl:.4f} / {ta:.2f}% | val {vl:.4f} / {va:.2f}% | {time.time() - t0:.0f}s")
    if va > best_val:
        best_val, bad_epochs = va, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping.")
            break

model.load_state_dict(best_state)

# %% [markdown]
# ## 6. Evaluation
# Test accuracy, precision / recall / F1, confusion matrix, and an overfitting check.

# %%
model.eval()
y_true, y_pred = [], []
with torch.inference_mode():
    for x, y in test_loader:
        y_pred += model(x.to(DEVICE)).argmax(1).cpu().tolist()
        y_true += y.tolist()
y_true, y_pred = np.array(y_true), np.array(y_pred)

test_acc = 100 * (y_true == y_pred).mean()
p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
best_epoch = int(np.argmax(history["val_acc"]))
train_acc_best, val_acc_best = history["train_acc"][best_epoch], history["val_acc"][best_epoch]
gap = train_acc_best - val_acc_best

print(f"Train acc (best epoch, augmented): {train_acc_best:.2f}%")
print(f"Val acc: {val_acc_best:.2f}% | Test acc: {test_acc:.2f}%")
print(f"Weighted P/R/F1: {p_w:.4f} / {r_w:.4f} / {f_w:.4f}   Macro P/R/F1: {p_m:.4f} / {r_m:.4f} / {f_m:.4f}")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

val_loss_rise = history["val_loss"][-1] - min(history["val_loss"])
if gap > 10 or val_loss_rise > 0.3:
    verdict = "Overfitting detected: add augmentation, dropout or weight decay."
elif gap > 4:
    verdict = "Mild overfitting: acceptable, but more regularisation could help."
else:
    verdict = "No meaningful overfitting: train and validation accuracy are close."
print("Verdict:", verdict)

# %%
epochs_axis = range(1, len(history["train_loss"]) + 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(epochs_axis, history["train_loss"], label="Train"); ax[0].plot(epochs_axis, history["val_loss"], label="Validation")
ax[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy"); ax[0].legend()
ax[1].plot(epochs_axis, history["train_acc"], label="Train"); ax[1].plot(epochs_axis, history["val_acc"], label="Validation")
ax[1].set(title="Accuracy", xlabel="Epoch", ylabel="%"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=150); plt.show()

cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm, cmap="Greens")
ax.set(title="Confusion matrix (test set)", xlabel="Predicted class index", ylabel="True class index")
fig.colorbar(im); plt.tight_layout(); plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150); plt.show()

# %% [markdown]
# ## 7. Export for the Streamlit app
# `plant_model.pth` holds the weights, `class_names.json` the class-to-index mapping plus the preprocessing constants
# (so the app always uses the same size, mean and std as training), and `metrics.json` feeds the Model Info page.

# %%
torch.save(model.state_dict(), OUT_DIR / "plant_model.pth")
with open(OUT_DIR / "class_names.json", "w") as f:
    json.dump({"class_names": class_names, "class_to_idx": base_ds.class_to_idx,
               "image_size": IMG_SIZE, "mean": MEAN, "std": STD}, f, indent=2)

metrics = {
    "num_classes": NUM_CLASSES, "num_images": len(base_ds), "parameters": n_params,
    "epochs_run": len(history["train_loss"]), "best_epoch": best_epoch + 1, "batch_size": BATCH_SIZE,
    "train_accuracy": round(train_acc_best, 2), "val_accuracy": round(val_acc_best, 2), "test_accuracy": round(float(test_acc), 2),
    "precision_weighted": round(float(p_w), 4), "recall_weighted": round(float(r_w), 4), "f1_weighted": round(float(f_w), 4),
    "precision_macro": round(float(p_m), 4), "recall_macro": round(float(r_m), 4), "f1_macro": round(float(f_m), 4),
    "overfitting_gap": round(float(gap), 2), "verdict": verdict,
}
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Saved to", OUT_DIR.resolve())

# %%
# In Colab, download everything for the app's models/ folder.
try:
    import shutil
    from google.colab import files
    shutil.make_archive("models_export", "zip", OUT_DIR)
    files.download("models_export.zip")
except ImportError:
    pass
