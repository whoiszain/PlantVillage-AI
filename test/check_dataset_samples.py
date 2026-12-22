"""Spot-check the trained model on real dataset images.

Usage (from the project root):
  python tests/check_dataset_samples.py PATH_TO_DATASET --per-class 5
PATH_TO_DATASET is the downloaded PlantVillage folder (it may contain the class folders directly or nested).
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from predictor import Predictor, load_image, parse_class_name  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--per-class", type=int, default=5)
args = ap.parse_args()

predictor = Predictor()
root = Path(args.dataset)
if not (root / predictor.class_names[0]).is_dir():          # find the nested folder holding the classes
    found = next(root.rglob(predictor.class_names[0]), None)
    if found is None:
        sys.exit("Could not find the class folders under that path.")
    root = found.parent

correct = total = 0
mistakes = []
for cls in predictor.class_names:
    files = [f for f in (root / cls).glob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    expected = parse_class_name(cls)[:2]
    for f in random.sample(files, min(args.per_class, len(files))):
        res = predictor.predict(load_image(f.read_bytes()))
        total += 1
        if (res["plant"], res["disease"]) == expected:
            correct += 1
        else:
            mistakes.append(f"{f.name}: expected {expected[0]} / {expected[1]}, got {res['plant']} / {res['disease']} ({res['confidence']:.0f}%)")

print(f"Accuracy on {total} sampled images: {100 * correct / max(total, 1):.1f}%")
print("\n".join(mistakes[:15]) or "No mistakes.")
