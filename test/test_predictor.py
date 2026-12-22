"""Automated tests. Run from the project root:  pytest tests -v"""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from predictor import MODEL_PATH, Predictor, load_image, parse_class_name  # noqa: E402


def png_bytes(size=(224, 224), color=(40, 160, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def test_parse_healthy():
    assert parse_class_name("Tomato_healthy") == ("Tomato", "Healthy", True)


def test_parse_disease():
    assert parse_class_name("Potato___Early_blight") == ("Potato", "Early blight", False)


def test_parse_pepper():
    assert parse_class_name("Pepper__bell___Bacterial_spot")[:2] == ("Pepper bell", "Bacterial spot")


def test_valid_image_loads_as_rgb():
    assert load_image(png_bytes()).mode == "RGB"


@pytest.mark.parametrize("bad", [b"", b"this is not an image", b"\x89PNG\r\n\x1a\n garbage"])
def test_invalid_files_are_rejected(bad):
    with pytest.raises(ValueError):
        load_image(bad)


def test_tiny_image_rejected():
    with pytest.raises(ValueError):
        load_image(png_bytes(size=(8, 8)))


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not found in models/")
def test_prediction_structure():
    result = Predictor().predict(load_image(png_bytes()))
    confs = [t["confidence"] for t in result["top"]]
    assert len(confs) == 3
    assert confs == sorted(confs, reverse=True)
    assert 0 <= confs[0] <= 100 and result["plant"] and result["disease"]
