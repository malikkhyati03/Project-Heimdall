"""Image and clinical formatting for Heimdall inference."""
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

IMAGE_SIZE = 224
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)

def preprocess_image(image: Image.Image | bytes | np.ndarray) -> torch.Tensor:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, bytes):
        image = Image.open(BytesIO(image))
    rgb = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return torch.from_numpy((enhanced - MEAN) / STD).permute(2, 0, 1).unsqueeze(0).float()

def format_clinical_features(cough: float | bool, fever: float | bool, night_sweats: float | bool, weight_loss: float | bool, age: float) -> torch.Tensor:
    return torch.tensor([[float(bool(cough)), float(bool(fever)), float(bool(night_sweats)), float(bool(weight_loss)), min(float(age) / 100.0, 1.0)]], dtype=torch.float32)

def preprocess_from_bytes(file_bytes: bytes) -> torch.Tensor:
    return preprocess_image(file_bytes)
