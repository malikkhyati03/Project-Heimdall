import sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.models.multimodal_model import Heimdall
from app.services.predictor import HeimdallPredictor
from app.utils.preprocessing import format_clinical_features, preprocess_image

def test_model_output_shape_and_determinism() -> None:
    model = Heimdall().eval()
    first, second = model(torch.zeros(2, 3, 224, 224), torch.zeros(2, 5)), model(torch.zeros(2, 3, 224, 224), torch.zeros(2, 5))
    assert first.shape == (2, 2) and torch.allclose(first, second)
    assert torch.allclose(torch.softmax(first, dim=1).sum(dim=1), torch.ones(2))

def test_preprocessing_and_age_clamping() -> None:
    tensor = preprocess_image(Image.new("RGB", (32, 48), color="white"))
    assert tensor.shape == (1, 3, 224, 224) and tensor.dtype == torch.float32
    assert format_clinical_features(0, 0, 0, 0, 150)[0, 4].item() == 1.0

def test_weight_optional_predictor() -> None:
    result = HeimdallPredictor(device="cpu").predict(torch.zeros(1, 3, 224, 224), torch.zeros(1, 5))
    assert result["label"] in {"Non-TB", "Active TB"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
