"""Run a Heimdall inference demonstration."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.predictor import HeimdallPredictor

def main() -> None:
    predictor = HeimdallPredictor()
    image, clinical = torch.zeros(1, 3, 224, 224), torch.zeros(1, 5)
    result = predictor.predict(image, clinical)
    print(f"parameters: {sum(p.numel() for p in predictor.model.parameters()):,}")
    print(f"image shape: {tuple(image.shape)}; clinical shape: {tuple(clinical.shape)}")
    print(f"probabilities: {result['probabilities']}")
    print(f"predicted label: {result['label']}")
    print(f"inference time (ms): {result['inference_latency_ms']:.2f}")

if __name__ == "__main__":
    main()
