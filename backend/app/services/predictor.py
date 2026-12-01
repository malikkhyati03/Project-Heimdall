"""Weight-optional Heimdall inference service."""
import logging
import time
from pathlib import Path
from typing import Any
import torch
from torch import Tensor
from app.models.multimodal_model import Heimdall

LOGGER = logging.getLogger(__name__)

class HeimdallPredictor:
    def __init__(self, checkpoint_path: str | Path | None = None, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = Heimdall(pretrained=False).to(self.device)
        if checkpoint_path and Path(checkpoint_path).is_file():
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            self.model.load_state_dict(state, strict=True)
            LOGGER.info("Loaded Heimdall checkpoint from %s", checkpoint_path)
        else:
            LOGGER.info("No Heimdall checkpoint supplied; using an initialized inference model")
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image_tensor: Tensor, clinical_tensor: Tensor) -> dict[str, Any]:
        started = time.perf_counter()
        probabilities = torch.softmax(self.model(image_tensor.to(self.device), clinical_tensor.to(self.device)), dim=1)[0]
        index = int(probabilities.argmax().item())
        return {"class_index": index, "label": ("Non-TB", "Active TB")[index], "confidence": float(probabilities[index]), "probabilities": {"Non-TB": float(probabilities[0]), "Active TB": float(probabilities[1])}, "inference_latency_ms": (time.perf_counter() - started) * 1000.0}
