# Heimdall multimodal inference

Heimdall combines DenseNet-121 (1024 features), EfficientNet-B0 (1280 features), and a five-input clinical MLP (32 features). Their 2336-feature concatenation passes through a 256/64 fusion head and emits two logits: class 0 `Non-TB` and class 1 `Active TB`.

Images are decoded as RGB, resized to 224x224, enhanced with LAB luminance CLAHE, scaled to [0, 1], and ImageNet-normalized into `[1, 3, 224, 224]`. Clinical values are ordered as `[cough, fever, night_sweats, weight_loss, min(age / 100, 1)]` in `[1, 5]`.

`POST /api/predict/single` accepts `{"scan_id": "..."}` and returns `status`, `scan_id`, `prediction`, `class_index`, `confidence`, and `class_probabilities` for `Non-TB` and `Active TB`.

Run from the repository root:

```bash
pytest -v
python scripts/demo_inference.py
```

`HeimdallPredictor` accepts an optional checkpoint path and otherwise uses an initialized evaluation model. Trained `.pt` weights and clinical datasets are withheld pending academic publication.
