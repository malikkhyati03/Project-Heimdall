"""Active Heimdall multimodal binary classifier."""
import torch
from torch import Tensor, nn
from torchvision import models

class Heimdall(nn.Module):
    """Fuse DenseNet-121, EfficientNet-B0, and five clinical features."""
    def __init__(self, pretrained: bool = False, clinical_dropout_p: float = 0.30) -> None:
        super().__init__()
        self.clinical_dropout_p = clinical_dropout_p
        self.densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.densenet.classifier = nn.Identity()
        self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.efficientnet.classifier = nn.Identity()
        self.clinical_mlp = nn.Sequential(nn.Linear(5, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU())
        self.fusion_dropout = nn.Dropout(0.5)
        self.fusion_head = nn.Sequential(nn.Linear(2336, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 2))
        self.clinical_mlp.apply(self._initialize_linear)
        self.fusion_head.apply(self._initialize_linear)

    @staticmethod
    def _initialize_linear(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            (nn.init.xavier_uniform_ if module.out_features == 2 else lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"))(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, image_tensor: Tensor, clinical_tensor: Tensor) -> Tensor:
        image_features = torch.cat((self.densenet(image_tensor), self.efficientnet(image_tensor)), dim=1)
        clinical_features = self.clinical_mlp(clinical_tensor)
        if self.training and self.clinical_dropout_p > 0:
            keep_prob = 1.0 - self.clinical_dropout_p
            mask = (torch.rand(clinical_features.size(0), 1, device=clinical_features.device) < keep_prob).to(clinical_features.dtype)
            clinical_features = (clinical_features * mask) / keep_prob
        return self.fusion_head(self.fusion_dropout(torch.cat((image_features, clinical_features), dim=1)))
