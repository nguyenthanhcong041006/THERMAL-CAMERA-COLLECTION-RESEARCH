"""
Backbone architectures for ENT image classification.
Supports MobileNetV3 (Small/Large), EfficientNet (B0/B1), ResNet (18/34/50), DenseNet-121, and ConvNeXt-Tiny.
"""
from typing import Dict, Any, Tuple, List
import torch
import torch.nn as nn
import torchvision.models as models

# Canonical complexity table (params in millions, approx GFLOPs for 224x224 RGB input)
BACKBONE_SPECS: Dict[str, Dict[str, float]] = {
    "MobileNetV3-Small": {"params_m": 2.5, "flops_g": 0.06},
    "MobileNetV3-Large": {"params_m": 5.4, "flops_g": 0.22},
    "EfficientNet-B0": {"params_m": 5.3, "flops_g": 0.39},
    "EfficientNet-B1": {"params_m": 7.8, "flops_g": 0.70},
    "ResNet-18": {"params_m": 11.7, "flops_g": 1.82},
    "ResNet-34": {"params_m": 21.8, "flops_g": 3.67},
    "ResNet-50": {"params_m": 25.6, "flops_g": 4.12},
    "DenseNet-121": {"params_m": 8.0, "flops_g": 2.88},
    "ConvNeXt-Tiny": {"params_m": 28.6, "flops_g": 4.46}
}


def list_supported_models() -> List[str]:
    """Returns list of all supported backbone architecture names."""
    return list(BACKBONE_SPECS.keys())


def create_model(
    backbone_name: str,
    num_classes: int = 5,
    pretrained: bool = False
) -> nn.Module:
    """
    Constructs a classifier network with custom classification head for num_classes.
    """
    name_clean = backbone_name.strip()

    if name_clean == "MobileNetV3-Small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif name_clean == "MobileNetV3-Large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif name_clean == "EfficientNet-B0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif name_clean == "EfficientNet-B1":
        weights = models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b1(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif name_clean == "ResNet-18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name_clean == "ResNet-34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name_clean == "ResNet-50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name_clean == "DenseNet-121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)

    elif name_clean == "ConvNeXt-Tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(
            f"Unsupported backbone: '{backbone_name}'. Supported: {list_supported_models()}"
        )

    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def get_backbone_specs(backbone_name: str) -> Dict[str, float]:
    """Returns default params_m and flops_g."""
    return BACKBONE_SPECS.get(backbone_name, {"params_m": 10.0, "flops_g": 1.0})
