"""
Backbone architectures for ENT image classification.
Supports MobileNetV3 (Small/Large), EfficientNet (B0/B1), ResNet (18/34/50), DenseNet-121, and ConvNeXt-Tiny.
"""
import re
from typing import Dict, Any, Tuple, List
import torch
import torch.nn as nn
import torchvision.models as models

# Canonical complexity table (params in millions, approx GFLOPs for 224x224/256x256 RGB input)
BACKBONE_SPECS: Dict[str, Dict[str, float]] = {
    # 4 Core ENT Classification Architectures (Ear & Nose)
    "ResNet-50": {"params_m": 25.6, "flops_g": 4.12},
    "Swin-T": {"params_m": 28.3, "flops_g": 4.50},
    "MobileNetV2": {"params_m": 3.5, "flops_g": 0.30},
    "DenseNet-121": {"params_m": 8.0, "flops_g": 2.88},
    # 3 ENT Segmentation Architectures (Throat - BAGLS, measured params & 2*GMACs)
    "U-Net lite": {"params_m": 1.96, "flops_g": 7.01},
    "U-Net ResNet-18": {"params_m": 14.33, "flops_g": 10.79},
    "LR-ASPP MobileNetV3": {"params_m": 3.22, "flops_g": 0.98},
    # Additional reference models
    "MobileNetV3-Small": {"params_m": 2.5, "flops_g": 0.06},
    "MobileNetV3-Large": {"params_m": 5.4, "flops_g": 0.22},
    "EfficientNet-B0": {"params_m": 5.3, "flops_g": 0.39},
    "EfficientNet-B1": {"params_m": 7.8, "flops_g": 0.70},
    "ResNet-18": {"params_m": 11.7, "flops_g": 1.82},
    "ResNet-34": {"params_m": 21.8, "flops_g": 3.67},
    "ConvNeXt-Tiny": {"params_m": 28.6, "flops_g": 4.46}
}

_BACKBONE_ALIASES: Dict[str, str] = {
    "resnet50": "ResNet-50",
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
    "swint": "Swin-T",
    "swintiny": "Swin-T",
    "mobilenetv2": "MobileNetV2",
    "densenet121": "DenseNet-121",
    "unetlite": "U-Net lite",
    "unetresnet18": "U-Net ResNet-18",
    "lrasppmobilenetv3": "LR-ASPP MobileNetV3",
    "mobilenetv3small": "MobileNetV3-Small",
    "mobilenetv3large": "MobileNetV3-Large",
    "efficientnetb0": "EfficientNet-B0",
    "efficientnetb1": "EfficientNet-B1",
    "convnexttiny": "ConvNeXt-Tiny",
}


def normalize_backbone_name(backbone_name: str) -> str:
    """Normalizes case, separators, and parenthetical organ suffixes to canonical keys."""
    if not backbone_name:
        return ""
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", str(backbone_name)).strip()
    if cleaned in BACKBONE_SPECS:
        return cleaned
    compact = re.sub(r"[^a-z0-9]", "", cleaned.lower())
    return _BACKBONE_ALIASES.get(compact, cleaned)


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

    elif name_clean in ("MobileNetV2", "MobileNet-V2"):
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif name_clean in ("Swin-T", "Swin_T", "Swin-Tiny"):
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=weights)
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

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
    """Returns default params_m and flops_g for canonical or alias backbone names."""
    canonical = normalize_backbone_name(backbone_name)
    return BACKBONE_SPECS.get(canonical, {"params_m": 10.0, "flops_g": 1.0})
