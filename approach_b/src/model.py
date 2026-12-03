import torch.nn as nn
from torchvision import models


def build_mobilenetv2(num_classes: int = 5, pretrained: bool = True, freeze_features: bool = False):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable: bool) -> None:
    for param in model.features.parameters():
        param.requires_grad = trainable