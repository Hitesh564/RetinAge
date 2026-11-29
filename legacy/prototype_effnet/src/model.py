import torch
import torch.nn as nn
import timm


# =========================================
# 1. BUILD MODEL
# =========================================
def build_model(model_name="efficientnet_b0", pretrained=True):
    """
    Creates EfficientNet model for regression (age prediction)
    """

    # load pretrained model
    model = timm.create_model(model_name, pretrained=pretrained)

    # get number of features in final layer
    in_features = model.classifier.in_features

    # replace classifier for regression (output = 1)
    model.classifier = nn.Linear(in_features, 1)

    return model


# =========================================
# 2. OPTIONAL: FREEZE BACKBONE
# =========================================
def freeze_backbone(model):
    """
    Freeze all layers except final classifier
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    return model