"""Backbone zoo + Grad-CAM target layers."""
import warnings, torch, torch.nn as nn
from torchvision import models as tvm
from . import NUM_CLASSES

ARCHS = ["tiny", "resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large"]


class Tiny(nn.Module):
    """Small CNN used for smoke tests and as the 'plain CNN' baseline."""
    def __init__(self, drop=0.3):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(96, NUM_CLASSES))

    def forward(self, x): return self.head(self.features(x))


def build(arch, pretrained=True, drop=0.3):
    if arch == "tiny":
        return Tiny(drop)
    W = {"resnet50": tvm.ResNet50_Weights, "densenet121": tvm.DenseNet121_Weights,
         "efficientnet_b0": tvm.EfficientNet_B0_Weights, "mobilenet_v3_large": tvm.MobileNet_V3_Large_Weights}[arch]
    try:
        m = getattr(tvm, arch)(weights=W.DEFAULT if pretrained else None)
    except Exception as e:
        warnings.warn(f"pretrained weights unavailable ({e}); using random init")
        m = getattr(tvm, arch)(weights=None)
    if arch == "resnet50":
        m.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(m.fc.in_features, NUM_CLASSES))
    elif arch == "densenet121":
        m.classifier = nn.Sequential(nn.Dropout(drop), nn.Linear(m.classifier.in_features, NUM_CLASSES))
    elif arch == "efficientnet_b0":
        m.classifier = nn.Sequential(nn.Dropout(drop), nn.Linear(1280, NUM_CLASSES))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    return m


def cam_layer(model, arch):
    return {"tiny": lambda: model.features[-1][0], "resnet50": lambda: model.layer4[-1],
            "densenet121": lambda: model.features, "efficientnet_b0": lambda: model.features[-1],
            "mobilenet_v3_large": lambda: model.features[-1]}[arch]()


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def save(model, arch, path, meta=None):
    torch.save({"arch": arch, "state": model.state_dict(), "meta": meta or {}}, path)


def load(path, dev=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(ck["arch"], pretrained=False)
    m.load_state_dict(ck["state"])
    return m.to(dev or device()).eval(), ck["arch"], ck.get("meta", {})
