"""분류 모델 생성. 모든 모델은 출력 2개(correct, incorrect)."""
import torch.nn as nn
from torchvision import models

# ImageFolder가 폴더 이름 알파벳 순으로 라벨을 붙이므로 이 순서와 같다.
CLASSES = ["correct", "incorrect"]
MODEL_NAMES = ["small_cnn", "mobilenet_v3_small", "efficientnet_b0", "resnet50"]


class SmallCNN(nn.Module):
    """기준선: 사전학습 없는 소형 CNN. 전이학습 효과를 비교하는 용도."""

    def __init__(self, num_classes=2):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, num_classes=2, pretrained=True):
    """이름으로 모델을 만들고 마지막 층을 num_classes 출력으로 바꾼다."""
    if name == "small_cnn":
        return SmallCNN(num_classes)

    weights = "DEFAULT" if pretrained else None  # ImageNet 사전학습 가중치
    if name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "resnet50":
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown model: {name} (choose from {MODEL_NAMES})")
    return m


def head_of(model):
    """분류층 모듈을 반환한다."""
    for attr in ("fc", "classifier", "head"):
        if hasattr(model, attr):
            return getattr(model, attr)
    raise ValueError("classifier head not found")


def set_backbone_trainable(model, trainable):
    """False: 분류층만 학습 (1단계). True: 전체 미세조정 (2단계)."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_of(model).parameters():
        p.requires_grad = True
