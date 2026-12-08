"""데이터 읽기와 전처리. 학습·평가·앱이 모두 이 파일의 전처리를 쓴다.

data/{train,val,test,test_wwmr}/{correct,incorrect}/*.jpg (224x224 얼굴 크롭)
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import CLASSES

SIZE = 224
MEAN = (0.485, 0.456, 0.406)  # ImageNet
STD = (0.229, 0.224, 0.225)


def preprocess():
    """공용 전처리: 평가와 앱에서 쓴다. 학습 데이터와 같은 224 얼굴 크롭을 넣어야 한다."""
    return transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(aug="basic"):
    """E3 실험용 증강 3단계. 코·입 부위를 가리는 증강(RandomErasing 등)은 라벨을 바꿀 수 있어 쓰지 않는다."""
    if aug == "none":
        return preprocess()
    ops = [
        transforms.RandomResizedCrop(SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    if aug == "strong":
        ops += [
            # 마스크 색·조명 다양화, 흐린 영상·흑백 CCTV 대비
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        ]
    elif aug != "basic":
        raise ValueError(f"unknown aug: {aug} (none, basic, strong)")
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def image_folder(root, split, transform):
    ds = datasets.ImageFolder(Path(root) / split, transform=transform)
    assert ds.classes == CLASSES, f"{split} classes {ds.classes} != {CLASSES}"
    return ds


def _limit(ds, n, seed=0):
    """빠른 동작 확인용: 무작위 n장만 쓴다."""
    if not n or n >= len(ds):
        return ds
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return Subset(ds, idx)


def make_loaders(root="data", aug="basic", batch_size=64, workers=2, limit=0):
    train = _limit(image_folder(root, "train", train_transform(aug)), limit)
    val = _limit(image_folder(root, "val", preprocess()), limit // 5 if limit else 0)
    pin = torch.cuda.is_available()
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin, drop_last=True),
        DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin),
    )


def to_tensor(pil_image):
    """앱용: 얼굴 크롭 PIL 이미지 한 장 → 모델 입력 (1, 3, 224, 224)."""
    return preprocess()(pil_image.convert("RGB")).unsqueeze(0)
