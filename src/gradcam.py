"""Grad-CAM: 모델이 이미지의 어디를 보고 판정했는지 열지도로 그린다.

사용법:
    # split에서 파일 이름에 MSFC가 들어간 이미지 6장
    python src/gradcam.py --weights weights/best.pt --split test_wwmr --match MSFC --n 6
    # 이미지 직접 지정
    python src/gradcam.py --weights weights/best.pt --images a.jpg b.jpg

결과는 results/gradcam_<split>_<match>.png (또는 --out)로 저장한다.
각 칸 위에 정답(파일 폴더), 예측, incorrect 확률을 적는다.
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import preprocess
from evaluate import load_weights
from model import CLASSES

ROOT = Path(__file__).resolve().parent.parent


def target_layer(model, name):
    """마지막 합성곱 블록. 공간 정보가 남아 있는 가장 깊은 층이다."""
    if name == "resnet50":
        return model.layer4
    return model.features[-1]  # mobilenet, efficientnet, small_cnn


def grad_cam(model, layer, x):
    """x: (1,3,H,W). 예측 클래스에 대한 CAM(0~1, HxW)과 확률을 반환한다."""
    store = {}

    def hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(hook)
    try:
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0].detach()
        pred = int(prob.argmax())
        model.zero_grad()
        logits[0, pred].backward()
    finally:
        h.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)    # 채널별 중요도
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().numpy(), pred, float(prob[1])


def pick_images(split, match, n, seed):
    files = sorted((ROOT / "data" / split).glob("*/*.jpg"))
    if match:
        files = [f for f in files if match in f.name]
    if not files:
        raise SystemExit(f"이미지 없음: data/{split} match={match}")
    random.Random(seed).shuffle(files)
    return files[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--match", default="", help="파일 이름에 포함될 문자열 (예: MSFC, aihub_)")
    ap.add_argument("--images", nargs="*", help="이미지를 직접 지정")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, ckpt = load_weights(args.weights)
    layer = target_layer(model, ckpt["model_name"])
    files = [Path(p) for p in args.images] if args.images else pick_images(args.split, args.match, args.n, args.seed)

    fig, axes = plt.subplots(2, len(files), figsize=(2.6 * len(files), 5.6), squeeze=False)
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        cam, pred, p_inc = grad_cam(model, layer, preprocess()(img).unsqueeze(0))
        shown = np.asarray(img.resize(cam.shape[::-1])) / 255.0
        truth = f.parent.name if f.parent.name in CLASSES else "?"
        color = "green" if truth == CLASSES[pred] else ("red" if truth != "?" else "black")

        axes[0, i].imshow(shown)
        axes[0, i].set_title(f"{f.stem[:22]}\ntrue={truth}", fontsize=7)
        axes[1, i].imshow(shown)
        axes[1, i].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, i].set_title(f"pred={CLASSES[pred]} p_inc={p_inc:.2f}", fontsize=8, color=color)
        for ax in axes[:, i]:
            ax.axis("off")

    fig.tight_layout()
    out = Path(args.out) if args.out else ROOT / "results" / f"gradcam_{args.split}_{args.match or 'all'}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
