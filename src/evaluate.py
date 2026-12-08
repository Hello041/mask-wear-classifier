"""학습된 모델 평가.

사용법:
    python src/evaluate.py --weights weights/best.pt --split val
    python src/evaluate.py --weights weights/best.pt --split test_wwmr
    python src/evaluate.py --weights weights/best.pt --split test --cpu-time

결과는 results/<가중치 이름>_<split>.json 과 혼동행렬 PNG로 저장한다.
manifest가 있는 split(val, test_wwmr)은 세부 유형(코스크, 턱 아래 등)별 정확도도 낸다.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import image_folder, preprocess
from model import CLASSES, build_model

ROOT = Path(__file__).resolve().parent.parent


def metrics(y_true, y_pred):
    """incorrect(1)를 양성으로 본 이진 분류 지표."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((2, 2), dtype=int)  # 행: 정답, 열: 예측
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((tp + tn) / cm.sum()),
        "f1": float(f1),
        "precision": float(precision),
        "recall_incorrect": float(recall),                      # 잘못된 착용을 놓치지 않는 비율
        "recall_correct": float(tn / (tn + fp) if tn + fp else 0.0),
        "confusion_matrix": cm.tolist(),
    }


def load_weights(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, loader, device):
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        probs.append(p.cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def subtype_table(files, y_true, y_pred, data_root):
    """manifest의 subtype(정상, 코스크, 턱 아래 ...)별 정확도."""
    sub = {}
    for m in Path(data_root).glob("manifest_*.csv"):
        with open(m, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sub[r["file"]] = f'{r["file"].split("_")[0]}:{r["class"]}:{r["subtype"]}'
    stats = defaultdict(lambda: [0, 0])
    for f, t, p in zip(files, y_true, y_pred):
        key = sub.get(Path(f).name)
        if key:
            stats[key][0] += int(t == p)
            stats[key][1] += 1
    return {k: {"accuracy": round(c / n, 4), "n": n} for k, (c, n) in sorted(stats.items())}


@torch.no_grad()
def cpu_ms_per_image(model, n=100):
    """노트북 CPU 기준 한 장 추론 시간(ms). 데모 조건과 같게 batch 1로 잰다."""
    model = model.cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    for _ in range(10):
        model(x)
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    return (time.perf_counter() - t) / n * 1000


def save_confusion_png(cm, title, path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", help="val, test, test_wwmr")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--threshold", type=float, default=0.5, help="incorrect 확률이 이 값 이상이면 incorrect")
    ap.add_argument("--cpu-time", action="store_true", help="CPU 추론 시간도 잰다 (노트북에서 실행)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_weights(args.weights, device)
    ds = image_folder(args.data, args.split, preprocess())
    loader = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=2)
    probs, y_true = predict(model, loader, device)
    y_pred = (probs >= args.threshold).astype(int)

    files = [p for p, _ in ds.samples]
    res = {"weights": args.weights, "model_name": ckpt["model_name"], "split": args.split,
           "n": len(ds), "threshold": args.threshold, **metrics(y_true, y_pred),
           "by_subtype": subtype_table(files, y_true, y_pred, args.data)}
    if args.cpu_time:
        res["cpu_ms_per_image"] = round(cpu_ms_per_image(model), 2)
    # 틀린 사진: 오류 분석과 PPT 예시용
    wrong = np.flatnonzero(y_pred != y_true)
    res["wrong"] = [{"file": Path(files[i]).name, "true": CLASSES[y_true[i]], "p_incorrect": round(float(probs[i]), 3)}
                    for i in wrong[np.argsort(-np.abs(probs[wrong] - 0.5))]][:100]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.weights).stem}_{args.split}"
    (out / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    save_confusion_png(res["confusion_matrix"], f"{ckpt['model_name']} / {args.split}", out / f"{stem}_cm.png")

    print(f"{stem}: n={res['n']} acc={res['accuracy']:.4f} f1={res['f1']:.4f} "
          f"recall(incorrect)={res['recall_incorrect']:.4f} recall(correct)={res['recall_correct']:.4f}")
    print("confusion [[TN FP] [FN TP]]:", res["confusion_matrix"])
    for k, v in res["by_subtype"].items():
        print(f"  {k:40s} acc={v['accuracy']:.3f} n={v['n']}")
    if "cpu_ms_per_image" in res:
        print(f"CPU {res['cpu_ms_per_image']} ms/image")


if __name__ == "__main__":
    main()
