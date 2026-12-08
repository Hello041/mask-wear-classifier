"""모델 학습.

사용법:
    python src/train.py --model mobilenet_v3_small
    python src/train.py --model resnet50 --aug strong --run resnet50_strong
    python src/train.py --model small_cnn --limit 300 --epochs 1   # 빠른 동작 확인

전이학습 모델은 2단계로 학습한다.
  1단계(--head-epochs): 사전학습 부분은 고정하고 분류층만 학습
  2단계: 전체 미세조정, 코사인 학습률 감소
small_cnn은 사전학습이 없으므로 처음부터 전체를 학습한다.

val F1이 가장 좋은 에폭을 weights/<run>.pt 로 저장한다 ({"model_name", "state_dict", ...}).
에폭마다 weights/<run>_last.pt 를 저장하므로, Colab 연결이 끊기면 --resume 으로 이어서 학습한다.
에폭별 기록은 results/<run>_history.csv 에 남는다.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataset import make_loaders
from evaluate import metrics
from model import MODEL_NAMES, build_model, head_of, set_backbone_trainable

ROOT = Path(__file__).resolve().parent.parent


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    """optimizer가 있으면 학습, 없으면 평가. (평균 loss, 지표 dict)를 돌려준다."""
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    total, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=scaler is not None):
                out = model(x)
                loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total += loss.item() * len(y)
            ys.append(y.cpu())
            ps.append(out.argmax(1).cpu())
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return total / len(y_true), metrics(y_true, y_pred)


def make_optimizer(model, stage, args):
    if stage == "head":
        return torch.optim.AdamW(head_of(model).parameters(), lr=args.head_lr, weight_decay=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenet_v3_small", choices=MODEL_NAMES)
    ap.add_argument("--run", help="저장 이름 (기본: --model 값)")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--aug", default="basic", choices=["none", "basic", "strong"])
    ap.add_argument("--epochs", type=int, default=20, help="전체 에폭 수 (1단계 포함)")
    ap.add_argument("--head-epochs", type=int, default=3, help="1단계: 분류층만 학습하는 에폭 수")
    ap.add_argument("--lr", type=float, help="전체 학습률 (기본: 사전학습 모델 1e-4, 처음부터 학습 1e-3)")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="분류층만 학습할 때 학습률")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=5, help="val F1이 이 에폭 동안 안 오르면 멈춘다")
    ap.add_argument("--no-pretrained", action="store_true", help="사전학습 없이 학습 (전이학습 효과 비교용)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="train을 n장만 사용 (동작 확인용)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="weights/<run>_last.pt 에서 이어서 학습")
    ap.add_argument("--weights-dir", default=str(ROOT / "weights"), help="Colab에서는 Drive 경로를 준다")
    args = ap.parse_args()
    run = args.run or args.model

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = torch.amp.GradScaler() if device == "cuda" else None
    train_loader, val_loader = make_loaders(args.data, args.aug, args.batch, args.workers, args.limit)
    print(f"{run}: device={device} train={len(train_loader.dataset)} val={len(val_loader.dataset)} aug={args.aug}")

    pretrained = not args.no_pretrained and args.model != "small_cnn"
    model = build_model(args.model, pretrained=pretrained).to(device)
    head_epochs = args.head_epochs if pretrained else 0
    if args.lr is None:
        args.lr = 1e-4 if pretrained else 1e-3

    wdir = Path(args.weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = wdir / f"{run}.pt", wdir / f"{run}_last.pt"
    hist_path = ROOT / "results" / f"{run}_history.csv"
    hist_path.parent.mkdir(exist_ok=True)

    start, best_f1, bad = 0, -1.0, 0
    stage = "head" if head_epochs else "full"
    set_backbone_trainable(model, stage == "full")
    optimizer = make_optimizer(model, stage, args)
    scheduler = None
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        start, best_f1, bad, stage = ck["epoch"] + 1, ck["best_f1"], ck["bad"], ck["stage"]
        set_backbone_trainable(model, stage == "full")
        optimizer = make_optimizer(model, stage, args)
        optimizer.load_state_dict(ck["optimizer"])
        print(f"resumed from epoch {start} (best val f1 {best_f1:.4f})")
    elif not args.resume and hist_path.exists():
        hist_path.unlink()

    for epoch in range(start, args.epochs):
        if stage == "head" and epoch >= head_epochs:
            stage = "full"
            set_backbone_trainable(model, True)
            optimizer = make_optimizer(model, stage, args)
        if stage == "full":
            # 미세조정 구간에서 학습률을 코사인으로 줄인다 (재개해도 같은 값이 되도록 매 에폭 계산)
            t = (epoch - head_epochs) / max(1, args.epochs - head_epochs)
            for g in optimizer.param_groups:
                g["lr"] = float(args.lr * 0.5 * (1 + np.cos(np.pi * t)))

        t0 = time.time()
        tr_loss, tr = run_epoch(model, train_loader, device, optimizer, scaler)
        va_loss, va = run_epoch(model, val_loader, device)
        row = {"epoch": epoch, "stage": stage, "lr": round(optimizer.param_groups[0]["lr"], 7),
               "train_loss": round(tr_loss, 4), "train_acc": round(tr["accuracy"], 4),
               "val_loss": round(va_loss, 4), "val_acc": round(va["accuracy"], 4), "val_f1": round(va["f1"], 4),
               "val_recall_incorrect": round(va["recall_incorrect"], 4), "sec": round(time.time() - t0, 1)}
        print(row, flush=True)
        with open(hist_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)

        if va["f1"] > best_f1:
            best_f1, bad = va["f1"], 0
            torch.save({"model_name": args.model, "state_dict": model.state_dict(), "epoch": epoch,
                        "val_f1": best_f1, "aug": args.aug, "pretrained": pretrained}, best_path)
        else:
            bad += 1
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best_f1": best_f1, "bad": bad, "stage": stage}, last_path)
        if bad >= args.patience and stage == "full":
            print(f"early stop: val f1 did not improve for {bad} epochs")
            break

    print(f"best val f1 {best_f1:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
