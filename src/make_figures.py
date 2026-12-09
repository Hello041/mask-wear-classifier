"""발표용 그래프를 results/의 평가 결과로 그려 results/figures/에 저장한다.

사용법:
    python src/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b3b3b3"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

SUBTYPE_KO = {
    "MRCW": "정상 착용", "MRNW": "미착용", "MRNC": "턱 아래", "MRHN": "한쪽 귀",
    "MRFH": "이마 위", "MRNN": "코 아래", "MRTN": "코끝 걸침", "MSFC": "턱 위로 접음",
}


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("saved", OUT / name)


def e1_models():
    """E1: 모델별 val 오답 수. 막대는 0에서 시작한다."""
    runs = [("small_cnn\n(사전학습 없음)", "small_cnn_val.json"),
            ("MobileNetV3", "mobilenet_v3_small_val.json"),
            ("EfficientNet-B0", "efficientnet_b0_val.json"),
            ("ResNet50", "resnet50_val.json")]
    names, wrong, f1 = [], [], []
    for label, f in runs:
        d = load(f)
        cm = d["confusion_matrix"]
        names.append(label)
        wrong.append(cm[0][1] + cm[1][0])
        f1.append(d["f1"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [GRAY] + [BLUE] * 3
    bars = ax.bar(names, wrong, color=colors, width=0.55)
    for b, w, f in zip(bars, wrong, f1):
        ax.text(b.get_x() + b.get_width() / 2, w + 0.6, f"{w}장\nF1 {f:.3f}",
                ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_ylabel("val 오답 수 (1,104장 중)")
    ax.set_ylim(0, max(wrong) * 1.35)
    ax.set_title("E1 모델 비교: 사전학습 효과", color=INK, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    finish(fig, "e1_models.png")


def e3_aug():
    """E3: 증강별 val 오답 수와 WWMR F1을 나란히 (축을 따로 둔 두 칸)."""
    runs = [("none", "mobilenet_v3_small_none_val.json", None),
            ("basic", "mobilenet_v3_small_val.json", "mobilenet_v3_small_test_wwmr.json"),
            ("strong", "mobilenet_v3_small_strong_val.json", "mobilenet_v3_small_strong_test_wwmr.json")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4))
    for i, (label, v, t) in enumerate(runs):
        cm = load(v)["confusion_matrix"]
        w = cm[0][1] + cm[1][0]
        c = BLUE if label == "strong" else GRAY
        a1.bar(label, w, color=c, width=0.55)
        a1.text(i, w + 0.2, f"{w}장", ha="center", va="bottom", color=INK)
        if t:
            f = load(t)["f1"]
            a2.bar(label, f, color=c, width=0.55)
            a2.text(i - 1, f + 0.01, f"{f:.3f}", ha="center", va="bottom", color=INK)
    a1.set_title("val 오답 수 (1,104장 중)", color=INK, loc="left", fontsize=11)
    a1.set_ylim(0, 13)
    a2.set_title("WWMR(외부) F1", color=INK, loc="left", fontsize=11)
    a2.set_ylim(0, 1.05)
    for a in (a1, a2):
        a.yaxis.grid(True, color="#e6e6e6")
        a.set_axisbelow(True)
    fig.suptitle("E3 증강 비교 (MobileNetV3)", color=INK, x=0.02, ha="left")
    finish(fig, "e3_augmentation.png")


def e2_gap():
    """E2: val과 WWMR의 지표 비교."""
    v = load("mobilenet_v3_small_strong_val.json")
    t = load("mobilenet_v3_small_strong_test_wwmr.json")
    keys = [("accuracy", "정확도"), ("f1", "F1"), ("recall_incorrect", "오착용 재현율"), ("recall_correct", "정상 재현율")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    xs = range(len(keys))
    wdt = 0.36
    for off, d, c, lab in [(-wdt / 2 - 0.01, v, BLUE, "val (AI Hub+Mendeley)"),
                           (wdt / 2 + 0.01, t, ORANGE, "WWMR (외부 테스트)")]:
        vals = [d[k] for k, _ in keys]
        ax.bar([x + off for x in xs], vals, width=wdt, color=c, label=lab)
        for x, val in zip(xs, vals):
            ax.text(x + off, val + 0.01, f"{val:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(list(xs), [k for _, k in keys])
    ax.set_ylim(0, 1.25)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    ax.set_title("E2 처음 보는 데이터에서의 성능 (최종 모델)", color=INK, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    finish(fig, "e2_val_vs_wwmr.png")


def wwmr_subtypes():
    """WWMR 착용 유형별 정확도. 약한 유형만 주황으로 강조한다."""
    d = load("mobilenet_v3_small_strong_test_wwmr.json")["by_subtype"]
    rows = sorted(((k.split(":")[2], v["accuracy"], v["n"]) for k, v in d.items()), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [f"{SUBTYPE_KO[c]} ({c})" for c, _, _ in rows]
    accs = [a * 100 for _, a, _ in rows]
    colors = [ORANGE if a < 60 else BLUE for a in accs]
    ax.barh(labels, accs, color=colors, height=0.6)
    for i, (a, (_, _, n)) in enumerate(zip(accs, rows)):
        ax.text(a + 1, i, f"{a:.0f}%  (n={n})", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 118)
    ax.set_xlabel("정확도 (%)")
    ax.set_title("WWMR 착용 유형별 정확도 (최종 모델)", color=INK, loc="left")
    ax.xaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    finish(fig, "wwmr_subtypes.png")


def curve():
    """최종 모델의 epoch별 train 정확도와 val F1. head 단계는 음영."""
    with open(RES / "mobilenet_v3_small_strong_history.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    head_end = max(int(r["epoch"]) for r in rows if r["stage"] == "head")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axvspan(-0.5, head_end + 0.5, color="#f2f2f2")
    ax.text(head_end / 2, 0.94, "분류층만\n학습", ha="center", fontsize=9, color=INK2)
    ax.text(head_end + 1.6, 0.92, "전체 파인튜닝 →", fontsize=9, color=INK2)
    for key, c, lab in [("train_acc", GRAY, "train 정확도"), ("val_f1", BLUE, "val F1")]:
        ys = [float(r[key]) for r in rows]
        ax.plot(ep, ys, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.set_xlim(-0.5, ep[-1] + 0.5)
    ax.set_xticks(range(0, ep[-1] + 1, 2))
    ax.set_ylim(0.8, 1.01)
    ax.set_xlabel("epoch")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("학습 곡선 (MobileNetV3, strong 증강)", color=INK, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    finish(fig, "learning_curve.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    e1_models()
    e2_gap()
    e3_aug()
    wwmr_subtypes()
    curve()
