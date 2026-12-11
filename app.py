"""마스크 착용 판별 데모 앱 (Gradio): 실시간 웹캠, 사진, 동영상.

    python app.py            → 브라우저에서 http://127.0.0.1:7860

처리 순서: 얼굴 검출 → square_crop → dataset.preprocess → 모델 (src/predictor.py)
softmax[1] = incorrect 확률, 0.5 이상이면 오착용·미착용.
"""
import sys
import threading
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import gradio as gr  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from face_detect import video_frames  # noqa: E402
from predictor import Predictor  # noqa: E402

NAMES = {"correct": "정상 착용", "incorrect": "오착용·미착용"}
ICONS = {"correct": "✅", "incorrect": "⚠️"}
HINTS = {"correct": "코와 입이 마스크로 잘 가려져 있습니다.",
         "incorrect": "코나 입이 드러나 있거나 마스크를 쓰지 않았습니다."}
COLORS = {"correct": (22, 163, 74), "incorrect": (220, 38, 38)}
HEX = {"correct": "#16a34a", "incorrect": "#dc2626"}

pred = Predictor(ROOT / "weights" / "best.pt")
lock = threading.Lock()   # 얼굴 검출기·모델을 여러 탭이 동시에 쓰지 않게 한다


def _font(size):
    for f in ("C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


for _f in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(_f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False


# ---------- 공통 ----------

def run(img):
    with lock:
        return pred(img.convert("RGB"))


def confidence(r):
    """판정한 쪽의 확률."""
    p = r.get("p_smooth", r["p_incorrect"])
    return p if r["label"] == "incorrect" else 1 - p


def annotate(img, results):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w = max(3, img.width // 200)
    font = _font(max(18, img.width // 36))
    for r in results:
        x0, y0, x1, y1 = r["box"]
        color = COLORS[r["label"]]
        d.rounded_rectangle((x0, y0, x1, y1), radius=w * 3, outline=color, width=w)
        text = f"{NAMES[r['label']]}  {confidence(r):.0%}"
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(6, th // 3)
        ty = max(0, y0 - th - 2 * pad - w)
        d.rounded_rectangle((x0, ty, x0 + tw + 2 * pad, ty + th + 2 * pad), radius=pad, fill=color)
        d.text((x0 + pad, ty + pad - tb[1]), text, fill="white", font=font)
    return img


def card(label, conf, title=None, detail=""):
    """판정 결과 카드 (HTML)."""
    return f"""
<div class="verdict {label}">
  <div class="verdict-icon">{ICONS[label]}</div>
  <div class="verdict-body">
    <div class="verdict-title">{title or NAMES[label]}</div>
    <div class="verdict-hint">{detail or HINTS[label]}</div>
    <div class="bar"><div class="bar-fill" style="width:{conf * 100:.0f}%"></div></div>
    <div class="verdict-conf">확신도 {conf:.1%}</div>
  </div>
</div>"""


def empty_card(text, icon="📷"):
    return f'<div class="verdict idle"><div class="verdict-icon">{icon}</div>' \
           f'<div class="verdict-body"><div class="verdict-hint">{text}</div></div></div>'


def face_cards(results):
    if len(results) == 1:
        r = results[0]
        return card(r["label"], confidence(r))
    return "".join(card(r["label"], confidence(r), title=f"얼굴 {i + 1} · {NAMES[r['label']]}")
                   for i, r in enumerate(results))


# ---------- 사진 ----------

def predict_photo(img):
    if img is None:
        return None, empty_card("사진을 올리면 바로 판정합니다."), []
    results = run(img)
    if not results:
        return img, empty_card("얼굴을 찾지 못했습니다. 얼굴이 정면으로 크게 나오게 다시 찍어 보세요.", "🔍"), []
    gallery = [(r["crop"], f"얼굴 {i + 1} · {NAMES[r['label']]} {confidence(r):.0%}") for i, r in enumerate(results)]
    return annotate(img, results), face_cards(results), gallery


# ---------- 동영상 ----------

def stat(value, label, cls=""):
    return f'<div class="stat {cls}"><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>'


def plot_video(times, probs):
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=110)
    th = pred.threshold
    ax.axhspan(th, 1.05, color=HEX["incorrect"], alpha=0.06, lw=0)
    ax.axhspan(-0.05, th, color=HEX["correct"], alpha=0.06, lw=0)
    ax.plot(times, probs, color="#94a3b8", lw=1.5, zorder=1)
    ax.scatter(times, probs, s=46, zorder=2, edgecolor="white", linewidth=1.2,
               c=[HEX["incorrect"] if p >= th else HEX["correct"] for p in probs])
    ax.axhline(th, color="#475569", ls="--", lw=1)
    ax.text(1.0, th, " 기준 0.5", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#475569")
    ax.text(1.0, 0.78, " 오착용·\n 미착용", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
            color=HEX["incorrect"], fontweight="bold")
    ax.text(1.0, 0.22, " 정상\n 착용", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
            color=HEX["correct"], fontweight="bold")
    ax.set(xlabel="시간 (초)", ylabel="오착용 확률", ylim=(-0.05, 1.05))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def predict_video(path, every, progress=gr.Progress()):
    if not path:
        return empty_card("동영상을 올리고 판정 버튼을 눌러 주세요.", "🎬"), "", None, []
    times, probs, shots, no_face = [], [], [], 0
    frames = list(video_frames(path, every))
    for sec, frame in progress.tqdm(frames, desc="프레임 판정 중"):
        results = run(frame)
        if not results:
            no_face += 1
            continue
        r = results[0]   # 가장 큰 얼굴
        times.append(sec)
        probs.append(r["p_incorrect"])
        shots.append((annotate(frame, [r]), f"{sec:.1f}초 · {NAMES[r['label']]}"))
    if not probs:
        return empty_card(f"얼굴이 나온 프레임이 없습니다 (확인한 프레임 {len(frames)}개).", "🔍"), "", None, []

    n_bad = sum(p >= pred.threshold for p in probs)
    n_ok = len(probs) - n_bad
    final = "incorrect" if n_bad >= n_ok else "correct"   # 동률이면 안전하게 오착용으로 본다
    share = max(n_bad, n_ok) / len(probs)
    verdict = card(final, share, title=f"최종 판정 · {NAMES[final]}",
                   detail=f"얼굴이 나온 프레임 {len(probs)}개의 다수결입니다.")
    stats = ('<div class="stats">'
             + stat(len(frames), "확인한 프레임")
             + stat(n_ok, "정상 착용", "correct")
             + stat(n_bad, "오착용·미착용", "incorrect")
             + stat(no_face, "얼굴 없음 (제외)")
             + "</div>")
    step = max(1, len(shots) // 12)
    return verdict, stats, plot_video(times, probs), shots[::step][:12]


# ---------- 실시간 웹캠 ----------

def predict_stream(frame, prev):
    """같은 얼굴(박스 중심이 가까움)의 확률을 최근 프레임과 평균 내서 깜빡임을 줄인다."""
    if frame is None:
        return None, empty_card("카메라를 켜면 실시간으로 판정합니다.", "🎥"), prev
    results = run(frame)
    cur = []
    for r in results:
        x0, y0, x1, y1 = r["box"]
        cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        p = r["p_incorrect"]
        near = [q for q in prev or [] if abs(q[0] - cx) + abs(q[1] - cy) < 0.5 * size]
        if near:
            p = 0.4 * p + 0.6 * near[0][2]
        r["p_smooth"] = p
        r["label"] = "incorrect" if p >= pred.threshold else "correct"
        cur.append((cx, cy, p))
    status = face_cards(results) if results else empty_card("얼굴이 보이지 않습니다. 카메라 정면을 봐 주세요.", "🔍")
    return annotate(frame, results), status, cur


# ---------- 화면 ----------

CSS = """
.gradio-container { max-width: none !important; }
.gradio-container .main.app { max-width: 1240px !important; width: 100% !important; margin: 0 auto !important;
  padding-left: 24px !important; padding-right: 24px !important; }
.flush, .flush .html-container, .flush .prose {
  padding: 0 !important; margin-left: 0 !important; margin-right: 0 !important; max-width: none !important;
}
#hero {
  background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #0ea5e9 100%);
  color: white; border-radius: 20px; padding: 28px 32px; margin-bottom: 8px;
  box-shadow: 0 10px 30px rgba(37, 99, 235, .25);
}
#hero h1 { color: white; font-size: 2rem; font-weight: 800; margin: 0 0 6px; letter-spacing: -0.02em; }
#hero p { color: rgba(255,255,255,.88); margin: 0; font-size: 1.02rem; }
#hero b { color: white; }
.verdict {
  display: flex; gap: 16px; align-items: center; padding: 18px 20px; border-radius: 16px;
  border: 1px solid; margin-bottom: 10px; transition: background .2s, border-color .2s;
}
.verdict.correct   { background: #f0fdf4; border-color: #86efac; }
.verdict.incorrect { background: #fef2f2; border-color: #fca5a5; }
.verdict.idle      { background: #f8fafc; border-color: #e2e8f0; }
.verdict-icon { font-size: 2.4rem; line-height: 1; }
.verdict-body { flex: 1; min-width: 0; }
.verdict-title { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.01em; }
.verdict.correct .verdict-title   { color: #15803d; }
.verdict.incorrect .verdict-title { color: #b91c1c; }
.verdict-hint { color: #475569; margin: 2px 0 10px; font-size: .95rem; }
.verdict.idle .verdict-hint { margin: 0; }
.bar { height: 10px; background: rgba(15,23,42,.08); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; transition: width .25s; }
.verdict.correct .bar-fill   { background: #16a34a; }
.verdict.incorrect .bar-fill { background: #dc2626; }
.verdict-conf { font-size: .85rem; color: #64748b; margin-top: 6px; font-variant-numeric: tabular-nums; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 4px 0 6px; }
.stat { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px; text-align: center; }
.stat-value { font-size: 1.7rem; font-weight: 800; color: #0f172a; font-variant-numeric: tabular-nums; }
.stat-label { font-size: .85rem; color: #64748b; }
.stat.correct .stat-value   { color: #16a34a; }
.stat.incorrect .stat-value { color: #dc2626; }
.tip { color: #64748b; font-size: .92rem; }
footer { display: none !important; }
"""

THEME = gr.themes.Soft(
    primary_hue="blue", neutral_hue="slate", radius_size="lg",
    font=["Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "system-ui", "sans-serif"],
)

HERO = """
<div id="hero">
  <h1>😷 마스크 착용 판별</h1>
  <p>얼굴을 찾아 마스크를 <b>제대로 썼는지</b>, 코스크·턱스크처럼 <b>잘못 썼거나 안 썼는지</b> 판별합니다.</p>
</div>"""

SCREEN_H = 460   # 입력·결과 화면 높이 (양옆으로 같은 높이)

HOW = """
**처리 순서**

1. **얼굴 검출**: MediaPipe BlazeFace로 얼굴 위치를 찾습니다.
2. **얼굴 자르기**: 학습 데이터와 같은 방식으로 얼굴을 정사각형으로 넓혀 224×224로 자릅니다.
3. **판정**: ImageNet 사전학습 MobileNetV3를 파인튜닝한 모델이 *오착용·미착용 확률*을 냅니다. 0.5 이상이면 오착용·미착용입니다.

**정상 착용**은 코와 입이 모두 가려진 경우이고, 코스크(코 아래), 턱스크(턱 아래), 한쪽 귀에만 건 경우, 미착용은 모두 **오착용·미착용**입니다.

**한계**: 모델은 주로 코 주변이 드러났는지를 보고 판정합니다. 마스크를 코끝에 걸친 경계 사례나, 학습에 없던 착용 방식(마스크를 접어 턱 위로 올림)은 틀릴 수 있습니다.
"""

with gr.Blocks(title="마스크 착용 판별", fill_width=True) as demo:
    gr.HTML(HERO, padding=False, elem_classes="flush")

    with gr.Tab("🎥 실시간 웹캠"):
        with gr.Row(equal_height=True):
            cam = gr.Image(sources=["webcam"], type="pil", streaming=True, label="카메라", height=SCREEN_H,
                           webcam_options=gr.WebcamOptions(mirror=True))
            cam_out = gr.Image(type="pil", label="판정 화면", height=SCREEN_H, interactive=False)
        cam_status = gr.HTML(empty_card("카메라를 켜면 실시간으로 판정합니다.", "🎥"), padding=False, elem_classes="flush")
        gr.Markdown("카메라 버튼을 누르고 브라우저의 카메라 권한을 **허용**해 주세요.", elem_classes="tip")
        cam_state = gr.State([])
        cam.stream(predict_stream, [cam, cam_state], [cam_out, cam_status, cam_state],
                   stream_every=0.1, time_limit=600, concurrency_limit=1, show_progress="hidden")

    with gr.Tab("🖼️ 사진"):
        with gr.Row(equal_height=True):
            photo = gr.Image(sources=["upload", "clipboard", "webcam"], type="pil", label="사진", height=SCREEN_H)
            photo_out = gr.Image(type="pil", label="판정 결과", height=SCREEN_H, interactive=False)
        photo_btn = gr.Button("판정하기", variant="primary", size="lg")
        photo_status = gr.HTML(empty_card("사진을 올리면 바로 판정합니다."), padding=False, elem_classes="flush")
        with gr.Accordion("모델에 들어간 얼굴 보기 (224×224)", open=False):
            photo_faces = gr.Gallery(show_label=False, columns=6, height=200)
        photo_btn.click(predict_photo, photo, [photo_out, photo_status, photo_faces])
        photo.upload(predict_photo, photo, [photo_out, photo_status, photo_faces])

    with gr.Tab("🎬 동영상"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                video = gr.Video(sources=["upload", "webcam"], label="동영상", height=360)
                every = gr.Slider(0.2, 2.0, value=1.0, step=0.1, label="프레임 간격 (초)",
                                  info="짧을수록 자세히 보지만 오래 걸립니다.")
                video_btn = gr.Button("판정하기", variant="primary", size="lg")
            with gr.Column(scale=1):
                video_status = gr.HTML(empty_card("동영상을 올리고 판정 버튼을 눌러 주세요.", "🎬"), padding=False, elem_classes="flush")
                video_stats = gr.HTML(padding=False, elem_classes="flush")
        video_plot = gr.Plot(label="프레임별 오착용 확률")
        video_frames_out = gr.Gallery(label="판정한 프레임 (일부)", columns=6, height=260)
        video_btn.click(predict_video, [video, every], [video_status, video_stats, video_plot, video_frames_out])

    with gr.Accordion("ℹ️ 어떻게 판정하나요?", open=False):
        gr.Markdown(HOW)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True, theme=THEME, css=CSS)
