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
HINTS = {"correct": "코와 입이 모두 가려져 있습니다",
         "incorrect": "코나 입이 드러났거나 마스크를 쓰지 않았습니다"}
COLORS = {"correct": (21, 128, 61), "incorrect": (220, 38, 38)}
HEX = {"correct": "#15803d", "incorrect": "#dc2626"}


def _svg(paths, size):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths}</svg>')


ICONS = {"correct": _svg('<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/>', 32),
         "incorrect": _svg('<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/>', 32)}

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


def card(label, conf, title=None, detail="", conf_label="확신도"):
    """판정 결과 카드 (HTML). 눈금은 왼쪽 끝이 정상, 오른쪽 끝이 오착용이고 가운데가 기준 0.5다."""
    pos = (conf if label == "incorrect" else 1 - conf) * 100
    return f"""
<div class="verdict {label}">
  <div class="verdict-icon">{ICONS[label]}</div>
  <div class="verdict-body">
    <div class="verdict-title">{title or NAMES[label]}</div>
    <div class="verdict-hint">{detail or HINTS[label]}</div>
  </div>
  <div class="scale">
    <div class="scale-track"><i class="scale-mid"></i><i class="scale-dot" style="left:{pos:.1f}%"></i></div>
    <div class="scale-labels"><span>정상</span><span>기준 0.5</span><span>오착용</span></div>
  </div>
  <div class="verdict-conf"><b>{conf:.0%}</b><span>{conf_label}</span></div>
</div>"""


def empty_card(text):
    return f'<div class="verdict idle">{text}</div>'


def face_cards(results):
    if len(results) == 1:
        r = results[0]
        return card(r["label"], confidence(r))
    return "".join(card(r["label"], confidence(r), title=f"얼굴 {i + 1} · {NAMES[r['label']]}")
                   for i, r in enumerate(results))


# ---------- 사진 ----------

def predict_photo(img):
    if img is None:
        return None, empty_card("사진을 올리면 바로 판정합니다"), []
    results = run(img)
    if not results:
        return img, empty_card("얼굴을 찾지 못했습니다. 얼굴이 정면으로 크게 나오게 다시 찍어 보세요."), []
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
    ax.plot(times, probs, color="#a3a3a3", lw=1.5, zorder=1)
    ax.scatter(times, probs, s=46, zorder=2, edgecolor="white", linewidth=1.2,
               c=[HEX["incorrect"] if p >= th else HEX["correct"] for p in probs])
    ax.axhline(th, color="#525252", ls="--", lw=1)
    ax.text(1.0, th, " 기준 0.5", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#525252")
    ax.text(1.0, 0.78, " 오착용·\n 미착용", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
            color=HEX["incorrect"])
    ax.text(1.0, 0.22, " 정상\n 착용", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
            color=HEX["correct"])
    ax.set_title("프레임별 오착용 확률", loc="left", fontsize=12, color="#171717")
    ax.set(xlabel="시간 (초)", ylabel="오착용 확률", ylim=(-0.05, 1.05))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d4d4d4")
    ax.tick_params(colors="#737373", labelcolor="#525252")
    ax.xaxis.label.set_color("#525252")
    ax.yaxis.label.set_color("#525252")
    ax.grid(axis="y", color="#171717", alpha=0.08)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def predict_video(path, every, progress=gr.Progress()):
    if not path:
        return empty_card("동영상을 올리고 판정 버튼을 눌러 주세요"), "", None, []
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
        return empty_card(f"얼굴이 나온 프레임이 없습니다 (확인한 프레임 {len(frames)}개)."), "", None, []

    n_bad = sum(p >= pred.threshold for p in probs)
    n_ok = len(probs) - n_bad
    final = "incorrect" if n_bad >= n_ok else "correct"   # 동률이면 안전하게 오착용으로 본다
    share = max(n_bad, n_ok) / len(probs)
    verdict = card(final, share, title=f"최종 판정 · {NAMES[final]}",
                   detail=f"얼굴이 나온 프레임 {len(probs)}개의 다수결", conf_label="프레임 비율")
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
        return None, empty_card("카메라를 켜면 실시간으로 판정합니다"), prev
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
    status = face_cards(results) if results else empty_card("얼굴이 보이지 않습니다. 카메라 정면을 봐 주세요.")
    return annotate(frame, results), status, cur


# ---------- 화면 ----------

CSS = """
:root { --ink: #171717; --ink-2: #525252; --ink-3: #737373; --line: rgba(23,23,23,.08);
  --accent: #0f766e; --ok: #15803d; --bad: #dc2626; --ease: cubic-bezier(.22,1,.36,1); }
.gradio-container { max-width: none !important; background: #fafafa !important; }
.gradio-container .main.app { max-width: 1280px !important; width: 100% !important; margin: 0 auto !important;
  padding: 24px !important; }
.flush, .flush .html-container, .flush .prose {
  padding: 0 !important; margin-left: 0 !important; margin-right: 0 !important; max-width: none !important;
}
#top { display: flex; align-items: center; gap: 12px; color: var(--ink); }
#top svg { stroke: var(--accent); flex: none; }
button[role="tab"].selected { color: var(--accent) !important; }
button[role="tab"].selected::after { background: var(--accent) !important; }
#top h1 { font-size: 24px; line-height: 32px; font-weight: 600; margin: 0; color: var(--ink); }
#top p { font-size: 15px; line-height: 24px; margin: 0; color: var(--ink-2); }
.verdict { display: flex; gap: 16px; align-items: center; min-height: 96px; padding: 16px 24px; margin-bottom: 8px;
  background: #fff; border: 1px solid var(--line); border-radius: 12px; box-sizing: border-box;
  transition: background-color .18s var(--ease), border-color .18s var(--ease); }
.verdict.correct   { --tone: var(--ok); background: #f3faf5; border-color: rgba(21,128,61,.24); }
.verdict.incorrect { --tone: var(--bad); background: #fef5f5; border-color: rgba(220,38,38,.24); }
.verdict.idle { color: var(--ink-2); font-size: 15px; }
.verdict-icon svg { stroke: var(--tone); }
.verdict-icon { display: flex; flex: none; }
.verdict-body { flex: 1; min-width: 0; }
.verdict-title { font-size: 28px; line-height: 36px; font-weight: 600; color: var(--tone); }
.verdict-hint { font-size: 15px; line-height: 24px; color: var(--ink-2); }
.scale { width: 280px; flex: none; }
.scale-track { position: relative; height: 4px; border-radius: 2px; background: rgba(23,23,23,.12); margin: 0 8px; }
.scale-mid { position: absolute; left: 50%; top: -6px; width: 1px; height: 16px; background: var(--ink-3); }
.scale-dot { position: absolute; top: -6px; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%;
  background: var(--tone); }
.scale-labels { display: grid; grid-template-columns: 1fr 1fr 1fr; margin-top: 12px; font-size: 13px; line-height: 16px;
  color: var(--ink-2); }
.scale-labels span:nth-child(2) { text-align: center; }
.scale-labels span:nth-child(3) { text-align: right; }
.verdict-conf { width: 88px; flex: none; text-align: right; }
.verdict-conf b { display: block; font-size: 28px; line-height: 32px; font-weight: 600; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.verdict-conf span { font-size: 13px; line-height: 16px; color: var(--ink-2); }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); background: #fff; border: 1px solid var(--line);
  border-radius: 12px; }
.stat { padding: 16px; border-left: 1px solid var(--line); }
.stat:first-child { border-left: 0; }
.stat-value { font-size: 28px; line-height: 32px; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.stat-label { font-size: 13px; line-height: 20px; color: var(--ink-2); }
.stat.correct .stat-value   { color: var(--ok); }
.stat.incorrect .stat-value { color: var(--bad); }
.narrow .verdict { flex-wrap: wrap; }
.narrow .scale { order: 4; width: 100%; }
.tip p { color: var(--ink-2) !important; font-size: 14px; }
@media (max-width: 800px) {
  .verdict { flex-wrap: wrap; padding: 16px; }
  .verdict-title { font-size: 24px; line-height: 32px; }
  .scale { order: 4; width: 100%; }
  .verdict-conf { width: auto; }
  .stats { grid-template-columns: 1fr 1fr; }
  .stat:nth-child(3) { border-left: 0; }
  .stat:nth-child(n+3) { border-top: 1px solid var(--line); }
}
footer { display: none !important; }
"""

THEME = gr.themes.Base(
    primary_hue="teal", neutral_hue="neutral", radius_size="md",
    font=["Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "system-ui", "sans-serif"],
).set(
    body_background_fill="#fafafa", block_shadow="none", block_border_color="rgba(23,23,23,.08)",
    block_label_background_fill="#ffffff", block_label_text_color="#525252", block_label_text_weight="400",
    color_accent="#0f766e", slider_color="#0f766e",
    button_primary_background_fill="#0f766e", button_primary_background_fill_hover="#115e59",
    button_primary_text_color="#ffffff", button_large_text_weight="500",
)

# 페이지가 열릴 때 실행한다.
# 1) 카드 색이 밝은 화면 기준이라 시스템이 다크 모드여도 밝은 화면으로 연다.
# 2) Gradio가 웹캠 버튼에 붙이는 기본 글자("녹음", "Click to Access Webcam")를 화면에 맞는 말로 바꾼다.
ON_LOAD = """() => {
  document.body.classList.remove('dark');
  const words = {'녹음': '시작', 'Record': '시작', '중지': '중지', 'Stop': '중지', 'Click to Access Webcam': '카메라 켜기'};
  const fix = () => {
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const w = words[walk.currentNode.nodeValue.trim()];
      if (w && w !== walk.currentNode.nodeValue.trim()) walk.currentNode.nodeValue = ' ' + w + ' ';
    }
  };
  new MutationObserver(fix).observe(document.body, {childList: true, subtree: true, characterData: true});
  fix();
}"""

HEADER = f"""
<div id="top">
  {_svg('<path d="M5 8.5c4-.5 5-2 7-2s3 1.5 7 2v5c0 3-4 5-7 5s-7-2-7-5z"/><path d="M8.5 11h7M8.5 14h7"/><path d="M5 9.5c-3-.5-3 4 0 4M19 9.5c3-.5 3 4 0 4"/>', 40)}
  <div><h1>마스크 착용 판별</h1><p>마스크가 코와 입을 제대로 덮었는지 확인합니다</p></div>
</div>"""

SCREEN_H = 480   # 입력·결과 화면 높이 (양옆으로 같은 높이)

HOW = """
**처리 순서**

1. **얼굴 검출**: MediaPipe BlazeFace로 얼굴 위치를 찾습니다.
2. **얼굴 자르기**: 학습 데이터와 같은 방식으로 얼굴을 정사각형으로 넓혀 224×224로 자릅니다.
3. **판정**: ImageNet 사전학습 MobileNetV3를 파인튜닝한 모델이 *오착용·미착용 확률*을 냅니다. 0.5 이상이면 오착용·미착용입니다.

**정상 착용**은 코와 입이 모두 가려진 경우이고, 코가 드러난 경우, 턱에 걸친 경우, 한쪽 귀에만 건 경우, 쓰지 않은 경우는 모두 **오착용·미착용**입니다.

**한계**: 모델은 주로 코 주변이 드러났는지를 보고 판정합니다. 마스크를 코끝에 걸친 경계 사례나, 학습에 없던 착용 방식(마스크를 접어 턱 위로 올림)은 틀릴 수 있습니다.
"""

with gr.Blocks(title="마스크 착용 판별", fill_width=True) as demo:
    gr.HTML(HEADER, padding=False, elem_classes="flush")

    with gr.Tab("실시간 웹캠"):
        with gr.Row(equal_height=True):
            cam = gr.Image(sources=["webcam"], type="pil", streaming=True, label="카메라", height=SCREEN_H, min_width=320,
                           webcam_options=gr.WebcamOptions(mirror=True))
            cam_out = gr.Image(type="pil", label="판정 화면", height=SCREEN_H, min_width=320, interactive=False,
                               buttons=["download", "fullscreen"])
        cam_status = gr.HTML(empty_card("카메라를 켜면 실시간으로 판정합니다"), padding=False, elem_classes="flush")
        gr.Markdown("**카메라 켜기**를 눌러 권한을 허용한 뒤 **시작**을 누르면 판정합니다.", elem_classes="tip")
        cam_state = gr.State([])
        cam.stream(predict_stream, [cam, cam_state], [cam_out, cam_status, cam_state],
                   stream_every=0.1, time_limit=600, concurrency_limit=1, show_progress="hidden")

    with gr.Tab("사진"):
        with gr.Row(equal_height=True):
            photo = gr.Image(sources=["upload", "clipboard", "webcam"], type="pil", label="사진", height=SCREEN_H, min_width=320)
            photo_out = gr.Image(type="pil", label="판정 결과", height=SCREEN_H, min_width=320, interactive=False,
                               buttons=["download", "fullscreen"])
        photo_btn = gr.Button("판정하기", variant="primary", size="lg")
        photo_status = gr.HTML(empty_card("사진을 올리면 바로 판정합니다"), padding=False, elem_classes="flush")
        with gr.Accordion("모델에 들어간 얼굴 보기 (224×224)", open=False):
            photo_faces = gr.Gallery(show_label=False, columns=6, height=200)
        photo_btn.click(predict_photo, photo, [photo_out, photo_status, photo_faces])
        photo.upload(predict_photo, photo, [photo_out, photo_status, photo_faces])

    with gr.Tab("동영상"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                video = gr.Video(sources=["upload", "webcam"], label="동영상", height=360)
                every = gr.Slider(0.2, 2.0, value=1.0, step=0.1, label="프레임 간격 (초)",
                                  info="짧을수록 자세히 보지만 오래 걸립니다.")
                video_btn = gr.Button("판정하기", variant="primary", size="lg")
            with gr.Column(scale=1):
                video_status = gr.HTML(empty_card("동영상을 올리고 판정 버튼을 눌러 주세요"), padding=False, elem_classes=["flush", "narrow"])
                video_stats = gr.HTML(padding=False, elem_classes="flush")
        video_plot = gr.Plot(label="프레임별 오착용 확률", show_label=False)
        video_frames_out = gr.Gallery(label="판정한 프레임 (일부)", show_label=False, columns=6, height=456)
        video_btn.click(predict_video, [video, every], [video_status, video_stats, video_plot, video_frames_out])

    with gr.Accordion("어떻게 판정하나요?", open=False):
        gr.Markdown(HOW)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True, theme=THEME, css=CSS, js=ON_LOAD)
