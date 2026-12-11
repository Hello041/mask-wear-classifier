"""웹캠 실시간 마스크 착용 판정 데모.

    python webcam.py                 # 기본 카메라
    python webcam.py --camera 1      # 다른 카메라
    python webcam.py --no-smooth     # 프레임마다 그대로 판정 (흔들림 확인용)

q 또는 ESC로 종료. 화면은 거울처럼 좌우 반전해서 보여 준다.
판정이 프레임마다 깜빡이지 않도록, 같은 얼굴의 incorrect 확률을 최근 프레임과 평균 낸다.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predictor import Predictor  # noqa: E402

GREEN, RED, WHITE = (60, 200, 60), (40, 40, 230), (255, 255, 255)   # BGR


class Smoother:
    """얼굴 박스 중심이 가까우면 같은 얼굴로 보고 확률을 지수이동평균한다."""

    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.prev = []   # [(cx, cy, size, p)]

    def __call__(self, results):
        cur = []
        for r in results:
            x0, y0, x1, y1 = r["box"]
            cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
            p = r["p_incorrect"]
            near = [q for q in self.prev if abs(q[0] - cx) + abs(q[1] - cy) < 0.5 * size]
            if near:
                p = self.alpha * p + (1 - self.alpha) * near[0][3]
            r["p_smooth"] = p
            cur.append((cx, cy, size, p))
        self.prev = cur
        return results


def draw(frame, results, threshold):
    for r in results:
        x0, y0, x1, y1 = (int(v) for v in r["box"])
        p = r["p_smooth"]
        bad = p >= threshold
        color = RED if bad else GREEN
        text = f"{'INCORRECT' if bad else 'CORRECT'} {p if bad else 1 - p:.0%}"
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ty = max(y0, th + 12)
        cv2.rectangle(frame, (x0, ty - th - 12), (x0 + tw + 10, ty), color, -1)
        cv2.putText(frame, text, (x0 + 5, ty - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--no-smooth", action="store_true")
    args = ap.parse_args()

    pred = Predictor(args.weights)
    smooth = Smoother(alpha=1.0 if args.no_smooth else 0.4)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"카메라 {args.camera}번을 열 수 없습니다. --camera 1 처럼 다른 번호를 넣어 보세요.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win = "Mask wear check (q: quit)"
    fps, t_prev = 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = smooth(pred(rgb))
        draw(frame, results, pred.threshold)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        status = f"{fps:4.1f} FPS" + ("" if results else "  |  no face")
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
