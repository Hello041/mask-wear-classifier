"""얼굴 검출 + 학습 데이터와 같은 방식의 얼굴 자르기. 앱과 직접 촬영 테스트셋 정리에 쓴다.

학습 데이터(대부분 AI Hub)의 크롭 범위와 비슷하게 맞춘다:
MediaPipe 얼굴 박스 → prepare_data.square_crop(expand=1.7) → 224x224.
(mediapipe 1.x에는 학습 때 쓴 mp.solutions가 없어서 Tasks API의 BlazeFace를 쓴다.)

앱에서:
    from face_detect import FaceCropper
    cropper = FaceCropper()
    faces = cropper.crop_faces(pil_image)      # [(224x224 PIL, (x0, y0, x1, y1, score)), ...] 큰 얼굴부터

촬영 영상 → 테스트셋 (1초 간격 프레임, 가장 큰 얼굴 하나):
    python src/face_detect.py video 촬영.mp4 --cls correct --person p1
    python src/face_detect.py video 턱스크.mp4 --cls incorrect --person p1 --tag chin
결과: data/test/<cls>/self_<person>_<tag>_<영상이름>_<초>.jpg, data/manifest_self.csv에 기록
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import square_crop  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "weights" / "blaze_face_short_range.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
EXPAND = 1.7      # AI Hub val 원본으로 맞춘 값. 1.3은 학습 크롭보다 좁아 정상 착용을 자주 틀린다
MIN_FACE = 40     # 이보다 작은 얼굴은 버린다 (prepare_mendeley와 같은 값)


def drop_overlaps(boxes, limit=0.25):
    """한 얼굴에 박스가 여러 개 잡히면 점수가 가장 높은 것만 남긴다."""
    kept = []
    for b in sorted(boxes, key=lambda b: b[4], reverse=True):
        for k in kept:
            w = min(b[2], k[2]) - max(b[0], k[0])
            h = min(b[3], k[3]) - max(b[1], k[1])
            smaller = min((x[2] - x[0]) * (x[3] - x[1]) for x in (b, k))
            if w > 0 and h > 0 and w * h > limit * smaller:
                break
        else:
            kept.append(b)
    return kept


class FaceCropper:
    def __init__(self, min_confidence=0.45, model_path=MODEL_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = Path(model_path)
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"얼굴 검출 모델 다운로드: {model_path}", flush=True)
            urllib.request.urlretrieve(MODEL_URL, model_path)
        self._mp = mp
        self._det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=min_confidence,
        ))

    def detect(self, img):
        """PIL RGB 이미지 → [(x0, y0, x1, y1, score), ...] 픽셀 좌표, 큰 얼굴부터."""
        arr = np.ascontiguousarray(np.asarray(img.convert("RGB")))
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=arr))
        boxes = []
        for d in res.detections:
            b = d.bounding_box
            if min(b.width, b.height) < MIN_FACE:
                continue
            boxes.append((b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height,
                          d.categories[0].score))
        return sorted(drop_overlaps(boxes), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    def crop_faces(self, img):
        """PIL 이미지 → [(224x224 얼굴 크롭, 박스), ...] 큰 얼굴부터. 모델 입력은 dataset.to_tensor(크롭)."""
        img = img.convert("RGB")
        return [(square_crop(img, *b[:4], expand=EXPAND), b) for b in self.detect(img)]

    def close(self):
        self._det.close()


def open_image(path):
    """사진 파일을 EXIF 회전을 반영해 연다 (휴대폰 사진은 회전 정보가 따로 있다)."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def video_frames(path, every=1.0):
    """동영상에서 every초 간격으로 (초, PIL 이미지)를 돌려준다."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"동영상을 열 수 없다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * every))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield i / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
    finally:
        cap.release()


def video_to_testset(args):
    out_dir = ROOT / "data" / "test" / args.cls
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "data" / "manifest_self.csv"
    new = not manifest.exists()
    cropper = FaceCropper()
    saved = skipped = 0
    with open(manifest, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["split", "class", "subtype", "person", "file"])
        for video in args.videos:
            video = Path(video)
            for sec, frame in video_frames(video, args.every):
                faces = cropper.crop_faces(frame)
                if not faces:
                    skipped += 1
                    continue
                name = f"self_{args.person}_{args.tag}_{video.stem}_{sec:06.1f}s.jpg".replace(" ", "_")
                faces[0][0].save(out_dir / name, quality=95)
                w.writerow(["test", args.cls, args.tag, f"self_{args.person}", name])
                saved += 1
    cropper.close()
    print(f"{args.cls}: {saved}장 저장 → {out_dir}  (얼굴 못 찾은 프레임 {skipped}개)")


def images_to_crops(args):
    """사진 여러 장의 얼굴을 잘라 확인용으로 저장한다."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cropper = FaceCropper()
    for p in args.images:
        faces = cropper.crop_faces(open_image(p))
        for k, (crop, box) in enumerate(faces):
            crop.save(out / f"{Path(p).stem}_{k}.jpg", quality=95)
        print(f"{p}: 얼굴 {len(faces)}개", [tuple(round(v, 2) for v in b) for _, b in faces])
    cropper.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("video", help="촬영 영상 → data/test 얼굴 크롭")
    v.add_argument("videos", nargs="+")
    v.add_argument("--cls", required=True, choices=["correct", "incorrect"])
    v.add_argument("--person", required=True, help="촬영한 사람 구분 (예: p1, p2)")
    v.add_argument("--tag", default="", help="착용 유형 (예: normal, nose, chin, nomask)")
    v.add_argument("--every", type=float, default=1.0, help="프레임 간격(초)")
    v.set_defaults(fn=video_to_testset)
    i = sub.add_parser("images", help="사진 얼굴 크롭 확인")
    i.add_argument("images", nargs="+")
    i.add_argument("--out", default=str(ROOT / "results" / "crops"))
    i.set_defaults(fn=images_to_crops)
    a = ap.parse_args()
    if a.cmd == "video" and not a.tag:
        a.tag = "normal" if a.cls == "correct" else "incorrect"
    a.fn(a)
