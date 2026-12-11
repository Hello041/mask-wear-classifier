"""얼굴 검출 → 자르기 → 모델 판정을 한 번에 한다. 웹캠 데모와 앱이 같이 쓴다.

    from predictor import Predictor
    pred = Predictor()                       # weights/best.pt
    for r in pred(pil_image):                # 큰 얼굴부터
        r["box"], r["p_incorrect"], r["label"]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import to_tensor  # noqa: E402
from evaluate import load_weights  # noqa: E402
from face_detect import FaceCropper  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.5   # softmax[1] (incorrect 확률)이 이 값 이상이면 오착용·미착용


class Predictor:
    def __init__(self, weights=ROOT / "weights" / "best.pt", threshold=THRESHOLD, device="cpu"):
        self.model, self.ckpt = load_weights(weights, device)
        self.device = device
        self.threshold = threshold
        self.cropper = FaceCropper()

    @torch.no_grad()
    def __call__(self, img):
        faces = self.cropper.crop_faces(img)
        if not faces:
            return []
        x = torch.cat([to_tensor(crop) for crop, _ in faces]).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[:, 1].tolist()
        return [{"box": box[:4], "det_score": box[4], "crop": crop, "p_incorrect": p,
                 "label": "incorrect" if p >= self.threshold else "correct"}
                for (crop, box), p in zip(faces, probs)]
