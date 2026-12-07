"""원본 데이터에서 얼굴을 잘라 학습/검증/테스트 폴더를 만든다.

사용법:
    python src/prepare_data.py aihub      # AI Hub 469 VS2 → data/train, data/val (주력)
    python src/prepare_data.py mendeley   # Mendeley → data/train, data/val (턱스크 등 보충)
    python src/prepare_data.py wwmr       # WWMR-DB → data/test_wwmr (외부 테스트)

출처마다 data/manifest_<출처>.csv 에 (split, class, subtype, person, file)을 남긴다.
파일명 앞에 출처를 붙여 출처끼리 덮어쓰지 않는다.
"""
import csv
import io
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SIZE = 224
SEED = 0

AIHUB_DIR = RAW / "aihub" / "01.데이터" / "2.Validation"
AIHUB_IMG_ZIP = AIHUB_DIR / "원천데이터" / "VS2.zip"
AIHUB_LBL_ZIP = AIHUB_DIR / "라벨링데이터_230524_add" / "VL1.zip"


# ---------- 공통 ----------

def square_crop(img, x0, y0, x1, y1, expand=1.0):
    """박스 중심 기준 정사각형으로 넓혀 자르고 SIZE로 줄인다. 이미지 밖은 검은색으로 채운다."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * expand / 2
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    return img.crop(box).resize((SIZE, SIZE), Image.BILINEAR)


def open_upright(data, max_side=1600):
    """JPEG를 줄여서 빠르게 열고 EXIF 회전을 반영한다. (이미지, 원본 대비 배율)을 돌려준다."""
    img = Image.open(io.BytesIO(data))
    w0 = img.size[0]
    img.draft("RGB", (max_side, max_side))
    scale = img.size[0] / w0
    return ImageOps.exif_transpose(img).convert("RGB"), scale


def save(rows, source):
    """rows: dict(split, class, subtype, person, file, img). 이미지를 저장하고 manifest를 쓴다."""
    for r in rows:
        path = DATA / r["split"] / r["class"] / r["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        r.pop("img").save(path, quality=95)
    with open(DATA / f"manifest_{source}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "subtype", "person", "file"])
        w.writeheader()
        w.writerows(rows)
    count = defaultdict(int)
    for r in rows:
        count[(r["split"], r["class"])] += 1
    print(source, dict(sorted(count.items())))


def zip_name(info):
    """한글 파일명이 cp949로 저장된 zip 항목 이름을 복원한다."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except UnicodeError:
        return info.filename


# ---------- AI Hub 469 (마스크 착용 한국인 안면 이미지) ----------
# VS2: 크라우드소싱 스마트폰 사진, 300명(2400~2699) x 54장.
# 파일명 {pid}_CRS_{번호}_{코드}: 03 정상 착용, 02 부분 착용(코스크), 01 미착용.
# 사람마다 정상 18장 전부, 부분 12장, 미착용 6장 → correct 5,400 / incorrect 5,400.

AIHUB_PICK = {"03": ("correct", "normal", 18), "02": ("incorrect", "partial", 12), "01": ("incorrect", "nomask", 6)}
AIHUB_VAL_PEOPLE = 30

_img_zip = _lbl_zip = _lbl_index = None


def _aihub_init():
    global _img_zip, _lbl_zip, _lbl_index
    _img_zip = zipfile.ZipFile(AIHUB_IMG_ZIP)
    _lbl_zip = zipfile.ZipFile(AIHUB_LBL_ZIP)
    _lbl_index = {}
    for i in _lbl_zip.infolist():
        n = zip_name(i)
        if n.startswith("FLD/") and n.endswith(".json"):
            _lbl_index[n.rsplit("/", 1)[1][:-5]] = i


def _aihub_crop(job):
    name, stem = job
    pts = [p for f in json.loads(_lbl_zip.read(_lbl_index[stem]))["figures"] for p in f["shape"]["coordinates"]]
    img, s = open_upright(_img_zip.read(name))
    xs = [p[0] * s for p in pts]
    ys = [p[1] * s for p in pts]
    brow, chin = min(ys), max(ys)
    h = chin - brow
    # 랜드마크는 눈썹~턱까지라 이마 쪽을 더 넓히고, 턱 아래로 내린 마스크가 들어오게 아래도 조금 넓힌다.
    return square_crop(img, min(xs), brow - 0.35 * h, max(xs), chin + 0.15 * h, expand=1.1)


def prepare_aihub():
    rng = random.Random(SEED)
    with zipfile.ZipFile(AIHUB_IMG_ZIP) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
    by_person = defaultdict(lambda: defaultdict(list))
    for n in names:
        m = re.match(r"(\d+)/\1_CRS_(\d+)_(0[123])\.jpg$", n, re.I)
        if m:
            by_person[m.group(1)][m.group(3)].append(n)
    people = sorted(by_person)
    rng.shuffle(people)
    val_people = set(people[:AIHUB_VAL_PEOPLE])

    jobs, meta = [], []
    for pid in sorted(by_person):
        for code, (cls, sub, k) in AIHUB_PICK.items():
            for n in rng.sample(sorted(by_person[pid][code]), k):
                stem = n.rsplit("/", 1)[1].rsplit(".", 1)[0]
                jobs.append((n, stem))
                meta.append({"split": "val" if pid in val_people else "train", "class": cls,
                             "subtype": sub, "person": f"aihub_{pid}", "file": f"aihub_{stem}.jpg"})
    print(f"aihub: {len(jobs)} images, {len(people)} people ({len(val_people)} val)", flush=True)
    rows = []
    with Pool(6, initializer=_aihub_init) as pool:
        for i, img in enumerate(pool.imap(_aihub_crop, jobs, chunksize=8)):
            rows.append({**meta[i], "img": img})
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    save(rows, "aihub")


# ---------- Mendeley (Face Mask Wearing Image Dataset, CC BY 4.0) ----------
# Correct/Incorrect/<마스크 종류>/<Child|Female|Male>/*.jpg, 사람이 적고 회전·흑백 증강본이 섞여 있다.
# 흑백본은 버리고, 얼굴이 안 잡히는 사진(회전본 대부분)도 버리고, 거의 같은 사진은 하나만 남긴다.
# 사람이 겹치지 않게 Male 폴더를 val로, Child·Female을 train으로 쓴다.

MENDELEY_SRC = RAW / "mendeley" / "NewFace Mask Dataset"
MENDELEY_QUOTA = {"train": 250, "val": 25}  # 클래스 x 마스크 종류(4)마다
MENDELEY_VAL_GROUP = "Male"


def is_gray(img):
    a = np.asarray(img.resize((32, 32)), dtype=np.int16)
    return np.abs(a[..., 0] - a[..., 1]).max() < 6 and np.abs(a[..., 1] - a[..., 2]).max() < 6


def dhash(img):
    a = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def prepare_mendeley():
    import mediapipe as mp

    rng = random.Random(SEED)
    det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6)
    rows = []
    for cls_dir in ("Correct", "Incorrect"):
        for type_dir in sorted(p.name for p in (MENDELEY_SRC / cls_dir).iterdir()):
            for split in ("train", "val"):
                groups = [MENDELEY_VAL_GROUP] if split == "val" else ["Child", "Female"]
                files = sorted(f for g in groups for f in (MENDELEY_SRC / cls_dir / type_dir / g).glob("*.jpg"))
                rng.shuffle(files)
                hashes, kept = [], 0
                for p in files:
                    if kept >= MENDELEY_QUOTA[split]:
                        break
                    img, _ = open_upright(p.read_bytes())
                    if is_gray(img):
                        continue
                    res = det.process(np.asarray(img)).detections
                    if not res:
                        continue
                    b = max(res, key=lambda d: d.location_data.relative_bounding_box.width).location_data.relative_bounding_box
                    W, H = img.size
                    x0, y0, w, h = b.xmin * W, b.ymin * H, b.width * W, b.height * H
                    if min(w, h) < 40:
                        continue
                    face = square_crop(img, x0, y0, x0 + w, y0 + h, expand=1.3)
                    hsh = dhash(face)
                    if hashes and (np.stack(hashes) != hsh).sum(1).min() <= 4:
                        continue
                    hashes.append(hsh)
                    kept += 1
                    group = p.parent.name
                    rows.append({"split": split, "class": cls_dir.lower(), "subtype": type_dir,
                                 "person": f"mendeley_{group}", "img": face,
                                 "file": f"mendeley_{cls_dir}_{type_dir}_{group}_{p.stem.replace(' ', '_')}.jpg"})
                print(f"  mendeley {cls_dir}/{type_dir}/{split}: {kept}", flush=True)
    save(balance_classes(rows, rng), "mendeley")


def balance_classes(rows, rng):
    """(split, subtype)마다 correct와 incorrect를 적은 쪽 수에 맞춘다.
    한 클래스에만 많으면 모델이 '이 데이터셋이면 그 클래스'로 외우기 때문이다."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["split"], r["subtype"])][r["class"]].append(r)
    out = []
    for g in groups.values():
        n = min(len(g["correct"]), len(g["incorrect"]))
        for cls_rows in g.values():
            out += rng.sample(cls_rows, n)
    return out


# ---------- WWMR-DB (Ways to Wear a Mask or Respirator, CC BY 4.0) ----------
# 42명의 셀카 1,222장, 착용 방식 8종. 저자 의도대로 외부 테스트셋으로만 쓴다.
# 얼굴 박스는 PascalVOC의 "Person" 객체이고, 좌표는 EXIF 회전을 반영한 뒤 기준이다.

WWMR_CLASS = {
    "MRCW": "correct",   # 정상 착용
    "MRNW": "incorrect",  # 미착용
    "MRNN": "incorrect",  # 코 아래
    "MRNC": "incorrect",  # 턱 아래
    "MRTN": "incorrect",  # 코끝에 걸침 (README에는 NRTN으로 잘못 적혀 있음)
    "MRFH": "incorrect",  # 이마에 올림
    "MRHN": "incorrect",  # 한쪽 귀에 걸침
    "MSFC": "incorrect",  # 턱 위로 접음
}


def prepare_wwmr():
    src = RAW / "wwmr"
    lbl = zipfile.ZipFile(src / "WWMR-DB - Labels.zip")
    boxes = {}
    for i in lbl.infolist():
        if i.filename.startswith("Labels/PascalVOC/") and i.filename.endswith(".xml"):
            t = ET.fromstring(lbl.read(i))
            for o in t.iter("object"):
                if o.findtext("name") == "Person":
                    bb = o.find("bndbox")
                    boxes[Path(i.filename).stem] = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
    rows, missing = [], 0
    for part in ("WWMR-DB - Part 1.zip", "WWMR-DB - Part 2.zip"):
        z = zipfile.ZipFile(src / part)
        for i in z.infolist():
            if i.is_dir():
                continue
            stem = Path(i.filename).stem
            code = stem.split("_")[1]
            if stem not in boxes or code not in WWMR_CLASS:
                missing += 1
                continue
            img, s = open_upright(z.read(i))
            x0, y0, x1, y1 = (v * s for v in boxes[stem])
            rows.append({"split": "test_wwmr", "class": WWMR_CLASS[code], "subtype": code,
                         "person": f"wwmr_{stem.split('_')[0]}", "img": square_crop(img, x0, y0, x1, y1),
                         "file": f"wwmr_{stem}.jpg"})
    print("wwmr skipped (no box or unknown code):", missing)
    save(rows, "wwmr")


if __name__ == "__main__":
    {"aihub": prepare_aihub, "mendeley": prepare_mendeley, "wwmr": prepare_wwmr}[sys.argv[1]]()
