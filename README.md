# 마스크 착용 판별

사진, 동영상, 웹캠 속 얼굴을 보고 마스크를 **제대로 썼는지(correct)**, **잘못 썼거나 안 썼는지(incorrect)** 판별하는 로컬 웹앱입니다.

2026 컴퓨터비전응용 9조 팀 프로젝트

## 결과

| 데이터 | 정확도 | F1 |
| --- | --- | --- |
| 검증 (학습에 없던 사람) | 99.5% | 0.995 |
| 외부 테스트 (WWMR-DB, 학습에 쓰지 않은 데이터셋) | 81.7% | 0.884 |

모델은 MobileNetV3-Small이고, 노트북 CPU에서 얼굴 검출부터 판정까지 한 장에 약 0.02초 걸립니다.

## 실행 방법

Python 3.10에서 확인했습니다.

```
pip install -r requirements.txt
python app.py
```

브라우저에서 http://127.0.0.1:7860 이 열립니다.

- **가중치 파일:** 최종 모델 `weights/best.pt`(MobileNetV3-Small + 강한 증강, 약 6MB)가 저장소에 들어 있어서 따로 받을 필요가 없습니다.
- **첫 실행:** 얼굴 검출 모델을 자동으로 내려받으므로 인터넷이 필요합니다. 그다음부터는 인터넷 없이 됩니다.

## 기능

| 탭 | 하는 일 |
| --- | --- |
| 실시간 웹캠 | 카메라 화면을 바로 판정합니다 |
| 사진 | 사진 속 얼굴마다 따로 판정합니다 |
| 동영상 | 일정 간격으로 프레임을 뽑아 판정하고, 시간별 그래프와 다수결 결과를 보여 줍니다 |

브라우저 없이 웹캠만 쓰려면 `python webcam.py`를 실행합니다.

## 동작 원리

```
입력 영상 → 얼굴 검출(MediaPipe) → 얼굴 자르기(224×224) → MobileNetV3 → 정상 / 오착용·미착용
```

모델은 오착용·미착용일 확률을 냅니다. 이 값이 0.5 이상이면 오착용·미착용으로 판정합니다.

## 데이터

| 데이터 | 용도 | 사용량 (correct / incorrect) | 라이선스 |
| --- | --- | --- | --- |
| [AI Hub 마스크 착용 한국인 안면 이미지](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=469) | 학습·검증 | 5,400 / 5,400 | AI Hub 이용 승인 필요 |
| [Mendeley Face Mask Wearing Image Dataset](https://data.mendeley.com/datasets/8pn3hg99t4/2) | 학습·검증 | 482 / 482 | CC BY 4.0 |
| [WWMR-DB](https://ieee-dataport.org/open-access/ways-wear-mask-or-respirator-wwmr-db) | 외부 테스트 | 152 / 1,070 | CC BY 4.0 |

같은 사람이 학습과 검증에 함께 들어가지 않게 나눴습니다. 이용 조건에 따라 이미지는 저장소에 올리지 않고, 학습한 가중치만 올립니다.

**출처 표기**

- 이 연구는 과학기술정보통신부와 한국지능정보사회진흥원의 지원으로 구축된 AI Hub 데이터 「마스크 착용 한국인 안면 이미지」를 활용했습니다. `weights/best.pt`는 이 데이터로 학습한 결과물입니다.
- Mendeley Face Mask Wearing Image Dataset과 WWMR-DB는 CC BY 4.0 조건에 따라 출처를 밝힙니다.
- 모델은 torchvision의 ImageNet 사전학습 MobileNetV3-Small(BSD-3-Clause)을 미세조정했습니다.

## 실험

**모델 비교:** 사전학습 모델을 쓰면 틀린 사진이 29장에서 6~9장으로 줄었습니다. 사전학습 모델끼리는 차이가 작아 가장 가벼운 MobileNetV3를 골랐습니다.

![모델별 오답 수](results/figures/e1_models.png)

**착용 유형별 정확도:** 외부 테스트에서 대부분 90%를 넘었지만, 코끝에 걸친 경우와 턱 위로 접은 경우를 자주 틀립니다.

![착용 유형별 정확도](results/figures/wwmr_subtypes.png)

자세한 내용은 [진행상황](docs/진행상황.md)에 있습니다.

## 한계

- 마스크가 코끝에 걸리거나 턱 위로 접힌 애매한 경우는 자주 틀립니다.
- 학습 사진이 대부분 한국인 정면 얼굴이라, 다른 환경에서는 정확도가 떨어집니다.

## 학습과 평가

학습은 Colab에서 [colab_train.ipynb](colab_train.ipynb)로 했습니다. 데이터를 받은 뒤 직접 하려면 다음 명령을 씁니다.

```
python src/prepare_data.py aihub        # mendeley, wwmr도 같은 방식
python src/train.py --model mobilenet_v3_small --aug strong
python src/evaluate.py --weights weights/best.pt --split val
python src/gradcam.py --split test_wwmr --match MRNN
```

`prepare_data.py mendeley`만 mediapipe 0.10.14가 필요합니다.

## 폴더 구조

```
app.py               데모 웹앱 (Gradio)
webcam.py            웹캠 전용 데모
colab_train.ipynb    Colab 학습 노트북
src/                 데이터 준비, 학습, 평가, 얼굴 검출 코드
results/             학습 기록, 평가 결과, 그래프
weights/best.pt      최종 모델 가중치
docs/                기획서, 진행 상황, 역할 분담, 발표 자료 초안
```
