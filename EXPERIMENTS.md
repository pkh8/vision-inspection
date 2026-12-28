# Experiment Log — Display Defect Classification (ResNet-18, 480×480, 4-Class)

- **Project Path:** `K:\Project\AIAgent\Vision_Project`
- **Last Updated:** 2026-12-28
- **Model / Input:** ResNet-18 (`layer4` fine-tuning), `480×480`, 4 classes (`1`, `3`, `4`, `6`)
- **Hardware / Env:** Windows 11, Conda `vision_ai`, RTX 5060 Ti 16GB (`cuda`), Ryzen 5 5600G, 40GB DDR4 (3200MHz, 3/4 slots asymmetric)
- **Active Baseline:** `defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.pth` (`20261228_212704`)

---

## 1. 실험 비교 요약 (Summary Table)

| Date | Run Name | Eval Set | Best Epoch | `best_score` | Accuracy (Correct/Total) | Recall (1 / 3 / 4 / 6) | Output / Metrics Path | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 2026-12-24 | `exp_l4_sampler` | `val` | - | - | - / 913 | - | `models/defect_resnet18_480_4cls_exp_l4_sampler.metrics.json` | Archived |
| 2026-12-24 | `exp_l4_sqrt` | `val` | - | - | - / 913 | - | `models/defect_resnet18_480_4cls_2_exp_l4_sqrt.metrics.json` | Archived |
| 2026-12-24 | `exp_l4_sqrt_mcw6` | `val` | 21 (Early Stop, patience=8) | 0.9533 | 0.9956 (909/913) | `0.91 / 1.00 / 0.96 / 1.00` | `models/defect_resnet18_480_4cls_exp_l4_sqrt_mcw6.metrics.json` | Superseded |
| 2026-12-28 | `4cls_2_exp_l4_sqrt_mcw6` | **`test`** | - | - | **0.9942** (687/691) | `0.875 / 0.998 / 0.956 / 1.000` | `results/inference_480_4cls/20261228_212704/summary.json` | **Baseline** |

---

## 2. 공식 기준선 상세 (`20261228_212704`, `test.csv`)

- **모델:** `models/defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.pth`
- **대조 CSV:** `data/sample/splits/test.csv` (`691`장, 미대조 `3,900`장 / 전체 `4,591`장)
- **임계값:** `confidence_threshold = 0.82` (자동 판정 `4,423`장 `96.34%`, 재검토 필요 `168`장 `3.66%`)
- **예측 로그 CSV:** `results/inference_480_4cls/20261228_212704/predictions.csv`
- **요약 JSON:** `results/inference_480_4cls/20261228_212704/summary.json`

| Label | Correct / Total (`test.csv`) | Accuracy |
| :---: | :---: | :---: |
| **1** | 7 / 8 | 0.8750 |
| **3** | 603 / 604 | 0.9983 |
| **4** | 43 / 45 | 0.9556 |
| **6** | 34 / 34 | 1.0000 |
| **Total** | **687 / 691** | **0.9942** |

### 오답 4건 상세

| Image | Actual → Pred | Confidence | Decision | Note |
| :--- | :---: | :---: | :---: | :--- |
| `a957d7c6b94a4575af8120fb89572f7a.jpg` | `1 → 3` | `0.8458` | 자동 판정 | 소수 클래스 누락 (FN) |
| `c298966a88024867964d6df232f3aeea.jpg` | `4 → 3` | `0.8781` | 자동 판정 | 소수 클래스 누락 (FN) |
| `c76e9b5c674f43cfb0f02361af01a33c.jpg` | `4 → 3` | `0.7479` | 재검토 필요 | 임계값(`0.82`)으로 방어됨 |
| `bd5a8b0ff3ce484fa963fed9dc95e593.jpg` | `3 → 1` | `0.4817` | 재검토 필요 | 임계값(`0.82`)으로 방어됨 |

### 임계값 시뮬레이션 (전체 `4,591`장, 클래스 `3`만 상향 / 나머지 `0.82`)

| Class 3 Threshold | Review Count | Review Ratio |
| :---: | :---: | :---: |
| `0.82` (현재) | 168 / 4,591 | 3.66% |
| `0.85` | 1,151 / 4,591 | 25.07% |
| `0.88` | 3,534 / 4,591 | 76.98% |
| `0.90` | 3,975 / 4,591 | 86.58% |

> **결론:** `label_smoothing=0.05` 영향으로 클래스 `3` confidence가 `0.85~0.88` 구간에 집중되어 있으므로, 임계값을 무작정 올리면 자동 판정률이 급감한다. 현 단계에서는 **`0.82` 유지**가 타당하다.

---

## 3. 다음 액션 (ONNX & C++ 연동)

- [x] Python `core` import 경로 통일 (`from python.core...`) 및 `save_by_label=False` 기본화
- [x] `.gitignore` 인코딩 복구 및 중복 규칙 정리
- [ ] 미대조 저신뢰(`conf < 0.82`) 소수 클래스(`1`: 5장, `4`: 4장, `6`: 2장) 육안 검수
- [x] `defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.pth` → **ONNX export** 및 PyTorch vs ONNX 출력 오차 검증
- [x] C++ `IInspector` 구현체(`OnnxInspector`, OpenCV DNN) 연결 및 처리 시간 비교

---

## 4. C++ OpenCV + ONNX 하이브리드 통합 검증 (2026-12-28)

### ONNX 변환 및 수치 정합성 검증
- **변환 스크립트:** `python/inference/export_onnx.py` (`opset=17`, 입력 `input`, 출력 `logits`)
- **산출물:** `models/defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.onnx` + `.json` 메타데이터
- **PyTorch vs ONNX Runtime (CPU):** `passed=True`, `max_logit_diff=1.91e-06`, `max_prob_diff=4.9e-07`
- **PyTorch vs C++ OpenCV DNN 교차 확인 (`a957d7c6b94a4575af8120fb89572f7a.jpg`):**
  - PyTorch: `label=3`, `conf=0.8458`
  - C++ OpenCV DNN: `label=3`, `conf=0.8471` (차이 `0.0013`)

### 처리 시간 (`Debug` 빌드, CPU 기준, `by_label/1`)
- **OpenCV 기본 검사 (`cv_ms`):** 약 `35~60 ms / 장`
- **ONNX DNN 추론 (`dl_ms`):** 첫 장 워밍업 `402.9 ms`, 이후 약 `145~200 ms / 장` (`Release` 빌드 재측정 예정)

### 상호 보완 사례 (하이브리드 검사 근거)

| 사례 | 이미지 예시 | OpenCV 결과 | ONNX 결과 | 원인 / 시사점 |
| :--- | :--- | :---: | :---: | :--- |
| **ONNX 보완** (흐린 스크래치) | `44b691ec...`, `c3c32800...` | `CV: 0` (누락) | `label=1` (`0.9961`, `0.9517`) | 약한 명암의 대각선 스크래치가 고정 임계값(`thresholdValue=78`)에서 짧은 점으로 끊어지며 `minDefectArea=50`, `minDefectSideLength=10`, `scratchMinLength=18` 필터에서 탈락. ONNX는 원본 텍스처 문맥으로 검출 |
| **OpenCV 보완** (소수 클래스 누락) | `a957d7c6...` | `CV: 2` (검출) | `label=3` (`0.8471`, 누락) | ONNX가 소수 클래스(`1`)를 다수 클래스(`3`)로 오분류한 케이스를 OpenCV 결함 검출이 보완 |

> **향후 레거시 개선 아이디어:** 저대비 스크래치 대응이 필요할 경우, 고정 임계값(`78`) 대신 배경 차분(Gaussian Blur 차분) / adaptive threshold 또는 필터 전 방향성 morphological closing 적용 검토.

