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

### 처리 시간 (`Debug` 빌드, CPU 기준, `by_label/1`, 55장)

| 구간 | 평균 (ms) | 최소 (ms) | 최대 (ms) | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| **OpenCV 기본 검사 (`cv_ms`)** | `39.83` | `34.07` | `59.86` | `summary.csv` 기준 |
| **ONNX 전체 (`dl_ms`)** | `171.74` | `142.61` | `402.92` | 첫 장 워밍업 포함 |
| **ONNX 워밍업 제외** | `167.46` | `142.61` | `225.52` | Steady-state |
| **합산 추정 처리량** | **`207.29`** | - | - | **`4.82 FPS`** (`Release` 비교 기준선) |

### 처리 시간 (`Release` 빌드, CPU 기준, 전체 `4,591`장)
- **로그:** `results/batch/inspection.log` (`2026-12-29 21:01:34`)
- **처리 성공:** CV `4,591 / 4,591`, ONNX `4,591 / 4,591` (전체 소요 `319.94s`)
- **평균 처리 시간:** CV **`1.59 ms`** (`P95 2.04 ms`, `최대 9.93 ms`) / ONNX 워밍업 제외 **`55.76 ms`** (`P95 67.29 ms`, `최대 154.78 ms`)
- **합산 평균:** **`57.35 ms / 장`** → 추정 **`17.44 FPS`** (`Debug 4.82 FPS` 대비 ~3.6배 향상)
- **전체 `4,591`장 분포:** ONNX 재검토(`REVIEW`) **`165건`** (`3.59%`), `CV=0 & ONNX불량` **`15건`**, `CV>0 & ONNX정상` **`2건`**
- **C++ ONNX `test.csv` 정확도 (`results/batch/report.md`):** **`687 / 691 (99.42%)`** (오답 4건 모두 OpenCV는 결함 검출 성공)
- **Python ↔ C++ ONNX 1:1 교차 비교:** 라벨 **`691 / 691 (100.00%)` 일치**, 신뢰도 차이 평균 **`0.000554`** / 최대 **`0.006179`**

### 상호 보완 사례 (하이브리드 검사 근거)

| 사례 | 이미지 예시 | OpenCV 결과 | ONNX 결과 | 원인 / 시사점 |
| :--- | :--- | :---: | :---: | :--- |
| **ONNX 보완** (흐린 스크래치) | `44b691ec...`, `c3c32800...` | `CV: 0` (누락) | `label=1` (`0.9961`, `0.9517`) | 약한 명암의 대각선 스크래치가 고정 임계값(`thresholdValue=78`)에서 짧은 점으로 끊어지며 `minDefectArea=50`, `minDefectSideLength=10`, `scratchMinLength=18` 필터에서 탈락. ONNX는 원본 텍스처 문맥으로 검출 |
| **OpenCV 보완** (소수 클래스 누락) | `a957d7c6...` | `CV: 2` (검출) | `label=3` (`0.8471`, 누락) | ONNX가 소수 클래스(`1`)를 다수 클래스(`3`)로 오분류한 케이스를 OpenCV 결함 검출이 보완 |

> **향후 레거시 개선 아이디어:** 저대비 스크래치 대응이 필요할 경우, 고정 임계값(`78`) 대신 배경 차분(Gaussian Blur 차분) / adaptive threshold 또는 필터 전 방향성 morphological closing 적용 검토.

---

## 5. C++ 추론 백엔드 비교 (`OpenCV DNN CPU` vs `ONNX Runtime CUDA`, 2026-12-29)

- **하드웨어:** RTX 5060 Ti 16GB (Driver `621.47`), `vision_ai` 내부 CUDA 12 / cuDNN 9 DLL + `onnxruntime-win-x64-gpu 1.32.0`
- **구조:** 동일한 `IInspector` 인터페이스 아래 INI `onnxBackend` 스위치(`opencv_cpu` / `ort_cpu` / `ort_cuda`)만으로 교체 (`BatchInspectionRunner` 수정 없음)

| 백엔드 | CV 평균 | ONNX 평균 | 합산 평균 | 추정 FPS | `4,591`장 총 시간 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenCV DNN CPU (`Debug`, 55장) | `39.8 ms` | `167.5 ms` | `207.3 ms` | `4.8 FPS` | *(추정 ~16분)* |
| OpenCV DNN CPU (`Release`, 4,591장) | `1.59 ms` | `55.76 ms` | `57.35 ms` | `17.44 FPS` | `319.94 s` |
| **ORT CUDA (`Release`, 4,591장)** | **`1.8 ms`** | **`8.7 ms`** *(steady `~6.0 ms`)* | **`10.5 ms`** | **`95.1 FPS`** | **`77.89 s`** |

- **개선 폭:** OpenCV DNN `Release` CPU 대비 ONNX 평균 **6.4배 단축** (`55.76 → 8.7 ms`), 전체 처리량 **5.5배 향상** (`17.44 → 95.1 FPS`), `4,591`장 총 시간 **4.1배 단축** (`319.94s → 77.89s`).
- **결과 일관성:** `REVIEW 165건`, `CV=0 & ONNX불량 15건`, `CV>0 & ONNX정상 2건`으로 CPU 결과와 완전히 동일.
- **병목 관찰:** 연산 합계는 `4,591 × 10.5ms ≈ 48.2s`이고 실제 총 시간은 `77.89s`이므로, **약 `30s (38%)`가 파일 로딩/저장 I/O**. GPU 전환 이후부터는 Producer–Consumer 큐 기반 비동기 저장 분리가 실질적 효과를 내는 구간이 됨.



