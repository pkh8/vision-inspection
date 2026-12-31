# Vision Inspection

디스플레이 불량검사 업무에서 해왔던 C++/OpenCV 룰베이스 검사와
최근 공부한 PyTorch 딥러닝 분류를 하나의 C++ 프로그램에서 같이 돌려보려고 만든 프로젝트입니다.

기존에는 C++·MFC 중심으로 검사 프로그램을 개발했고,
여기서는 모델 학습은 Python(PyTorch)으로 하되 실제 검사 실행은 ONNX로 변환해 C++(OpenCV DNN / ONNX Runtime CUDA)에서 바로 돌아가도록 분리했습니다.

## 구조

```text
[오프라인 — Python / PyTorch]
  데이터 분할(누수 방지) → ResNet-18 학습 → test 평가 → ONNX export (.onnx + .json)
                                                               │
                                                               ▼
[검사 실행 — C++ / OpenCV / ONNX Runtime]
  이미지 1회 로딩(ImageLoader)
   ├─ Inspection (IInspector)      → OpenCV 룰베이스 검사, 결함 박스/ROI 추출
   └─ OnnxInspector / OrtInspector → ONNX 모델 분류, confidence / review 판정
          │
          ▼
  summary.csv (두 검사 결과 및 처리 시간 기록) / _result.jpg
```

모델 경로와 전처리 기준값(`imageSize`, `mean`, `std`, `confidenceThreshold`, `indexToLabel`)은 `data/config/inspection.local.ini`의 `[onnx]` 섹션으로 빼두었습니다.
출력 인덱스 매핑은 `0 → 1 (Defect_1)`, `1 → 3 (Defect_3)`, `2 → 4 (Defect_4)`, `3 → 6 (Normal)` 기준이며, 다른 `.onnx` 모델로 바꿀 때 C++ 재빌드 없이 INI만 수정해서 쓸 수 있습니다.

## 결과 요약

상세 실험 이력과 오답 목록은 [EXPERIMENTS.md](EXPERIMENTS.md)에 정리해 두었습니다.

| 항목 | 결과 |
| --- | --- |
| 모델 | ResNet-18 (`layer4` fine-tuning), `480×480`, 4클래스 (`1`, `3`, `4`, `6`) |
| `test.csv` 정확도 (Python / C++ ONNX) | **687 / 691 (99.42%)** (완전 동일) |
| PyTorch ↔ ONNX Runtime 오차 | `max_logit_diff = 1.91e-06`, `max_prob_diff = 4.9e-07` |
| PyTorch ↔ C++ OpenCV DNN 교차 비교 | 라벨 **`691 / 691 (100.0%)` 일치**, 신뢰도 평균 차이 `0.000554` (최대 `0.006179`) |
| 처리 시간 (`Debug`, OpenCV DNN CPU, `by_label/1` 55장) | CV `39.8 ms` / ONNX `167.5 ms` (`4.8 FPS`) |
| 처리 시간 (`Release`, OpenCV DNN CPU, `4,591`장) | CV **`1.59 ms`** / ONNX **`55.76 ms`** (`17.44 FPS`, 총 `319.94s`) |
| 처리 시간 (`Release`, ORT CUDA, RTX 5060 Ti, `4,591`장) | CV **`1.8 ms`** / ONNX **`8.7 ms`** (steady `~6.0 ms`, **`95.1 FPS`**, 총 `77.89s`) |

## 두 검사를 같이 돌린 이유 (비교 사례)

룰베이스만 쓰면 배경과 대비가 약한 스크래치가 이진화 단계에서 끊겨 놓치는 경우가 있고,
딥러닝만 쓰면 소수 클래스가 다수 클래스로 흡수되는 경우가 있었습니다.

| 사례 | OpenCV | ONNX | 내용 |
| --- | --- | --- | --- |
| 저대비 스크래치 (`44b691ec...`, `c3c32800...`) | `CV: 0` (누락) | `label=1` (`0.9961`, `0.9517`) | 고정 임계값(`78`)에서 선이 짧은 점으로 끊기며 면적·길이 필터에서 탈락. ONNX는 원본 텍스처를 그대로 보고 검출 |
| 소수 클래스 누락 (`a957d7c6...`) | `CV: 2` (검출) | `label=3` (`0.8471`, 누락) | ONNX가 라벨 `1`을 다수 클래스(`3`)로 오분류한 케이스를 OpenCV 쪽이 잡아냄 |

아래는 고정 임계값(`thresholdValue=78`)에서 저대비 스크래치가 끊긴 실제 사례입니다.

| 원본 | 이진화 결과 |
| :---: | :---: |
| ![저대비 스크래치 원본](docs/images/low_contrast_scratch_orig.jpg) | ![저대비 스크래치 이진화](docs/images/low_contrast_scratch_binary.jpg) |

## 진행하면서 고민하고 결정한 부분

- **라인(C++/ONNX)과 학습(Python/PyTorch) 분리**
  실제 검사 장비에서는 택타임과 안정성 때문에 라인 PC에서 학습을 돌리지 않습니다. 학습은 Python에서 끝내고, C++에는 `.onnx` 파일만 넘겨서 추론하도록 맞췄습니다.
- **ORT CUDA DLL은 빌드 트리가 아닌 배포 번들 단위로 분리**
  `/DELAYLOAD`와 `exeDir` 선로드를 적용해 로컬 `onnxruntime.dll` 충돌을 피했고, `cublas`/`cudart`/`cudnn*_9.dll`은 대상 PC 드라이버·CUDA 12 계열에 맞춰 별도 번들로 묶어 전달하도록 잡았습니다.
- **confidence 임계값 `0.82` 유지**
  `test.csv` 오답 중 자동 판정으로 놓친 2건(`0.8458`, `0.8781`)을 잡으려고 클래스 `3` 임계값을 `0.88`로 올리는 시뮬레이션을 해봤습니다. 그런데 `label_smoothing=0.05` 영향으로 클래스 `3` 확률이 `0.85~0.88`에 몰려 있어서 재검토율이 `3.66% → 76.98%`로 급증했고, 현 단계에서는 `0.82`를 유지하기로 했습니다.
- **현재 단일 스레드 유지**
  지금은 폴더 이미지를 순서대로 검증하는 콘솔 프로그램이고, 병목도 디스크 I/O가 아니라 CPU 추론 자체(`~165ms`)입니다. 무리하게 스레드를 쪼개기보다 단일 스레드로 단순하게 두고, 추후 카메라 Grab이나 UI가 붙는 구조에서는 FIFO 큐 기반 Producer–Consumer로 저장 I/O를 분리할 생각입니다.

## 폴더 구조

```text
cpp/
  include/         # IInspector, Inspection, OnnxInspector, OrtInspector, ConfigLoader 등 헤더
  src/             # OpenCV 검사, ONNX 추론(OpenCV DNN / ORT), 배치 실행 구현
  run_ort_cuda.ps1 # 로컬 개발 환경용 CUDA/PATH 주입 실행 스크립트
python/
  core/            # LabelMapper, ResNet-18 생성 및 전처리 공통 모듈
  training/        # 데이터셋 분할(split_dataset.py), 학습(train.py, trainer.py)
  inference/       # 추론·CSV 대조(predict.py), ONNX 변환/검증(export_onnx.py)
docs/images/       # README 비교용 샘플 이미지
data/config/       # 로컬 설정 파일(inspection.local.ini, Git 제외)
```

## 빌드 및 실행

### C++
```powershell
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release
./cpp/build/Release/VisionInspection.exe
```

`inspection.local.ini`가 없으면 기본 설정으로 자동 생성됩니다. ONNX 검사를 끄고 싶으면 `[onnx]` 아래 `onnxEnabled = 0`으로 두면 됩니다.

#### ONNX Runtime CUDA 단독 실행 시 (동일 폴더 배치)
- **요구사항:** Windows x64, Visual C++ Redistributable (x64), CUDA 12 지원 NVIDIA GPU 드라이버
- **필수 DLL:** `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, `cudart64_12.dll`, `cudnn*_9.dll` (`cudnn_graph64_9.dll` 포함)
- **버전 기준:** `onnxruntime.dll`과 `onnxruntime_providers_cuda.dll`은 동일 버전(1.32.0)을 맞추고, CUDA 12 / cuDNN 9 메이저 라인을 유지합니다.
- **폴백 및 개발자 실행:** GPU나 DLL이 없는 환경에서는 `data/config/inspection.local.ini`에서 백엔드를 `ort_cpu` 또는 OpenCV DNN으로 전환해 실행합니다. 개발 PC의 `vision_ai` 환경을 참조해 테스트할 때는 `cpp/run_ort_cuda.ps1`을 사용합니다.
- **주의:** `build/Release`를 클린/재빌드하면 수동 복사한 CUDA/cuDNN DLL이 지워질 수 있으므로, 검증된 배포 세트는 별도 번들 폴더나 압축 파일로 보관합니다.

### Python (`vision_ai` 환경)
```powershell
# test.csv 기준 평가 (기본: 라벨별 이미지 복사 안 함)
python python/inference/predict.py --only-matched

# 체크포인트 → ONNX 변환 및 PyTorch/ORT 오차 검증
python python/inference/export_onnx.py
```

## 진행 상황

- [x] Git 저장소 및 문서 정리
- [x] 데이터 분할 및 누수 방지 (`train` / `val` / `test` / `review`)
- [x] C++ OpenCV 기본 검사 구현 및 `IInspector` 인터페이스 분리
- [x] Python ResNet-18 학습·추론 파이프라인 구현
- [x] PyTorch → ONNX 변환 및 수치 정합성 검증
- [x] C++ OpenCV DNN 기반 ONNX 검사 통합 및 시간 비교 (`summary.csv`)
- [x] `Release` 빌드 속도 측정 및 C++ `summary.csv` ↔ `test.csv` 정합성 대조 (`report.md`)
- [x] `ONNX Runtime + CUDA` 백엔드(`OrtInspector`) 추가 및 CPU vs GPU 속도 비교 (**`17.4 → 95.1 FPS`**)
- [ ] `tests/` 단위 테스트 추가

## Dataset

Carinthia SEM Defect Dataset을 사용합니다.

- Source: https://zenodo.org/records/10696644
- 원본 데이터, 체크포인트, 로컬 설정, 결과 파일은 용량과 라이선스 문제로 Git 저장소에 포함하지 않습니다.