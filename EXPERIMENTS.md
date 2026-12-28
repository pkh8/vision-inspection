# Experiment Log — Display Defect Classification (ResNet-18, 480×480, 4-Class)

- **Project Path:** `K:\Project\AIAgent\Vision_Project`
- **Last Updated:** 2026-12-24
- **Model / Input:** ResNet-18 (`layer4` fine-tuning), `480×480`, 4 classes (`1`, `3`, `4`, `6`)
- **Hardware / Env:** Windows 11, Conda `vision_ai`, RTX 5060 Ti 16GB (`cuda`), Ryzen 5 5600G, 40GB DDR4 (3200MHz, 3/4 slots asymmetric)
- **Active Baseline Candidate:** `exp_l4_sqrt_mcw6` (`20261224_225617`)

---

## 1. 실험 비교 요약 (Summary Table)

| Date | Run Name | Config Delta | Best Epoch | `best_score` | `val_acc` (Correct/Total) | `low_conf` | Recall (1 / 3 / 4 / 6) | Output / Metrics Path | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 2026-12-24 | `exp_l4_sampler` | Sampler 기반 학습 | - | - | - / 913 | - | - | *(metrics.json 확인 필요)* | Archived |
| 2026-12-24 | `exp_l4_sqrt` | Baseline (`p=0.5`, `mcw=4.0`) | - | - | - / 913 | - | - | *(metrics.json 확인 필요)* | Baseline |
| 2026-12-24 | `exp_l4_sqrt_mcw6` | `max_class_weight`: `4.0 → 6.0` | 21 (Early Stop, patience=8) | **0.9533** | **0.9956** (909/913) | 0.014 | `0.91 / 1.00 / 0.96 / 1.00` | `models/defect_resnet18_480_4cls_exp_l4_sqrt_mcw6.metrics.json` | **Candidate** |

---

## 2. 최신 실험 상세 (`exp_l4_sqrt_mcw6`)

### 학습 로그 요약
- **종료 조건:** `epoch=21`, `patience=8` 조기 종료
- **최고 성능:** `best_score=0.9533`, `best_acc=0.9956`
- **저신뢰 비율:** `low_conf=0.014`
- **메트릭 저장:** `K:\Project\AIAgent\Vision_Project\models\defect_resnet18_480_4cls_exp_l4_sqrt_mcw6.metrics.json`

### 추론 결과 (`20261224_225617`)
- **예측 로그 CSV:** `K:\Project\AIAgent\Vision_Project\results\inference_480_4cls\20261224_225617\predictions.csv`
- **요약 JSON:** `K:\Project\AIAgent\Vision_Project\results\inference_480_4cls\20261224_225617\summary.json`
- **전체 처리량:** `4,591`장 (CSV 대조 `913`장 + 미대조 `3,678`장)
- **CSV 일치율:** `909/913` (`0.9956`), 총 오답 **4건**

| Label | CSV Match (Val) | Val Accuracy | Saved Folder Total | Unverified Est. (미대조 추정) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 10 / 11 | 0.9091 | 62 | 51 |
| **3** | 799 / 800 | 0.9988 | 4,014 | 3,214 |
| **4** | 55 / 57 | 0.9649 | 289 | 232 |
| **6** | 45 / 45 | 1.0000 | 226 | 181 |
| **Total** | **909 / 913** | **0.9956** | **4,591** | **3,678** |

---

## 3. 승격(Promotion) 및 리스크 체크리스트

`exp_l4_sqrt_mcw6`를 공식 기준선으로 확정하기 전에 확인할 항목:

- [ ] **오답 4건 방향 확인 (`predictions.csv`):** 라벨 `1` 오답 1건, 라벨 `3` 오답 1건, 라벨 `4` 오답 2건이 `1→3`·`4→3` 누락인지, `3→1` 오탐인지 대조
- [ ] **고신뢰 오답(FP/FN) 비교:** 기존 `exp_l4_sqrt` 대비 `confidence >= 0.90` 오답 건수가 감소했는지 확인
- [ ] **미대조 샘플 검수:** 미대조 추정 라벨 `1` (51장), `4` (232장) 중 저신뢰(`confidence` 하위) 상위 20~30장 육안 검수 (`3328` 계열 아티팩트 과검출 여부)
- [ ] **임계값(HOLD) 검증:** `low_conf=0.014` 기준으로 기존 `0.75` 임계값 유지 여부 또는 클래스 `3` 전용 보수적 임계값 적용 여부 판단

---

## 4. 실험 설계 원칙 & 다음 액션

- **단일 변수 변경 원칙:** `class_weight_power`와 `max_class_weight`를 동시에 상향하면 오탐(`3→1`) 증가와 원인 분리 실패 리스크가 크므로, 한 번에 한 축만 조정해 비교한다.
- **디렉터리 정리:** `README.md`에는 현재 채택된 Best 모델 1~2줄 요약만 유지하고, 상세 실험 이력은 본 `EXPERIMENTS.md`에 누적한다. 구형 실험 체크포인트는 `models/archive/`로 분리 보관한다.
- **Next Step:**
  1. `exp_l4_sqrt` vs `exp_l4_sqrt_mcw6` 오답 리스트 대조 후 `README.md` 기준선 업데이트
  2. (필요 시) `exp_l4_sqrt_p06` 등 `class_weight_power` 단일 변경 실험 진행