"""지정 폴더(원본 또는 ROI) 이미지를 추론해 라벨별 폴더로 분류하고 CSV와 대조한다."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys
from typing import Any

from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torchvision import models, transforms

# training 모듈과 core 패키지를 임포트할 수 있도록 sys.path에 경로 추가
CURRENT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = CURRENT_DIR.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from inference_config import InferenceConfig
from inference_result_writer import InferenceResultWriter
from core.labels import LABEL_TO_INDEX

# 추론 대상으로 수집할 지원 이미지 확장자 집합
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

# 파일명 끝의 _roi, _rois, _roi_0, _rois_1 같은 접미사를 제거하기 위한 정규식
ROI_SUFFIX_PATTERN = re.compile(
    r"_(?:rois|roi)(?:_\d+)?$",
    flags=re.IGNORECASE,
)

# 예측 로그 CSV에 기록할 컬럼 순서
PREDICTION_FIELDNAMES = [
    "run_id",
    "image_name",
    "image_path",
    "actual_class",
    "predicted_class",
    "confidence",
    "decision",
    "is_correct",
]


@dataclass(frozen=True)
class InferenceRunOptions:
    """추론 실행에 필요한 경로 및 동작 옵션."""

    # 추론할 이미지가 들어 있는 대상 폴더 (원본 폴더 또는 ROI 폴더)
    target_image_dir: Path
    # True면 CSV에 정답이 매칭되는 이미지만 추론, False면 폴더 내 전체 이미지 추론
    only_matched_in_csv: bool = True
    # True면 예측된 라벨별 하위 폴더(by_label/<라벨>/)에 이미지를 복사 저장
    save_by_label: bool = True


def create_inference_config() -> tuple[InferenceConfig, InferenceRunOptions]:
    """추론 기본 설정과 실행 옵션을 생성한다."""

    project_root = Path(__file__).resolve().parents[2]

    # 추론 대상 폴더 및 저장 옵션 설정
    # (원본 폴더로 돌릴 때는 project_root / "data" / "sample" / "images" 등으로 변경)
    run_options = InferenceRunOptions(
        target_image_dir=project_root / "data" / "sample" / "images",
        only_matched_in_csv=False,
        save_by_label=True,
    )

    # 모델 체크포인트, 정답 대조용 CSV, 결과 저장 폴더, 신뢰도 기준값 설정
    config = InferenceConfig(
        model_path=project_root / "models" / "defect_resnet18_480_4cls_exp_l4_sqrt_mcw6.pth",
        predict_csv=project_root / "data" / "sample" / "splits" / "val.csv",
        dataset_root=run_options.target_image_dir,
        result_dir=project_root / "results" / "inference_480_4cls",
        image_size=480,
        allowed_labels=set(LABEL_TO_INDEX.keys()),
        confidence_threshold=0.75,
        device=None,
    )

    return config, run_options


def normalize_to_source_stem(file_name_or_path: str) -> str:
    """파일명에서 _roi / _rois 접미사를 제거해 원본 stem을 반환한다."""

    stem = Path(file_name_or_path).stem
    return ROI_SUFFIX_PATTERN.sub("", stem).strip()


def create_device(config: InferenceConfig) -> torch.device:
    """실행 장치(CUDA 또는 CPU)를 반환한다."""

    if config.device is not None:
        return torch.device(config.device)

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_transform(image_size: int) -> transforms.Compose:
    """추론용 이미지 전처리 파이프라인을 생성한다."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def create_model(config: InferenceConfig, device: torch.device) -> nn.Module:
    """체크포인트를 검증한 뒤 추론용 ResNet18 모델을 반환한다."""

    if not config.model_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {config.model_path}")

    checkpoint = torch.load(
        config.model_path,
        map_location=device,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"올바르지 않은 체크포인트 형식입니다: {config.model_path}")

    # 체크포인트에 저장된 입력 크기 및 클래스 수가 현재 설정과 맞는지 검증
    ckpt_image_size = checkpoint.get("image_size")
    print("체크포인트 저장 image_size:", ckpt_image_size)
    if ckpt_image_size is not None and ckpt_image_size != config.image_size:
        raise ValueError(
            f"모델 크기 불일치: checkpoint={ckpt_image_size}, config={config.image_size}"
        )

    num_classes = len(config.label_map_reverse)
    ckpt_class_count = checkpoint.get("class_count")
    if ckpt_class_count is not None and ckpt_class_count != num_classes:
        raise ValueError(
            f"클래스 수 불일치: checkpoint={ckpt_class_count}, config={num_classes}"
        )

    # 최종 분류 헤드(fc)를 클래스 수에 맞게 교체하고 학습된 가중치 로드
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


def collect_target_images(target_image_dir: Path) -> list[Path]:
    """지정 폴더에서 추론 대상 이미지 목록을 정렬해 반환한다."""

    if not target_image_dir.exists():
        raise FileNotFoundError(f"대상 이미지 폴더가 없습니다: {target_image_dir}")

    image_paths = [
        file_path
        for file_path in target_image_dir.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(image_paths, key=lambda path: path.name.lower())


def _detect_csv_delimiter(csv_path: Path) -> str:
    """CSV 첫 줄을 기준으로 구분자(';' 또는 ',')를 판별한다."""

    with csv_path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
        first_line = csv_file.readline()
    return ";" if ";" in first_line else ","


def load_ground_truth_by_stem(
    predict_csv: Path,
    allowed_labels: set[int] | None,
) -> dict[str, int]:
    """CSV에서 정규화된 원본 stem 기준 정답 라벨 맵을 생성한다."""

    if not predict_csv.exists():
        raise FileNotFoundError(f"비교용 CSV 파일이 없습니다: {predict_csv}")

    delimiter = _detect_csv_delimiter(predict_csv)
    label_by_stem: dict[str, int] = {}

    with predict_csv.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=delimiter)
        for row in reader:
            raw_label = (row.get("label") or "").strip()
            if not raw_label:
                continue

            try:
                label = int(raw_label)
            except ValueError:
                continue

            if allowed_labels is not None and label not in allowed_labels:
                continue

            # ROI 파일명도 같은 원본 stem으로 매칭할 수 있도록 정규화해 저장
            raw_name = (row.get("file_name") or row.get("image_path") or "").strip()
            source_stem = normalize_to_source_stem(raw_name)
            if source_stem:
                label_by_stem[source_stem] = label

    return label_by_stem


def predict_image(
    model: nn.Module,
    image_path: Path,
    image_transform: transforms.Compose,
    device: torch.device,
    config: InferenceConfig,
) -> tuple[int, float]:
    """단일 이미지를 추론해 예측 라벨과 신뢰도를 반환한다."""

    with Image.open(image_path) as raw_image:
        image = raw_image.convert("RGB")

    # 배치 차원(1, C, H, W)을 추가한 뒤 softmax 확률에서 최대 신뢰도와 클래스 추출
    input_tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = probabilities[0].max(dim=0)
    predicted_class = config.label_map_reverse[int(predicted_index.item())]
    return predicted_class, float(confidence.item())


def save_image_to_label_folder(
    image_path: Path,
    by_label_root: Path,
    predicted_class: int,
    sample_index: int,
) -> Path:
    """예측된 라벨 폴더(`by_label/<라벨>/`)에 이미지를 복사한다."""

    label_dir = by_label_root / str(predicted_class)
    label_dir.mkdir(parents=True, exist_ok=True)

    # 동일 파일명이 이미 있으면 sample_index를 붙여 덮어쓰기 방지
    destination = label_dir / image_path.name
    if destination.exists():
        destination = label_dir / f"{image_path.stem}_{sample_index:05d}{image_path.suffix}"

    shutil.copy2(image_path, destination)
    return destination


def save_predictions_log(
    result_writer: InferenceResultWriter,
    records: list[dict[str, Any]],
) -> Path | None:
    """예측 로그 CSV를 저장한다."""

    if hasattr(result_writer, "save_predictions_csv"):
        return result_writer.save_predictions_csv(records)

    csv_path = result_writer.run_dir / "predictions.csv"
    with csv_path.open(mode="w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=PREDICTION_FIELDNAMES,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)
    return csv_path


def evaluate_prediction(
    image_path: Path,
    predicted_class: int,
    confidence: float,
    actual_class: int | None,
    result_writer: InferenceResultWriter,
    sample_index: int,
    stats: dict[str, Any],
) -> tuple[str, str, bool | None]:
    """단일 샘플의 정답 대조 및 통계를 갱신한다."""

    # CSV에 없는 이미지면 정확도 집계에서 제외하고 '미대조'로 표시
    if actual_class is None:
        stats["unmatched"] += 1
        return "없음", "미대조", None

    is_correct = predicted_class == actual_class
    stats["total"] += 1
    stats["class_total"][actual_class] += 1

    if is_correct:
        stats["correct"] += 1
        stats["class_correct"][actual_class] += 1
        status_text = "정답"
    else:
        # 오답 샘플은 별도 오답 폴더에 저장해 원인 분석에 활용
        result_writer.save_wrong_image(
            image_path=image_path,
            actual_class=actual_class,
            predicted_class=predicted_class,
            confidence=confidence,
            sample_index=sample_index,
        )
        status_text = "오답"

    return str(actual_class), status_text, is_correct


def print_summary(
    stats: dict[str, Any],
    predicted_counts: dict[int, int],
    csv_saved_path: Path | None,
    json_saved_path: Path | None,
) -> None:
    """예측 폴더 분포와 CSV 대조 결과를 콘솔에 출력한다."""

    total = stats["total"]
    correct = stats["correct"]
    unmatched = stats["unmatched"]
    failed = stats["failed"]
    accuracy = (correct / total) if total > 0 else 0.0

    print("\n예측 라벨별 저장 개수:")
    for pred_label in sorted(predicted_counts):
        print(f"예측 폴더 {pred_label}: {predicted_counts[pred_label]}장")

    print(f"\nCSV 일치율 (추론 정확도): {correct}/{total} ({accuracy:.4f})")
    if unmatched > 0:
        print(f"CSV 미대조 파일 수: {unmatched}")
    if failed > 0:
        print(f"추론/저장 오류 파일 수: {failed}")

    if csv_saved_path is not None:
        print("예측 로그 CSV 저장:", csv_saved_path)
    if json_saved_path is not None:
        print("요약 JSON 저장:", json_saved_path)

    print("\n클래스별 일치율:")
    for class_label in sorted(stats["class_total"]):
        total_count = stats["class_total"][class_label]
        correct_count = stats["class_correct"][class_label]
        class_accuracy = (correct_count / total_count) if total_count > 0 else 0.0
        print(f"라벨 {class_label}: {correct_count}/{total_count} ({class_accuracy:.4f})")


def main() -> None:
    """추론을 실행하고 라벨별 폴더 저장 및 로그/요약을 남긴다."""

    config, run_options = create_inference_config()
    device = create_device(config)
    image_transform = create_transform(config.image_size)

    print("사용 장치:", device)
    print("추론 대상 폴더:", run_options.target_image_dir)
    print("비교 기준 CSV:", config.predict_csv)
    print("모델 경로:", config.model_path)
    print("입력 크기:", config.image_size)
    print("기준 결과 폴더:", config.result_dir)

    # 1. 대상 폴더 이미지 수집 및 정답 CSV 로드
    image_paths = collect_target_images(run_options.target_image_dir)
    if not image_paths:
        print("추론할 이미지가 없습니다.")
        return

    ground_truth_by_stem = load_ground_truth_by_stem(
        predict_csv=config.predict_csv,
        allowed_labels=config.allowed_labels,
    )
    print("CSV 매칭 대상 stem 수:", len(ground_truth_by_stem))

    # 옵션에 따라 CSV와 stem이 일치하는 샘플만 추론할지 필터링
    if run_options.only_matched_in_csv:
        image_paths = [
            path
            for path in image_paths
            if normalize_to_source_stem(path.name) in ground_truth_by_stem
        ]
        print("CSV 대조 가능 대상 이미지 수:", len(image_paths))
        if not image_paths:
            print("CSV와 일치하는 이미지가 없습니다.")
            return

    # 2. 모델 및 실행별 결과 저장기 초기화
    model = create_model(config, device)
    result_writer = InferenceResultWriter(base_output_directory=config.result_dir)
    by_label_root = result_writer.run_dir / "by_label"
    print("이번 실행 저장 폴더:", result_writer.run_dir)
    if run_options.save_by_label:
        print("라벨별 분류 저장 폴더:", by_label_root)

    stats: dict[str, Any] = {
        "total": 0,
        "correct": 0,
        "unmatched": 0,
        "failed": 0,
        "class_total": defaultdict(int),
        "class_correct": defaultdict(int),
    }
    predicted_counts: dict[int, int] = defaultdict(int)
    records: list[dict[str, Any]] = []

    # 3. 이미지별 추론, 라벨 폴더 복사, CSV 정답 대조 및 로그 기록
    for idx, image_path in enumerate(image_paths, start=1):
        try:
            predicted_class, confidence = predict_image(
                model=model,
                image_path=image_path,
                image_transform=image_transform,
                device=device,
                config=config,
            )
            if run_options.save_by_label:
                save_image_to_label_folder(
                    image_path=image_path,
                    by_label_root=by_label_root,
                    predicted_class=predicted_class,
                    sample_index=idx,
                )
        except (OSError, UnidentifiedImageError, RuntimeError, KeyError) as exc:
            stats["failed"] += 1
            print(f"{image_path.name} | 처리 실패: {exc}")
            continue

        predicted_counts[predicted_class] += 1

        # ROI 파일명이어도 _roi/_rois 접미사를 떼고 원본 stem으로 CSV 정답을 찾음
        source_stem = normalize_to_source_stem(image_path.name)
        actual_class = ground_truth_by_stem.get(source_stem)
        decision = (
            "재검토 필요"
            if confidence < config.confidence_threshold
            else "자동 판정"
        )

        actual_text, status_text, is_correct = evaluate_prediction(
            image_path=image_path,
            predicted_class=predicted_class,
            confidence=confidence,
            actual_class=actual_class,
            result_writer=result_writer,
            sample_index=idx,
            stats=stats,
        )

        records.append(
            {
                "run_id": result_writer.run_id,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "confidence": round(confidence, 6),
                "decision": decision,
                "is_correct": is_correct,
            }
        )

        print(
            f"{image_path.name} | "
            f"예측: {predicted_class} | "
            f"실제: {actual_text} | "
            f"신뢰도: {confidence:.4f} | "
            f"{decision} | "
            f"{status_text}"
        )

    # 4. 전체 예측 로그 CSV 및 요약 JSON 저장 후 콘솔 요약 출력
    accuracy = (stats["correct"] / stats["total"]) if stats["total"] > 0 else 0.0
    csv_saved_path = save_predictions_log(result_writer=result_writer, records=records)
    json_saved_path = result_writer.save_summary_json(
        config=config,
        total=stats["total"],
        correct=stats["correct"],
        accuracy=accuracy,
        class_total=stats["class_total"],
        class_correct=stats["class_correct"],
    )

    print_summary(
        stats=stats,
        predicted_counts=predicted_counts,
        csv_saved_path=csv_saved_path,
        json_saved_path=json_saved_path,
    )


if __name__ == "__main__":
    main()