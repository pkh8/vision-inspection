"""지정 폴더(원본 또는 ROI) 이미지를 추론해 라벨별 폴더로 분류하고 CSV와 대조한다."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any

from PIL import Image, UnidentifiedImageError
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.core.labels import LABEL_TO_INDEX
from python.core.model_factory import build_resnet18_classifier, create_eval_transform
from python.inference.inference_config import InferenceConfig
from python.inference.inference_result_writer import InferenceResultWriter
from python.training.dataset import detect_csv_delimiter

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

@dataclass(frozen=True)
class InferenceRunOptions:
    """추론 실행에 필요한 경로 및 동작 옵션."""

    # 추론할 이미지가 들어 있는 대상 폴더 (원본 폴더 또는 ROI 폴더)
    target_image_dir: Path
    # True면 CSV에 정답이 매칭되는 이미지만 추론, False면 폴더 내 전체 이미지 추론
    only_matched_in_csv: bool = True
    # True면 예측된 라벨별 하위 폴더(by_label/<라벨>/)에 이미지를 복사 저장
    save_by_label: bool = False


def parse_args() -> argparse.Namespace:
    """추론 실행 CLI 인자를 파싱한다."""
    parser = argparse.ArgumentParser(description="ResNet18 결함 분류 추론 및 CSV 대조")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.pth",
        help="체크포인트(.pth) 경로",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "splits" / "test.csv",
        help="정답 대조용 CSV 경로",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "images",
        help="추론할 이미지 폴더 경로",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "inference_480_4cls",
        help="결과 저장 기준 폴더",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=InferenceConfig.confidence_threshold,
        help="재검토 판정 confidence 임계값",
    )
    parser.add_argument(
        "--only-matched",
        action="store_true",
        help="CSV에 정답이 있는 이미지만 추론",
    )
    parser.add_argument(
        "--save-by-label",
        action="store_true",
        help="예측 라벨별 하위 폴더에 이미지 복사 저장",
    )
    return parser.parse_args()


def create_inference_config(args: argparse.Namespace | None = None) -> tuple[InferenceConfig, InferenceRunOptions]:
    """CLI 인자 또는 기본값으로 추론 설정과 실행 옵션을 생성한다."""

    if args is None:
        args = parse_args()

    run_options = InferenceRunOptions(
        target_image_dir=args.image_dir,
        only_matched_in_csv=args.only_matched,
        save_by_label=args.save_by_label,
    )

    config = InferenceConfig(
        model_path=args.model,
        predict_csv=args.csv,
        dataset_root=run_options.target_image_dir,
        result_dir=args.result_dir,
        image_size=480,
        confidence_threshold=args.threshold,
        allowed_labels=set(LABEL_TO_INDEX.keys()),
        device=None,
    )

    return config, run_options


def normalize_to_source_stem(file_name_or_path: str) -> str:
    """파일명에서 _roi / _rois 접미사를 제거해 원본 stem을 반환한다."""

    stem = Path(file_name_or_path).stem
    return ROI_SUFFIX_PATTERN.sub("", stem).strip()


class DefectClassifier:
    """체크포인트를 한 번 로드해 이미지 한 장씩 분류한다."""

    def __init__(self, config: InferenceConfig) -> None:
        self.label_map = config.label_map_reverse
        self.device = torch.device(
            config.device
            if config.device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.transform = create_eval_transform(config.image_size)
        self.model = None
        self._config = config

    def load(self) -> None:
        """체크포인트를 검증한 뒤 추론용 모델을 준비한다."""
        config = self._config
        if not config.model_path.exists():
            raise FileNotFoundError(f"모델 파일이 없습니다: {config.model_path}")

        checkpoint = torch.load(config.model_path, map_location=self.device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(f"올바르지 않은 체크포인트 형식입니다: {config.model_path}")

        ckpt_image_size = checkpoint.get("image_size")
        print("체크포인트 저장 image_size:", ckpt_image_size)
        if ckpt_image_size is not None and ckpt_image_size != config.image_size:
            raise ValueError(
                f"모델 크기 불일치: checkpoint={ckpt_image_size}, config={config.image_size}"
            )

        num_classes = len(self.label_map)
        ckpt_class_count = checkpoint.get("class_count")
        if ckpt_class_count is not None and ckpt_class_count != num_classes:
            raise ValueError(
                f"클래스 수 불일치: checkpoint={ckpt_class_count}, config={num_classes}"
            )

        model = build_resnet18_classifier(num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        self.model = model.to(self.device).eval()

    def predict(self, image_path: Path) -> tuple[int, float]:
        """예측 라벨과 신뢰도를 반환한다."""
        with Image.open(image_path) as raw_image:
            image = raw_image.convert("RGB")

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(input_tensor), dim=1)

        confidence, index = probabilities[0].max(dim=0)
        return self.label_map[int(index.item())], float(confidence.item())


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


def load_ground_truth_by_stem(
    predict_csv: Path,
    allowed_labels: set[int] | None,
) -> dict[str, int]:
    """CSV에서 정규화된 원본 stem 기준 정답 라벨 맵을 생성한다."""

    if not predict_csv.exists():
        raise FileNotFoundError(f"비교용 CSV 파일이 없습니다: {predict_csv}")

    delimiter = detect_csv_delimiter(predict_csv)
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


@dataclass
class EvaluationStats:
    """CSV 대조 결과를 누적한다."""

    total: int = 0
    correct: int = 0
    unmatched: int = 0
    failed: int = 0
    class_total: defaultdict = field(default_factory=lambda: defaultdict(int))
    class_correct: defaultdict = field(default_factory=lambda: defaultdict(int))
    predicted_counts: defaultdict = field(default_factory=lambda: defaultdict(int))

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def add(self, predicted: int, actual: int | None) -> bool | None:
        """예측 1건을 반영하고 정답 여부를 반환한다. 정답이 없으면 None."""
        self.predicted_counts[predicted] += 1
        if actual is None:
            self.unmatched += 1
            return None

        is_correct = predicted == actual
        self.total += 1
        self.class_total[actual] += 1
        if is_correct:
            self.correct += 1
            self.class_correct[actual] += 1
        return is_correct


class InferenceRunner:
    """이미지 순회, 분류, 결과 저장을 조율한다."""

    def __init__(
        self,
        config: InferenceConfig,
        options: InferenceRunOptions,
        classifier: DefectClassifier,
        writer: InferenceResultWriter,
    ) -> None:
        self.config = config
        self.options = options
        self.classifier = classifier
        self.writer = writer
        self.stats = EvaluationStats()
        self.records: list[dict[str, Any]] = []

    def run(self, image_paths: list[Path], ground_truth: dict[str, int]) -> None:
        for index, image_path in enumerate(image_paths, start=1):
            self._process(index, image_path, ground_truth)
        self._save_and_report()

    def _process(self, index: int, image_path: Path, ground_truth: dict[str, int]) -> None:
        try:
            predicted, confidence = self.classifier.predict(image_path)
            if self.options.save_by_label:
                self.writer.save_image_by_label(image_path, predicted, sample_index=index)
        except (OSError, UnidentifiedImageError, RuntimeError, KeyError) as exc:
            self.stats.failed += 1
            print(f"{image_path.name} | 처리 실패: {exc}")
            return

        actual = ground_truth.get(normalize_to_source_stem(image_path.name))
        is_correct = self.stats.add(predicted, actual)
        if is_correct is False:
            # 오답은 원인 분석용으로 따로 저장한다.
            self.writer.save_wrong_image(image_path, actual, predicted, confidence, sample_index=index)

        decision = "재검토 필요" if confidence < self.config.confidence_threshold else "자동 판정"
        self.records.append(
            {
                "run_id": self.writer.run_id,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "actual_class": actual,
                "predicted_class": predicted,
                "confidence": round(confidence, 6),
                "decision": decision,
                "is_correct": is_correct,
            }
        )

        actual_text = "없음" if actual is None else str(actual)
        status = {None: "미대조", True: "정답", False: "오답"}[is_correct]
        print(
            f"{image_path.name} | 예측: {predicted} | 실제: {actual_text} | "
            f"신뢰도: {confidence:.4f} | {decision} | {status}"
        )

    def _save_and_report(self) -> None:
        stats = self.stats
        csv_path = self.writer.save_predictions_csv(self.records)
        json_path = self.writer.save_summary_json(
            config=self.config,
            total=stats.total,
            correct=stats.correct,
            accuracy=stats.accuracy,
            class_total=stats.class_total,
            class_correct=stats.class_correct,
        )
        print_summary(stats, csv_path, json_path)


def print_summary(stats: EvaluationStats, csv_path: Path | None, json_path: Path | None) -> None:
    """예측 폴더 분포와 CSV 대조 결과를 콘솔에 출력한다."""
    print("\n예측 라벨별 저장 개수:")
    for label in sorted(stats.predicted_counts):
        print(f"예측 폴더 {label}: {stats.predicted_counts[label]}장")

    print(f"\nCSV 일치율 (추론 정확도): {stats.correct}/{stats.total} ({stats.accuracy:.4f})")
    if stats.unmatched > 0:
        print(f"CSV 미대조 파일 수: {stats.unmatched}")
    if stats.failed > 0:
        print(f"추론/저장 오류 파일 수: {stats.failed}")

    if csv_path is not None:
        print("예측 로그 CSV 저장:", csv_path)
    if json_path is not None:
        print("요약 JSON 저장:", json_path)

    print("\n클래스별 일치율:")
    for label in sorted(stats.class_total):
        total = stats.class_total[label]
        correct = stats.class_correct[label]
        print(f"라벨 {label}: {correct}/{total} ({correct / total:.4f})")


def main() -> None:
    """추론을 실행하고 라벨별 폴더 저장 및 로그/요약을 남긴다."""

    config, options = create_inference_config()
    classifier = DefectClassifier(config)

    print("사용 장치:", classifier.device)
    print("추론 대상 폴더:", options.target_image_dir)
    print("비교 기준 CSV:", config.predict_csv)
    print("모델 경로:", config.model_path)
    print("입력 크기:", config.image_size)
    print("기준 결과 폴더:", config.result_dir)

    # 1. 대상 폴더 이미지 수집 및 정답 CSV 로드
    image_paths = collect_target_images(options.target_image_dir)
    if not image_paths:
        print("추론할 이미지가 없습니다.")
        return

    ground_truth_by_stem = load_ground_truth_by_stem(
        predict_csv=config.predict_csv,
        allowed_labels=config.allowed_labels,
    )
    print("CSV 매칭 대상 stem 수:", len(ground_truth_by_stem))

    # 옵션에 따라 CSV와 stem이 일치하는 샘플만 추론할지 필터링
    if options.only_matched_in_csv:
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
    classifier.load()
    writer = InferenceResultWriter(base_output_directory=config.result_dir)
    print("이번 실행 저장 폴더:", writer.run_dir)
    if options.save_by_label:
        print("라벨별 분류 저장 폴더:", writer.run_dir / "by_label")

    # 3. 추론 및 결과 저장
    InferenceRunner(config, options, classifier, writer).run(image_paths, ground_truth_by_stem)


if __name__ == "__main__":
    main()
