from pathlib import Path
import csv
import random
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT
    / "data"
    / "sample"
    / "data"
    / "carinthia.csv"
)

TEST_IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "sample"
    / "testImages"
)

ROI_IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "sample"
    / "data"
    / "train_rois"
)

ROI_MANIFEST_PATH = (
    ROI_IMAGE_DIR
    / "roi_manifest.csv"
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "sample"
    / "splits"
)

ROI_TRAIN_CSV = (
    SPLIT_DIR
    / "roi_train.csv"
)

RANDOM_SEED = 50
VALIDATION_RATIO = 0.3


def read_samples() -> list[dict]:
    """CSV에서 이미지 경로와 라벨을 읽는다."""
    with CSV_PATH.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(
            csv_file,
            delimiter=";",
        )

        return list(reader)


def write_samples(
    file_path: Path,
    samples: list[dict],
) -> None:
    """분할된 샘플 목록을 CSV로 저장한다."""
    with file_path.open(
        mode="w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image_path",
                "file_name",
                "label",
            ],
            delimiter=";",
        )

        writer.writeheader()
        writer.writerows(samples)


def build_roi_train_samples(
    manifest_path: Path,
    roi_dir: Path,
    train_samples: list[dict],
    all_samples: list[dict],
) -> list[dict]:
    """roi_manifest.csv와 carinthia.csv를 대조해 학습용 ROI 목록을 만든다."""
    if not manifest_path.exists():
        return []

    train_stems = {
        Path(sample["file_name"]).stem
        for sample in train_samples
    }

    label_by_stem = {
        Path(sample["file_name"]).stem: sample["label"]
        for sample in all_samples
    }

    roi_samples: list[dict] = []
    seen_roi_files: set[str] = set()

    with manifest_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            roi_name = (row.get("roi_file") or "").strip()
            source_name = (row.get("source_file") or "").strip()
            if not roi_name or not source_name or roi_name in seen_roi_files:
                continue

            source_stem = Path(source_name).stem
            if source_stem not in train_stems:
                continue

            label = label_by_stem.get(source_stem)
            if label is None:
                continue

            roi_path = roi_dir / roi_name
            if not roi_path.exists():
                continue

            seen_roi_files.add(roi_name)
            roi_samples.append(
                {
                    "image_path": f"data/train_rois/{roi_name}",
                    "file_name": roi_name,
                    "label": label,
                }
            )

    return roi_samples


def main() -> None:
    random.seed(RANDOM_SEED)

    samples = read_samples()

    test_file_names = {
        file_path.name
        for file_path in TEST_IMAGE_DIR.iterdir()
        if file_path.is_file()
    }

    train_validation_samples = [
        sample
        for sample in samples
        if sample["file_name"] not in test_file_names
    ]

    test_samples = [
        sample
        for sample in samples
        if sample["file_name"] in test_file_names
    ]

    samples_by_label = defaultdict(list)

    for sample in train_validation_samples:
        samples_by_label[sample["label"]].append(sample)

    train_samples = []
    validation_samples = []

    for label_samples in samples_by_label.values():
        random.shuffle(label_samples)

        validation_count = max(
            1,
            int(len(label_samples) * VALIDATION_RATIO),
        )

        validation_samples.extend(
            label_samples[:validation_count]
        )

        train_samples.extend(
            label_samples[validation_count:]
        )

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_samples(
        SPLIT_DIR / "train.csv",
        train_samples,
    )

    write_samples(
        SPLIT_DIR / "val.csv",
        validation_samples,
    )

    write_samples(
        SPLIT_DIR / "test.csv",
        test_samples,
    )

    roi_train_samples = build_roi_train_samples(
        ROI_MANIFEST_PATH,
        ROI_IMAGE_DIR,
        train_samples,
        samples,
    )
    ROI_TRAIN_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    write_samples(
        ROI_TRAIN_CSV,
        roi_train_samples,
    )

    print("학습 이미지:", len(train_samples))
    print("검증 이미지:", len(validation_samples))
    print("테스트 이미지:", len(test_samples))
    print("ROI 학습 이미지:", len(roi_train_samples))


if __name__ == "__main__":
    main()