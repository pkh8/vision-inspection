"""CarinthiaDataset 스모크 테스트."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.training.dataset import CarinthiaDataset  # noqa: E402


def main() -> None:
    data_dir = PROJECT_ROOT / "data" / "sample"
    orig_dataset = CarinthiaDataset(
        csv_path=data_dir / "carinthia.csv",
        dataset_root=data_dir / "images",
    )
    print("원본 기준 전체 이미지 수:", len(orig_dataset))
    if len(orig_dataset) > 0:
        image, label = orig_dataset[0]
        print("첫 원본 이미지 크기:", image.size, "라벨:", label)

    roi_dir = data_dir / "by_label" / "train_rois"
    roi_train_csv = data_dir / "splits" / "roi_train.csv"
    if roi_train_csv.is_file() and roi_dir.is_dir():
        roi_dataset = CarinthiaDataset(
            csv_path=roi_train_csv,
            dataset_root=data_dir,
            roi_dir=roi_dir,
        )
        print("ROI 학습 데이터 수:", len(roi_dataset))
        if len(roi_dataset) > 0:
            roi_image, roi_label = roi_dataset[0]
            print("첫 ROI 이미지 크기:", roi_image.size, "라벨:", roi_label)


if __name__ == "__main__":
    main()