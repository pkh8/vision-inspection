from pathlib import Path

from dataset import CarinthiaDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    orig_dataset = CarinthiaDataset(
        csv_path=PROJECT_ROOT / "data" / "sample" / "data" / "carinthia.csv",
        dataset_root=PROJECT_ROOT / "data" / "sample" / "data" / "images",
    )
    print("원본 기준 전체 이미지 수:", len(orig_dataset))
    if len(orig_dataset) > 0:
        image, label = orig_dataset[0]
        print("첫 원본 이미지 크기:", image.size, "라벨:", label)

    roi_dir = PROJECT_ROOT / "data" / "sample" / "data" / "train_rois"
    roi_train_csv = PROJECT_ROOT / "data" / "sample" / "splits" / "roi_train.csv"
    if roi_train_csv.exists() and roi_dir.exists():
        roi_dataset = CarinthiaDataset(
            csv_path=roi_train_csv,
            dataset_root=PROJECT_ROOT / "data" / "sample",
            roi_dir=roi_dir,
        )
        print("ROI 학습 데이터 수:", len(roi_dataset))
        if len(roi_dataset) > 0:
            roi_image, roi_label = roi_dataset[0]
            print("첫 ROI 이미지 크기:", roi_image.size, "라벨:", roi_label)


if __name__ == "__main__":
    main()