from pathlib import Path
import csv

from PIL import Image
from torch.utils.data import Dataset


class CarinthiaDataset(Dataset):
    """Carinthia CSV와 ROI 이미지 파일(_roi_XX.png)을 연결하는 Dataset."""

    LABEL_MAP = {
        1: 0,
        3: 1,
        4: 2,
    }

    def __init__(
        self,
        csv_path: str | Path,
        dataset_root: str | Path,
        transform=None,
        roi_dir: str | Path | None = None,
    ):
        self.csv_path = Path(csv_path)
        self.dataset_root = Path(dataset_root)
        self.roi_dir = Path(roi_dir) if roi_dir is not None else None
        self.transform = transform
        self.samples = []

        # ROI 폴더가 지정된 경우: <원본_stem>_roi_*.png -> 해당 ROI 파일 리스트 매핑
        rois_by_stem: dict[str, list[Path]] = {}
        if self.roi_dir is not None and self.roi_dir.exists():
            for roi_path in sorted(self.roi_dir.iterdir()):
                if not roi_path.is_file() or roi_path.suffix.lower() not in {
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                }:
                    continue
                if "_roi_" in roi_path.stem:
                    source_stem = roi_path.stem.rsplit("_roi_", 1)[0]
                    rois_by_stem.setdefault(source_stem, []).append(roi_path)

        with self.csv_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:
            reader = csv.DictReader(
                csv_file,
                delimiter=";",
            )

            for row in reader:
                original_label = int(row["label"])
                if original_label not in self.LABEL_MAP:
                    continue

                label = self.LABEL_MAP[original_label]
                raw_ref = (row.get("file_name") or row.get("image_path") or "").strip()
                source_stem = Path(raw_ref).stem

                # roi_dir이 있으면 <source_stem>_roi_*.png 파일들을 연결, 없으면 기존 image_path 사용
                if rois_by_stem:
                    matched_rois = rois_by_stem.get(source_stem, [])
                    for roi_path in matched_rois:
                        self.samples.append(
                            {
                                "image_path": roi_path,
                                "label": label,
                            }
                        )
                else:
                    image_path = self.dataset_root / row["image_path"]
                    self.samples.append(
                        {
                            "image_path": image_path,
                            "label": label,
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        image = Image.open(sample["image_path"]).convert("RGB")
        label = sample["label"]

        if self.transform is not None:
            image = self.transform(image)

        return image, label