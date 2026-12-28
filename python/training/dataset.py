from pathlib import Path
import csv

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from python.core.labels import LABEL_TO_INDEX


class CarinthiaDataset(Dataset):
    """Carinthia CSV와 원본/ROI 이미지 파일을 연결하는 Dataset."""

    def __init__(
        self,
        csv_path: str | Path,
        dataset_root: str | Path,
        transform=None,
        roi_dir: str | Path | None = None,
        label_map: dict[int, int] | None = None,
    ):
        self.csv_path = Path(csv_path)
        self.dataset_root = Path(dataset_root)
        self.roi_dir = Path(roi_dir) if roi_dir is not None else None
        self.transform = transform
        self.label_map = label_map if label_map is not None else LABEL_TO_INDEX
        self.samples: list[dict[str, object]] = []

        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        roi_files_by_name: dict[str, Path] = {}

        if self.roi_dir is not None and self.roi_dir.exists():
            for roi_path in sorted(self.roi_dir.iterdir()):
                if not roi_path.is_file() or roi_path.suffix.lower() not in valid_exts:
                    continue
                roi_files_by_name[roi_path.name] = roi_path

        with self.csv_path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
            first_line = csv_file.readline()
            csv_file.seek(0)
            delimiter = ";" if ";" in first_line else ","
            reader = csv.DictReader(csv_file, delimiter=delimiter)

            for row in reader:
                raw_label = (row.get("label") or "").strip()
                if not raw_label:
                    continue
                try:
                    original_label = int(raw_label)
                except ValueError:
                    continue
                if original_label not in self.label_map:
                    continue

                label = self.label_map[original_label]
                raw_ref = (row.get("file_name") or row.get("image_path") or "").strip()
                if not raw_ref:
                    continue

                if self.roi_dir is not None:
                    ref_name = Path(raw_ref).name
                    matched_path = roi_files_by_name.get(ref_name)
                    if matched_path is not None:
                        self.samples.append({"image_path": matched_path, "label": label})
                else:
                    ref_path = Path(raw_ref)
                    image_path = ref_path if ref_path.is_absolute() else (self.dataset_root / ref_path)
                    self.samples.append({"image_path": image_path, "label": label})

    def get_labels(self) -> list[int]:
        return [int(sample["label"]) for sample in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        label = int(sample["label"])

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(f"이미지 로드 실패: {image_path}") from exc

        if self.transform is not None:
            image = self.transform(image)

        return image, label