"""Carinthia 데이터셋 로더 및 CSV/경로 공통 유틸."""

from collections.abc import Iterable, Iterator
import csv
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from python.core.labels import LabelMapper

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def normalize_name(name: str) -> str:
    """파일명을 경로 제거·공백 제거·소문자화로 정규화한다."""
    return Path(name).name.strip().lower()


def normalize_stem(name: str) -> str:
    """확장자를 제외한 파일명(stem)을 소문자화한다."""
    return Path(name).stem.strip().lower()


def detect_csv_delimiter(csv_path: Path) -> str:
    """첫 줄 기준으로 ';' 또는 ',' 구분자를 판별한다."""
    with csv_path.open(mode="r", encoding="utf-8-sig", newline="") as f:
        first_line = f.readline()
    return ";" if ";" in first_line else ","


def iter_csv_rows(csv_path: Path, delimiter: str | None = None) -> Iterator[dict[str, str]]:
    """CSV 행을 스트리밍으로 순회한다."""
    sep = delimiter or detect_csv_delimiter(csv_path)
    with csv_path.open(mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        yield from reader


def write_csv_rows(
    csv_path: Path,
    rows: Iterable[dict[str, object]],
    fieldnames: list[str],
    delimiter: str = ";",
) -> None:
    """CSV 행을 지정 구분자로 저장한다."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open(mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_existing_path(
    raw_path: str,
    roots: Iterable[Path],
    fallback_dir: Path | None = None,
    file_name: str = "",
) -> Path | None:
    """후보 루트와 폴백 디렉터리 순으로 실제 파일을 탐색한다."""
    candidates: list[Path] = []
    if raw_path:
        p = Path(raw_path)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend(root / p for root in roots)
    if fallback_dir is not None and file_name:
        candidates.append(fallback_dir / file_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


class CarinthiaDataset(Dataset):
    """Carinthia CSV와 원본/ROI 이미지를 연결하는 Dataset."""

    def __init__(
        self,
        csv_path: str | Path,
        dataset_root: str | Path,
        transform=None,
        roi_dir: str | Path | None = None,
        label_map: dict[int, int] | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.dataset_root = Path(dataset_root)
        self.roi_dir = Path(roi_dir) if roi_dir is not None else None
        self.transform = transform
        self.mapper = LabelMapper(label_map) if label_map is not None else LabelMapper.default()
        self.samples: list[dict[str, object]] = self._load_samples()

    def _index_roi_files(self) -> dict[str, Path]:
        if self.roi_dir is None or not self.roi_dir.is_dir():
            return {}
        return {
            p.name: p
            for p in sorted(self.roi_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }

    def _load_samples(self) -> list[dict[str, object]]:
        roi_by_name = self._index_roi_files()
        samples: list[dict[str, object]] = []

        for row in iter_csv_rows(self.csv_path):
            raw_label = (row.get("label") or "").strip()
            raw_ref = (row.get("file_name") or row.get("image_path") or "").strip()
            if not raw_label or not raw_ref:
                continue

            try:
                encoded = self.mapper.encode(int(raw_label))
            except ValueError:
                continue
            if encoded is None:
                continue

            if self.roi_dir is not None:
                matched = roi_by_name.get(Path(raw_ref).name)
                if matched is not None:
                    samples.append({"image_path": matched, "label": encoded})
            else:
                ref_path = Path(raw_ref)
                image_path = ref_path if ref_path.is_absolute() else (self.dataset_root / ref_path)
                samples.append({"image_path": image_path, "label": encoded})

        return samples

    def get_labels(self) -> list[int]:
        """샘플별 학습 인덱스 목록을 반환한다."""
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