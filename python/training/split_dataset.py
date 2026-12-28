"""Carinthia 데이터셋 층화 분할, ROI 매니페스트 생성, 검수용 복사기."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.core.labels import LABEL_TO_INDEX, REVIEW_LABELS  # noqa: E402
from python.training.dataset import (  # noqa: E402
    iter_csv_rows,
    normalize_name,
    normalize_stem,
    resolve_existing_path,
    write_csv_rows,
)

CSV_FIELDS = ["image_path", "file_name", "label"]


@dataclass
class SplitConfig:
    """분할 비율, ROI 누수 방지 정책, 검수용 복사 옵션 설정."""

    project_root: Path = PROJECT_ROOT
    random_seed: int = 50
    test_ratio: float = 0.15                  
    validation_ratio: float = 0.15            # 0.2 → 0.15
    minority_class_threshold: int = 300
    minority_validation_ratio: float = 0.15   # 0.2 → 0.15
    include_val_in_roi: bool = False
    export_roi_val_csv: bool = True

    export_by_label: bool = True
    clean_target_label_dirs: bool = True      # 이전 분할 복사본 삭제
    export_source_mode: str = "source"
    export_group_by_split: bool = True
    export_splits: tuple[str, ...] = ("train", "val")

    target_labels: frozenset[str] = frozenset(str(k) for k in LABEL_TO_INDEX)
    review_labels: frozenset[str] = frozenset(str(k) for k in REVIEW_LABELS)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data" / "sample"

    @property
    def csv_path(self) -> Path:
        return self.data_dir / "carinthia.csv"

    @property
    def source_image_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def test_image_dir(self) -> Path:
        return self.data_dir / "testImages"

    @property
    def roi_image_dir(self) -> Path:
        return self.data_dir / "by_label" / "train_rois"

    @property
    def roi_manifest_path(self) -> Path:
        return self.roi_image_dir / "roi_manifest.csv"

    @property
    def split_dir(self) -> Path:
        return self.data_dir / "splits"

    @property
    def labeled_image_dir(self) -> Path:
        return self.data_dir / "by_label"


class DatasetSplitter:
    """원본 CSV 분할 및 ROI 매니페스트/검수용 이미지 내보내기를 수행한다."""

    def __init__(self, cfg: SplitConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.random_seed)

    def read_samples(self) -> tuple[list[dict[str, str]], dict[str, int]]:
        stats = {"empty_rows": 0, "duplicate_file_rows": 0, "conflicting_label_files": 0}
        if not self.cfg.csv_path.is_file():
            raise FileNotFoundError(f"원본 CSV가 없습니다: {self.cfg.csv_path}")

        rows_by_key: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        normalized: list[dict[str, str]] = []

        for row in iter_csv_rows(self.cfg.csv_path, delimiter=";"):
            file_name = (row.get("file_name") or "").strip()
            label = (row.get("label") or "").strip()
            if not file_name or not label:
                stats["empty_rows"] += 1
                continue

            item = {
                "image_path": (row.get("image_path") or "").strip(),
                "file_name": file_name,
                "label": label,
            }
            key = normalize_name(file_name)
            if rows_by_key[key]:
                stats["duplicate_file_rows"] += 1
                if label not in {r["label"] for r in rows_by_key[key]}:
                    stats["conflicting_label_files"] += 1
                    continue
            rows_by_key[key].append(item)
            normalized.append(item)

        return normalized, stats

    def compute_validation_count(self, total_count: int) -> int:
        if total_count <= 1:
            return 0
        ratio = (
            self.cfg.minority_validation_ratio
            if total_count < self.cfg.minority_class_threshold
            else self.cfg.validation_ratio
        )
        if ratio <= 0.0:
            return 0
        return min(max(1, int(total_count * ratio)), total_count - 1)

    def split_train_val_review(self, samples: list[dict[str, str]]):
        review, unknown = [], []
        by_label: defaultdict[str, list[dict[str, str]]] = defaultdict(list)

        for sample in samples:
            label = sample["label"]
            if label in self.cfg.review_labels:
                review.append(sample)
            elif label in self.cfg.target_labels:
                by_label[label].append(sample)
            else:
                unknown.append(sample)

        train, val, test = [], [], []
        for label in sorted(by_label):
            items = list(by_label[label])
            self.rng.shuffle(items)
            val_n = self.compute_validation_count(len(items))
            test_n = int(len(items) * self.cfg.test_ratio)
            test.extend(items[:test_n])
            val.extend(items[test_n:test_n + val_n])
            train.extend(items[test_n + val_n:])

        overlap = (
            {normalize_name(s["file_name"]) for s in train}
            & {normalize_name(s["file_name"]) for s in val}
        )
        if overlap:
            raise RuntimeError(f"train/val 중복 파일 발견: {len(overlap)}건")
        return train, val, test, review, unknown

    def build_roi_samples(
        self, allowed_samples: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], dict[str, int]]:
        stats = {
            "duplicate_roi": 0,
            "ambiguous_stem": 0,
            "conflicting_stem_labels": 0,
            "not_in_allowed": 0,
            "missing_file": 0,
        }
        if not self.cfg.roi_manifest_path.is_file() or not self.cfg.roi_image_dir.is_dir():
            return [], stats

        actual_files = {normalize_name(p.name): p for p in self.cfg.roi_image_dir.iterdir() if p.is_file()}
        allowed_by_name: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        allowed_by_stem: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
        for sample in allowed_samples:
            allowed_by_name[normalize_name(sample["file_name"])].append(sample)
            allowed_by_stem[normalize_stem(sample["file_name"])].append(sample)

        roi_samples: list[dict[str, str]] = []
        seen_roi: set[str] = set()

        for row in iter_csv_rows(self.cfg.roi_manifest_path):
            roi_name = (row.get("roi_file") or "").strip()
            source_name = (row.get("source_file") or "").strip()
            if not roi_name or not source_name:
                continue

            roi_key = normalize_name(roi_name)
            if roi_key in seen_roi:
                stats["duplicate_roi"] += 1
                continue

            matched = allowed_by_name.get(normalize_name(source_name))
            if not matched:
                candidates = allowed_by_stem.get(normalize_stem(source_name), [])
                if not candidates:
                    stats["not_in_allowed"] += 1
                    continue
                labels = {c["label"] for c in candidates}
                if len(labels) > 1:
                    stats["conflicting_stem_labels"] += 1
                    continue
                if len(candidates) > 1:
                    stats["ambiguous_stem"] += 1
                    continue
                matched = candidates

            if len({m["label"] for m in matched}) > 1:
                stats["conflicting_stem_labels"] += 1
                continue

            roi_path = actual_files.get(roi_key)
            if roi_path is None or not roi_path.is_file():
                stats["missing_file"] += 1
                continue

            seen_roi.add(roi_key)
            roi_samples.append(
                {
                    "image_path": roi_path.relative_to(self.cfg.data_dir).as_posix(),
                    "file_name": roi_path.name,
                    "label": matched[0]["label"],
                }
            )
        return roi_samples, stats

    def _label_dir(self, split_name: str, label: str) -> Path:
        if self.cfg.export_group_by_split:
            return self.cfg.labeled_image_dir / split_name / label
        return self.cfg.labeled_image_dir / label

    def export_images_by_label(
        self, samples: list[dict[str, str]]
    ) -> tuple[dict[str, int], int, dict[str, Path]]:
        self.cfg.labeled_image_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.clean_target_label_dirs:
            roots = (
                [self.cfg.labeled_image_dir / s for s in self.cfg.export_splits]
                if self.cfg.export_group_by_split
                else [self.cfg.labeled_image_dir]
            )
            for root in roots:
                for label in self.cfg.target_labels:
                    target = root / label
                    if target.is_dir():
                        shutil.rmtree(target)
                    target.mkdir(parents=True, exist_ok=True)

        counts: defaultdict[str, int] = defaultdict(int)
        rows_by_key: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        missing = 0
        fallback_dir = (
            self.cfg.roi_image_dir if self.cfg.export_source_mode == "roi" else self.cfg.source_image_dir
        )

        for sample in samples:
            label = sample["label"].strip()
            if label not in self.cfg.target_labels:
                continue
            split_name = (sample.get("split") or "all").strip()
            if (
                self.cfg.export_group_by_split
                and self.cfg.export_splits
                and split_name not in self.cfg.export_splits
            ):
                continue

            src = resolve_existing_path(
                raw_path=sample.get("image_path", ""),
                roots=(self.cfg.data_dir, self.cfg.project_root),
                fallback_dir=fallback_dir,
                file_name=sample.get("file_name", ""),
            )
            if src is None:
                missing += 1
                continue

            out_dir = self._label_dir(split_name, label)
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / src.name
            shutil.copy2(src, dest)

            key = f"{split_name}/{label}" if self.cfg.export_group_by_split else label
            counts[key] += 1
            rel = f"by_label/{key}/{dest.name}"
            rows_by_key[(split_name, label)].append(
                {"image_path": rel, "file_name": dest.name, "label": label}
            )

        saved_csvs: dict[str, Path] = {}
        for (split_name, label), rows in sorted(rows_by_key.items()):
            csv_path = self._label_dir(split_name, label) / f"label_{label}.csv"
            write_csv_rows(csv_path, rows, CSV_FIELDS, delimiter=";")
            key = f"{split_name}/{label}" if self.cfg.export_group_by_split else label
            saved_csvs[key] = csv_path

        return dict(sorted(counts.items())), missing, saved_csvs

    @staticmethod
    def _tag(samples: list[dict[str, str]], split_name: str) -> list[dict[str, str]]:
        return [{**s, "split": split_name} for s in samples]

    def run(self) -> None:
        samples, csv_stats = self.read_samples()
        test_keys = (
            {normalize_name(p.name) for p in self.cfg.test_image_dir.iterdir() if p.is_file()}
            if self.cfg.test_image_dir.is_dir()
            else set()
        )
        train_val_pool = [s for s in samples if normalize_name(s["file_name"]) not in test_keys]
        test_samples = [s for s in samples if normalize_name(s["file_name"]) in test_keys]

        train_samples, val_samples, split_test, review_samples, unknown_samples = (
            self.split_train_val_review(train_val_pool)
        )
        test_samples += split_test

        write_csv_rows(self.cfg.split_dir / "train.csv", train_samples, CSV_FIELDS, ";")
        write_csv_rows(self.cfg.split_dir / "val.csv", val_samples, CSV_FIELDS, ";")
        write_csv_rows(self.cfg.split_dir / "test.csv", test_samples, CSV_FIELDS, ";")
        write_csv_rows(self.cfg.split_dir / "review_queue.csv", review_samples, CSV_FIELDS, ";")

        roi_train_pool = train_samples + val_samples if self.cfg.include_val_in_roi else train_samples
        roi_train, roi_train_stats = self.build_roi_samples(roi_train_pool)
        write_csv_rows(self.cfg.split_dir / "roi_train.csv", roi_train, CSV_FIELDS, ";")

        roi_val: list[dict[str, str]] = []
        roi_val_stats: dict[str, int] = {}
        if self.cfg.export_roi_val_csv and not self.cfg.include_val_in_roi:
            roi_val, roi_val_stats = self.build_roi_samples(val_samples)
            write_csv_rows(self.cfg.split_dir / "roi_val.csv", roi_val, CSV_FIELDS, ";")

        overlap = (
            {normalize_name(s["file_name"]) for s in roi_train}
            & {normalize_name(s["file_name"]) for s in roi_val}
        )
        if overlap:
            raise RuntimeError(f"roi_train/roi_val 중복 파일 발견: {len(overlap)}건")

        print("CSV 정합성 통계:", csv_stats)
        print(
            f"학습/검증/테스트/리뷰: "
            f"{len(train_samples)}/{len(val_samples)}/{len(test_samples)}/{len(review_samples)}"
        )
        if unknown_samples:
            print("미정의 라벨 제외 수:", dict(sorted(Counter(s["label"] for s in unknown_samples).items())))
        print("ROI 학습:", len(roi_train), roi_train_stats)
        if roi_val:
            print("ROI 검증:", len(roi_val), roi_val_stats)

        if self.cfg.export_by_label:
            if self.cfg.export_source_mode == "roi":
                pool = self._tag(roi_train, "train") + self._tag(roi_val, "val")
            else:
                pool = self._tag(train_samples, "train") + self._tag(val_samples, "val")
            if "test" in self.cfg.export_splits:
                pool += self._tag(test_samples, "test")
            if "review" in self.cfg.export_splits:
                pool += self._tag(review_samples, "review")

            counts, missing, csvs = self.export_images_by_label(pool)
            print("검수용 저장 수:", counts)
            for k, path in csvs.items():
                print(f"{k} CSV 저장:", path)
            if missing:
                print("미발견 샘플 수:", missing)


def main() -> None:
    DatasetSplitter(SplitConfig()).run()


if __name__ == "__main__":
    main()