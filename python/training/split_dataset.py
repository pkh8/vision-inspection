from collections import Counter, defaultdict
from pathlib import Path
import csv
import random
import shutil
import sys

# ============================================================================
# 1. 프로젝트 루트 및 공통 라벨 모듈 경로 설정
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.core.labels import LABEL_TO_INDEX, REVIEW_LABELS  # noqa: E402

# ============================================================================
# 2. 데이터 입출력 경로 설정
# ============================================================================
DATA_DIR = PROJECT_ROOT / "data" / "sample"
CSV_PATH = DATA_DIR / "carinthia.csv"                   # 원본 정답 CSV (구분자 ';', UTF-8 BOM 허용)
SOURCE_IMAGE_DIR = DATA_DIR / "images"                  # 전체 원본 이미지 폴더
TEST_IMAGE_DIR = DATA_DIR / "testImages"                # 평가용 홀드아웃 폴더 (train/val에서 제외)

ROI_IMAGE_DIR = DATA_DIR / "by_label" / "train_rois"    # 크롭된 ROI 이미지 폴더
ROI_MANIFEST_PATH = ROI_IMAGE_DIR / "roi_manifest.csv"  # ROI 파일명-원본 파일명 매핑 매니페스트

SPLIT_DIR = DATA_DIR / "splits"                      # 학습/검증/테스트/리뷰용 합본 CSV 저장 폴더
ROI_TRAIN_CSV = SPLIT_DIR / "roi_train.csv"          # ROI 학습용 매니페스트
ROI_VAL_CSV = SPLIT_DIR / "roi_val.csv"              # ROI 검증용 매니페스트 (train/val 대칭 평가용)
REVIEW_QUEUE_CSV = SPLIT_DIR / "review_queue.csv"    # 희귀/보류 라벨(2, 5) 수동 검수용 CSV
LABELED_IMAGE_DIR = DATA_DIR / "by_label"            # 선택적 검수용 라벨별 폴더 복사 루트

# ============================================================================
# 3. 분할·내보내기 정책 설정
# ============================================================================
RANDOM_SEED = 50                 # 분할 재현성을 위한 시드
VALIDATION_RATIO = 0.2           # 기본 검증 비율
MINORITY_CLASS_THRESHOLD = 300   # 소수 클래스 판정 기준 샘플 수
MINORITY_VALIDATION_RATIO = 0.2  # 소수 클래스 검증 비율 (최소 1장 이상 확보)
INCLUDE_VAL_IN_ROI = False       # True면 ROI 학습 풀에 val 원본도 포함 (누수 위험 있으므로 기본 False)
EXPORT_ROI_VAL_CSV = True        # INCLUDE_VAL_IN_ROI=False일 때 ROI 검증 CSV 생성 여부

TARGET_LABELS: set[str] = {str(k) for k in LABEL_TO_INDEX.keys()}  # 4클래스 학습 타깃 {"1", "3", "4", "6"}
REVIEW_LABEL_SET: set[str] = {str(k) for k in REVIEW_LABELS}        # 학습 제외·검수 큐 대상 {"2", "5"}

# 학습은 splits/train.csv·val.csv(또는 roi_train.csv·roi_val.csv)만 사용한다.
EXPORT_BY_LABEL = True
CLEAN_TARGET_LABEL_DIRS = False
EXPORT_SOURCE_MODE = "source"                       # 검수용 복사 시 원본("source") vs ROI("roi")
EXPORT_GROUP_BY_SPLIT = True                     # True면 by_label/<split>/<label>/, False면 by_label/<label>/
EXPORT_SPLITS: tuple[str, ...] = ("train", "val")  # 내보낼 스플릿 목록 ("test", "review" 추가 가능)


def _norm_name(name: str) -> str:
    """파일명을 경로 제거·공백 제거·소문자화해 OS/확장자 대소문자 차이를 정규화한다."""
    return Path(name).name.strip().lower()


def _norm_stem(name: str) -> str:
    """확장자를 제외한 파일명(stem)을 소문자화해 보조 매칭 키로 사용한다."""
    return Path(name).stem.strip().lower()


def _tag_split(samples: list[dict], split_name: str) -> list[dict]:
    """샘플 딕셔너리 목록에 스플릿 태그를 부여한다."""
    tagged: list[dict] = []
    for sample in samples:
        item = dict(sample)
        item["split"] = split_name
        tagged.append(item)
    return tagged


def read_samples() -> tuple[list[dict], dict[str, int]]:
    """carinthia.csv를 읽어 중복 행·라벨 충돌을 집계하고 정규화된 샘플 목록을 반환한다."""
    stats = {
        "empty_rows": 0,
        "duplicate_file_rows": 0,
        "conflicting_label_files": 0,
    }
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"원본 CSV가 없습니다: {CSV_PATH}")

    with CSV_PATH.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        rows_by_key: defaultdict[str, list[dict]] = defaultdict(list)
        normalized: list[dict] = []

        for row in reader:
            file_name = (row.get("file_name") or "").strip()
            image_path = (row.get("image_path") or "").strip()
            label = (row.get("label") or "").strip()
            if not file_name or not label:
                stats["empty_rows"] += 1
                continue

            item = dict(row)
            item["file_name"] = file_name
            item["image_path"] = image_path
            item["label"] = label

            key = _norm_name(file_name)
            if rows_by_key[key]:
                stats["duplicate_file_rows"] += 1
                existing_labels = {r["label"] for r in rows_by_key[key]}
                if label not in existing_labels:
                    stats["conflicting_label_files"] += 1
                    continue
            rows_by_key[key].append(item)
            normalized.append(item)

    return normalized, stats


def write_samples(file_path: Path, samples: list[dict]) -> None:
    """분할·필터링 결과를 세미콜론(';') 구분 CSV로 저장한다."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open(mode="w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["image_path", "file_name", "label"],
            delimiter=";",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(samples)


def compute_validation_count(total_count: int) -> int:
    """클래스별 표본 수에 따라 검증 분할 개수를 계산한다(최소 1장, 전체 소진 방지)."""
    if total_count <= 1:
        return 0

    ratio = (
        MINORITY_VALIDATION_RATIO
        if total_count < MINORITY_CLASS_THRESHOLD
        else VALIDATION_RATIO
    )
    if ratio <= 0.0:
        return 0

    val_count = max(1, int(total_count * ratio))
    return min(val_count, total_count - 1)


def split_train_val_review(
    samples: list[dict],
    rng: random.Random,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """보류 라벨(2, 5)과 미정의 라벨을 격리한 뒤 4클래스만 라벨별 층화 분할한다."""
    review_samples: list[dict] = []
    unknown_samples: list[dict] = []
    samples_by_label: defaultdict[str, list[dict]] = defaultdict(list)

    for sample in samples:
        label = sample["label"]
        if label in REVIEW_LABEL_SET:
            review_samples.append(sample)
        elif label in TARGET_LABELS:
            samples_by_label[label].append(sample)
        else:
            unknown_samples.append(sample)

    train_samples: list[dict] = []
    validation_samples: list[dict] = []

    for label in sorted(samples_by_label.keys()):
        label_samples = list(samples_by_label[label])
        rng.shuffle(label_samples)
        val_count = compute_validation_count(len(label_samples))

        validation_samples.extend(label_samples[:val_count])
        train_samples.extend(label_samples[val_count:])

    train_keys = {_norm_name(s["file_name"]) for s in train_samples}
    val_keys = {_norm_name(s["file_name"]) for s in validation_samples}
    overlap = train_keys & val_keys
    if overlap:
        raise RuntimeError(f"train/val 중복 파일 발견: {len(overlap)}건")

    return train_samples, validation_samples, review_samples, unknown_samples


def build_roi_samples(
    manifest_path: Path,
    roi_dir: Path,
    allowed_samples: list[dict],
) -> tuple[list[dict], dict[str, int]]:
    """roi_manifest.csv를 허용 원본 목록·실제 ROI 파일과 대조해 누수 없는 ROI 목록을 생성한다."""
    stats = {
        "duplicate_roi": 0,
        "ambiguous_stem": 0,
        "conflicting_stem_labels": 0,
        "not_in_allowed": 0,
        "missing_file": 0,
    }
    if not manifest_path.exists() or not roi_dir.exists():
        return [], stats

    actual_files_by_key: dict[str, Path] = {
        _norm_name(p.name): p
        for p in roi_dir.iterdir()
        if p.is_file()
    }

    allowed_by_name: dict[str, list[dict]] = defaultdict(list)
    stem_to_samples: defaultdict[str, list[dict]] = defaultdict(list)
    for sample in allowed_samples:
        allowed_by_name[_norm_name(sample["file_name"])].append(sample)
        stem_to_samples[_norm_stem(sample["file_name"])].append(sample)

    roi_samples: list[dict] = []
    seen_roi_keys: set[str] = set()

    with manifest_path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            roi_name = (row.get("roi_file") or "").strip()
            source_name = (row.get("source_file") or "").strip()
            if not roi_name or not source_name:
                continue

            roi_key = _norm_name(roi_name)
            if roi_key in seen_roi_keys:
                stats["duplicate_roi"] += 1
                continue

            matched_list = allowed_by_name.get(_norm_name(source_name))
            if not matched_list:
                candidates = stem_to_samples.get(_norm_stem(source_name), [])
                if not candidates:
                    stats["not_in_allowed"] += 1
                    continue
                candidate_labels = {c["label"] for c in candidates}
                if len(candidate_labels) > 1:
                    stats["conflicting_stem_labels"] += 1
                    continue
                if len(candidates) > 1:
                    stats["ambiguous_stem"] += 1
                    continue
                matched_list = candidates

            matched_labels = {m["label"] for m in matched_list}
            if len(matched_labels) > 1:
                stats["conflicting_stem_labels"] += 1
                continue

            roi_file_path = actual_files_by_key.get(roi_key)
            if roi_file_path is None or not roi_file_path.is_file():
                stats["missing_file"] += 1
                continue

            seen_roi_keys.add(roi_key)
            rel_path = roi_file_path.relative_to(DATA_DIR).as_posix()
            roi_samples.append(
                {
                    "image_path": rel_path,
                    "file_name": roi_file_path.name,
                    "label": matched_list[0]["label"],
                }
            )

    return roi_samples, stats


def resolve_image_path(sample: dict, mode: str) -> Path | None:
    """모드('source' 또는 'roi')에 맞춰 실제 이미지 파일 경로를 후보 순서대로 탐색한다."""
    file_name = sample.get("file_name", "")
    raw_path = sample.get("image_path", "")

    candidates: list[Path] = []
    if mode == "roi":
        if raw_path:
            raw_p = Path(raw_path)
            candidates.append(raw_p if raw_p.is_absolute() else DATA_DIR / raw_p)
            candidates.append(raw_p if raw_p.is_absolute() else PROJECT_ROOT / raw_p)
        if file_name:
            candidates.append(ROI_IMAGE_DIR / file_name)
    else:
        if raw_path:
            raw_p = Path(raw_path)
            candidates.append(raw_p if raw_p.is_absolute() else DATA_DIR / raw_p)
            candidates.append(raw_p if raw_p.is_absolute() else PROJECT_ROOT / raw_p)
        if file_name:
            candidates.append(SOURCE_IMAGE_DIR / file_name)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def prepare_label_directories(
    output_root: Path,
    target_labels: set[str],
    clean_dirs: bool,
    splits: tuple[str, ...] = (),
) -> None:
    """검수용 대상 라벨 폴더를 생성하고, clean_dirs가 True일 때만 해당 라벨 폴더를 초기화한다."""
    output_root.mkdir(parents=True, exist_ok=True)
    if not clean_dirs:
        return

    roots = [output_root / s for s in splits] if splits else [output_root]
    for root in roots:
        for label in target_labels:
            label_dir = root / label
            if label_dir.exists() and label_dir.is_dir():
                shutil.rmtree(label_dir)
            label_dir.mkdir(parents=True, exist_ok=True)


def export_images_by_label(
    samples: list[dict],
    output_root: Path,
    target_labels: set[str],
    clean_dirs: bool = False,
    mode: str = "roi",
    group_by_split: bool = True,
    splits: tuple[str, ...] = ("train", "val"),
) -> tuple[dict[str, int], int, dict[str, Path]]:
    """검수용으로 지정 라벨 이미지를 스플릿/라벨 폴더에 복사하고, 라벨 CSV를 남긴다."""
    prepare_label_directories(
        output_root=output_root,
        target_labels=target_labels,
        clean_dirs=clean_dirs,
        splits=splits if group_by_split else (),
    )

    exported_counts: dict[str, int] = defaultdict(int)
    rows_by_key: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    missing_count = 0

    for sample in samples:
        label = (sample.get("label") or "").strip()
        if label not in target_labels:
            continue

        split_name = (sample.get("split") or "all").strip()
        if group_by_split and splits and split_name not in splits:
            continue

        src_path = resolve_image_path(sample=sample, mode=mode)
        if src_path is None:
            missing_count += 1
            continue

        label_dir = (
            output_root / split_name / label
            if group_by_split
            else output_root / label
        )
        label_dir.mkdir(parents=True, exist_ok=True)
        dest_path = label_dir / src_path.name
        shutil.copy2(src_path, dest_path)

        count_key = f"{split_name}/{label}" if group_by_split else label
        exported_counts[count_key] += 1

        rel_csv_path = (
            f"by_label/{split_name}/{label}/{dest_path.name}"
            if group_by_split
            else f"by_label/{label}/{dest_path.name}"
        )
        rows_by_key[(split_name, label)].append(
            {
                "image_path": rel_csv_path,
                "file_name": dest_path.name,
                "label": label,
            }
        )

    saved_csv_paths: dict[str, Path] = {}
    for (split_name, label), rows in sorted(rows_by_key.items()):
        base_dir = (
            output_root / split_name / label
            if group_by_split
            else output_root / label
        )
        label_csv_path = base_dir / f"label_{label}.csv"
        write_samples(label_csv_path, rows)
        key = f"{split_name}/{label}" if group_by_split else label
        saved_csv_paths[key] = label_csv_path

    return dict(sorted(exported_counts.items())), missing_count, saved_csv_paths


def main() -> None:
    """홀드아웃 격리, 4클래스 층화 분할, 보류 큐 분리, ROI 매니페스트 생성을 실행한다."""
    rng = random.Random(RANDOM_SEED)

    # 1. 원본 CSV 로드 및 testImages 기준 홀드아웃 분리
    samples, csv_stats = read_samples()

    test_file_keys = (
        {
            _norm_name(file_path.name)
            for file_path in TEST_IMAGE_DIR.iterdir()
            if file_path.is_file()
        }
        if TEST_IMAGE_DIR.exists()
        else set()
    )

    train_validation_samples = [
        sample
        for sample in samples
        if _norm_name(sample["file_name"]) not in test_file_keys
    ]
    test_samples = [
        sample
        for sample in samples
        if _norm_name(sample["file_name"]) in test_file_keys
    ]

    # 2. 보류 라벨(2, 5) 격리 후 4클래스(1, 3, 4, 6)만 train/val 분할 CSV 기록
    train_samples, validation_samples, review_samples, unknown_samples = (
        split_train_val_review(train_validation_samples, rng=rng)
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    write_samples(SPLIT_DIR / "train.csv", train_samples)
    write_samples(SPLIT_DIR / "val.csv", validation_samples)
    write_samples(SPLIT_DIR / "test.csv", test_samples)
    write_samples(REVIEW_QUEUE_CSV, review_samples)

    # 3. 원본 분할과 1:1로 대응되는 ROI train/val 매니페스트 생성
    roi_train_source = (
        train_samples + validation_samples if INCLUDE_VAL_IN_ROI else train_samples
    )
    roi_train_samples, roi_train_stats = build_roi_samples(
        ROI_MANIFEST_PATH,
        ROI_IMAGE_DIR,
        roi_train_source,
    )
    write_samples(ROI_TRAIN_CSV, roi_train_samples)

    roi_val_samples: list[dict] = []
    roi_val_stats: dict[str, int] = {}
    if EXPORT_ROI_VAL_CSV and not INCLUDE_VAL_IN_ROI:
        roi_val_samples, roi_val_stats = build_roi_samples(
            ROI_MANIFEST_PATH,
            ROI_IMAGE_DIR,
            validation_samples,
        )
        write_samples(ROI_VAL_CSV, roi_val_samples)

    roi_train_keys = {_norm_name(s["file_name"]) for s in roi_train_samples}
    roi_val_keys = {_norm_name(s["file_name"]) for s in roi_val_samples}
    if roi_train_keys & roi_val_keys:
        raise RuntimeError(
            f"roi_train/roi_val 중복 파일 발견: {len(roi_train_keys & roi_val_keys)}건"
        )

    # 4. 분할·매칭 결과 및 클래스별 분포 요약 출력
    print("CSV 정합성 통계:", csv_stats)
    print("학습 이미지(4클래스):", len(train_samples))
    print("검증 이미지(4클래스):", len(validation_samples))
    print("테스트 이미지:", len(test_samples))
    print("리뷰/보류 큐(2, 5):", len(review_samples))
    if unknown_samples:
        print(
            "미정의 라벨 제외 수:",
            dict(sorted(Counter(s["label"] for s in unknown_samples).items())),
        )
    print("ROI 학습 이미지:", len(roi_train_samples), roi_train_stats)
    if EXPORT_ROI_VAL_CSV and not INCLUDE_VAL_IN_ROI:
        print("ROI 검증 이미지:", len(roi_val_samples), roi_val_stats)

    print("라벨별 학습 수:", dict(sorted(Counter(s["label"] for s in train_samples).items())))
    print("라벨별 검증 수:", dict(sorted(Counter(s["label"] for s in validation_samples).items())))
    print("라벨별 리뷰/보류 수:", dict(sorted(Counter(s["label"] for s in review_samples).items())))
    print("라벨별 ROI 학습 수:", dict(sorted(Counter(s["label"] for s in roi_train_samples).items())))
    if roi_val_samples:
        print("라벨별 ROI 검증 수:", dict(sorted(Counter(s["label"] for s in roi_val_samples).items())))

    # 5. (선택) 육안 검수용 폴더 복사 — 학습 입력용 CSV와 혼동하지 않도록 주의
    if EXPORT_BY_LABEL:
        if EXPORT_SOURCE_MODE == "roi":
            export_pool = (
                _tag_split(roi_train_samples, "train")
                + _tag_split(roi_val_samples, "val")
            )
        else:
            export_pool = (
                _tag_split(train_samples, "train")
                + _tag_split(validation_samples, "val")
            )

        if "test" in EXPORT_SPLITS:
            export_pool += _tag_split(test_samples, "test")
        if "review" in EXPORT_SPLITS:
            export_pool += _tag_split(review_samples, "review")

        exported_counts, missing_count, saved_csv_paths = export_images_by_label(
            samples=export_pool,
            output_root=LABELED_IMAGE_DIR,
            target_labels=TARGET_LABELS,
            clean_dirs=CLEAN_TARGET_LABEL_DIRS,
            mode=EXPORT_SOURCE_MODE,
            group_by_split=EXPORT_GROUP_BY_SPLIT,
            splits=EXPORT_SPLITS,
        )
        print(f"대상 라벨({sorted(TARGET_LABELS)}) 검수용 저장 수:", exported_counts)
        for key, csv_file in saved_csv_paths.items():
            print(f"{key} CSV 저장:", csv_file)
        if missing_count > 0:
            print("미발견 샘플 수:", missing_count)


if __name__ == "__main__":
    main()