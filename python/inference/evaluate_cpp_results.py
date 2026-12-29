"""C++ 배치 결과(summary.csv)를 정답 CSV 및 Python 예측과 대조하고 요약 리포트를 생성한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C++ summary.csv 정합성·속도·상호보완 분석 및 report.md 생성")
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "batch_test" / "summary.csv",
        help="C++ 실행 결과 summary.csv 경로",
    )
    parser.add_argument(
        "--gt-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "splits" / "test.csv",
        help="정답 대조용 CSV 경로 (예: test.csv)",
    )
    parser.add_argument(
        "--py-csv",
        type=Path,
        default=None,
        help="PyTorch 예측 predictions.csv 경로 (선택, 지정 시 C++와 1:1 교차 비교)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="저장할 Markdown 리포트 경로 (기본: summary.csv 옆 report.md)",
    )
    parser.add_argument(
        "--normal-label",
        type=int,
        default=6,
        help="정상으로 간주할 라벨 번호 (기본: 6)",
    )
    return parser.parse_args()


def detect_delimiter(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        first_line = f.readline()
    return ";" if ";" in first_line else ","


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    sep = detect_delimiter(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except ValueError:
        return default


def to_int(value: str | None, default: int = -1) -> int:
    try:
        return int(value) if value not in (None, "") else default
    except ValueError:
        return default


def normalize_key(name: str) -> str:
    return Path(name).name.strip().lower()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def timing_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "min": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "avg": sum(values) / len(values),
        "min": min(values),
        "p95": percentile(values, 95.0),
        "max": max(values),
    }


def load_ground_truth(gt_csv: Path | None) -> dict[str, int]:
    if gt_csv is None or not gt_csv.is_file():
        return {}
    mapping: dict[str, int] = {}
    for row in read_csv_rows(gt_csv):
        raw_name = (row.get("file_name") or row.get("image_path") or "").strip()
        raw_label = (row.get("label") or "").strip()
        if not raw_name or not raw_label:
            continue
        try:
            mapping[normalize_key(raw_name)] = int(raw_label)
        except ValueError:
            continue
    return mapping


def load_python_predictions(py_csv: Path | None) -> dict[str, tuple[int, float]]:
    if py_csv is None or not py_csv.is_file():
        return {}
    mapping: dict[str, tuple[int, float]] = {}
    for row in read_csv_rows(py_csv):
        name = (row.get("image_name") or "").strip()
        pred = to_int(row.get("predicted_class"), -1)
        conf = to_float(row.get("confidence"), 0.0)
        if name and pred >= 0:
            mapping[normalize_key(name)] = (pred, conf)
    return mapping


def analyze(
    rows: list[dict[str, str]],
    gt_map: dict[str, int],
    py_map: dict[str, tuple[int, float]],
    normal_label: int,
) -> dict[str, Any]:
    cv_ms_list: list[float] = []
    dl_ms_list: list[float] = []
    cv_ok = 0
    dl_ok = 0
    dl_review = 0

    cv_miss_dl_defect: list[tuple[str, int, float]] = []
    cv_hit_dl_normal: list[tuple[str, int, int, float]] = []
    review_items: list[tuple[str, int, float]] = []

    gt_total = 0
    gt_correct = 0
    class_total: dict[int, int] = defaultdict(int)
    class_correct: dict[int, int] = defaultdict(int)
    wrong_items: list[tuple[str, int, int, float, int]] = []

    py_compared = 0
    py_matched = 0
    conf_diffs: list[float] = []

    for row in rows:
        name = (row.get("file_name") or "").strip()
        key = normalize_key(name)
        s_cv = to_int(row.get("success"), 0) == 1
        s_dl = to_int(row.get("dl_success"), 0) == 1
        defect_cnt = to_int(row.get("defect_count"), 0)
        cv_ms = to_float(row.get("cv_ms"), 0.0)
        dl_label = to_int(row.get("dl_label"), -1)
        dl_conf = to_float(row.get("dl_confidence"), 0.0)
        is_review = to_int(row.get("dl_review"), 0) == 1
        dl_ms = to_float(row.get("dl_ms"), 0.0)

        if s_cv:
            cv_ok += 1
            cv_ms_list.append(cv_ms)
        if s_dl:
            dl_ok += 1
            dl_ms_list.append(dl_ms)
            if is_review:
                dl_review += 1
                review_items.append((name, dl_label, dl_conf))

            if s_cv:
                if defect_cnt == 0 and dl_label != normal_label:
                    cv_miss_dl_defect.append((name, dl_label, dl_conf))
                if defect_cnt > 0 and dl_label == normal_label:
                    cv_hit_dl_normal.append((name, defect_cnt, dl_label, dl_conf))

            if key in gt_map:
                actual = gt_map[key]
                gt_total += 1
                class_total[actual] += 1
                if dl_label == actual:
                    gt_correct += 1
                    class_correct[actual] += 1
                else:
                    wrong_items.append((name, actual, dl_label, dl_conf, defect_cnt))

            if key in py_map:
                py_label, py_conf = py_map[key]
                py_compared += 1
                if py_label == dl_label:
                    py_matched += 1
                conf_diffs.append(abs(py_conf - dl_conf))

    cv_stats = timing_stats(cv_ms_list)
    dl_stats = timing_stats(dl_ms_list)
    dl_steady_stats = timing_stats(dl_ms_list[1:] if len(dl_ms_list) > 1 else dl_ms_list)
    avg_total = cv_stats["avg"] + (dl_steady_stats["avg"] if dl_ok else 0.0)
    est_fps = (1000.0 / avg_total) if avg_total > 0 else 0.0

    return {
        "total": len(rows),
        "cv_ok": cv_ok,
        "dl_ok": dl_ok,
        "dl_review": dl_review,
        "cv_stats": cv_stats,
        "dl_stats": dl_stats,
        "dl_steady_stats": dl_steady_stats,
        "est_fps": est_fps,
        "cv_miss_dl_defect": cv_miss_dl_defect,
        "cv_hit_dl_normal": cv_hit_dl_normal,
        "review_items": sorted(review_items, key=lambda x: x[2]),
        "gt_total": gt_total,
        "gt_correct": gt_correct,
        "class_total": dict(sorted(class_total.items())),
        "class_correct": dict(sorted(class_correct.items())),
        "wrong_items": wrong_items,
        "py_compared": py_compared,
        "py_matched": py_matched,
        "max_conf_diff": max(conf_diffs) if conf_diffs else 0.0,
        "avg_conf_diff": (sum(conf_diffs) / len(conf_diffs)) if conf_diffs else 0.0,
    }


def build_markdown_report(summary_path: Path, gt_csv: Path | None, py_csv: Path | None, stats: dict[str, Any]) -> str:
    lines = [
        "# C++ Inspection Summary Report",
        "",
        f"- **summary.csv:** `{summary_path}`",
        f"- **총 이미지:** `{stats['total']}` (CV 성공 `{stats['cv_ok']}`, ONNX 성공 `{stats['dl_ok']}`)",
        "",
        "## 1. 처리 시간",
        "",
        "| 구간 | 평균 (ms) | 최소 (ms) | P95 (ms) | 최대 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| OpenCV (`cv_ms`) | {stats['cv_stats']['avg']:.2f} | {stats['cv_stats']['min']:.2f} | {stats['cv_stats']['p95']:.2f} | {stats['cv_stats']['max']:.2f} |",
        f"| ONNX 전체 (`dl_ms`) | {stats['dl_stats']['avg']:.2f} | {stats['dl_stats']['min']:.2f} | {stats['dl_stats']['p95']:.2f} | {stats['dl_stats']['max']:.2f} |",
        f"| ONNX 워밍업 제외 | {stats['dl_steady_stats']['avg']:.2f} | {stats['dl_steady_stats']['min']:.2f} | {stats['dl_steady_stats']['p95']:.2f} | {stats['dl_steady_stats']['max']:.2f} |",
        "",
        f"- **추정 처리량 (워밍업 제외 합산):** `{stats['est_fps']:.2f} FPS`",
        "",
        "## 2. 상호 보완 & 재검토",
        "",
        f"- **ONNX 재검토(`dl_review=1`):** `{len(stats['review_items'])}`건",
        f"- **CV=0 & ONNX 불량:** `{len(stats['cv_miss_dl_defect'])}`건",
        f"- **CV>0 & ONNX 정상:** `{len(stats['cv_hit_dl_normal'])}`건",
    ]

    if stats["cv_miss_dl_defect"]:
        lines.extend(["", "### CV=0 & ONNX 불량 (상위 10건)", "", "| 파일명 | ONNX 라벨 | Confidence |", "| :--- | :---: | :---: |"])
        for name, label, conf in stats["cv_miss_dl_defect"][:10]:
            lines.append(f"| `{name}` | `{label}` | `{conf:.4f}` |")

    if stats["gt_total"] > 0:
        acc = stats["gt_correct"] / stats["gt_total"]
        lines.extend(
            [
                "",
                "## 3. 정답 CSV 대조 (C++ ONNX)",
                "",
                f"- **기준 CSV:** `{gt_csv}`",
                f"- **정확도:** **{stats['gt_correct']} / {stats['gt_total']} ({acc:.4f})**",
                "",
                "| 라벨 | 일치 / 전체 | Recall |",
                "| :---: | :---: | :---: |",
            ]
        )
        for label, tot in stats["class_total"].items():
            cor = stats["class_correct"].get(label, 0)
            lines.append(f"| `{label}` | {cor} / {tot} | {cor / tot:.4f} |")

        if stats["wrong_items"]:
            lines.extend(["", "### 오답 목록", "", "| 파일명 | 실제 → 예측 | Confidence | CV 결함 수 |", "| :--- | :---: | :---: | :---: |"])
            for name, actual, pred, conf, defect_cnt in stats["wrong_items"]:
                lines.append(f"| `{name}` | `{actual} → {pred}` | `{conf:.4f}` | `{defect_cnt}` |")

    if stats["py_compared"] > 0:
        agree = stats["py_matched"] / stats["py_compared"]
        lines.extend(
            [
                "",
                "## 4. Python ↔ C++ ONNX 교차 비교",
                "",
                f"- **기준 CSV:** `{py_csv}`",
                f"- **예측 라벨 일치율:** **{stats['py_matched']} / {stats['py_compared']} ({agree:.4f})**",
                f"- **신뢰도 차이:** 평균 `{stats['avg_conf_diff']:.6f}`, 최대 `{stats['max_conf_diff']:.6f}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not args.summary.is_file():
        raise FileNotFoundError(f"summary.csv가 없습니다: {args.summary}")

    rows = read_csv_rows(args.summary)
    gt_map = load_ground_truth(args.gt_csv)
    py_map = load_python_predictions(args.py_csv)
    stats = analyze(rows, gt_map, py_map, args.normal_label)

    report_md = build_markdown_report(args.summary, args.gt_csv, args.py_csv, stats)
    report_path = args.report or args.summary.with_name("report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"리포트 저장 완료: {report_path}")


if __name__ == "__main__":
    main()
