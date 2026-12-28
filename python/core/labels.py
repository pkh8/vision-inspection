"""결함 클래스 라벨 매핑 정의."""

LABEL_TO_INDEX: dict[int, int] = {
    1: 0,
    3: 1,
    4: 2,
    6: 3,
}

INDEX_TO_LABEL: dict[int, int] = {
    index: label for label, index in LABEL_TO_INDEX.items()
}

LABEL_NAMES: dict[int, str] = {
    1: "Defect_1",
    3: "Defect_3",
    4: "Defect_4",
    6: "Normal",
}

# 학습에서 제외하고 리뷰/수동 분류 큐로 분리할 초희귀 라벨
REVIEW_LABELS: tuple[int, ...] = (2, 5)

NUM_CLASSES: int = len(LABEL_TO_INDEX)


def validate_label_map(label_map: dict[int, int]) -> None:
    """외부 주입 label_map이 0..N-1 연속 인덱스를 쓰는지 검증한다."""
    if not label_map:
        raise ValueError("label_map이 비어 있습니다.")

    indices = sorted(label_map.values())
    expected = list(range(len(label_map)))
    if indices != expected:
        raise ValueError(
            f"label_map 인덱스는 0..{len(label_map) - 1} 연속이어야 합니다. 현재: {indices}"
        )