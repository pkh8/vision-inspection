"""결함 클래스 라벨 매핑 정의."""

LABEL_TO_INDEX: dict[int, int] = {
    1: 0,
    3: 1,
    4: 2,
}

INDEX_TO_LABEL: dict[int, int] = {
    index: label for label, index in LABEL_TO_INDEX.items()
}