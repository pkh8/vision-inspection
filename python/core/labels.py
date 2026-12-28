"""결함 클래스 라벨 매핑 및 변환기."""

from dataclasses import dataclass

LABEL_TO_INDEX: dict[int, int] = {
    1: 0,
    3: 1,
    4: 2,
    6: 3,
}

INDEX_TO_LABEL: dict[int, int] = {index: label for label, index in LABEL_TO_INDEX.items()}

LABEL_NAMES: dict[int, str] = {
    1: "Defect_1",
    3: "Defect_3",
    4: "Defect_4",
    6: "Normal",
}

REVIEW_LABELS: tuple[int, ...] = (2, 5)
NUM_CLASSES: int = len(LABEL_TO_INDEX)


@dataclass(frozen=True)
class LabelMapper:
    """원본 라벨 ↔ 학습 인덱스 양방향 매핑을 캡슐화한다."""

    to_index: dict[int, int]

    def __post_init__(self) -> None:
        if not self.to_index:
            raise ValueError("label_map이 비어 있습니다.")
        indices = sorted(self.to_index.values())
        expected = list(range(len(self.to_index)))
        if indices != expected:
            raise ValueError(
                f"label_map 인덱스는 0..{len(self.to_index) - 1} 연속이어야 합니다. 현재: {indices}"
            )

    @classmethod
    def default(cls) -> "LabelMapper":
        """기본 4-클래스 라벨 매핑으로 LabelMapper를 생성한다."""
        return cls(dict(LABEL_TO_INDEX))

    @property
    def to_label(self) -> dict[int, int]:
        return {idx: label for label, idx in self.to_index.items()}

    @property
    def num_classes(self) -> int:
        return len(self.to_index)

    def encode(self, raw_label: int) -> int | None:
        return self.to_index.get(raw_label)

    def decode(self, class_idx: int) -> int:
        return self.to_label.get(class_idx, class_idx)