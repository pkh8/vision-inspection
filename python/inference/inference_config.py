from dataclasses import dataclass, field
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.core.labels import INDEX_TO_LABEL, LABEL_TO_INDEX


@dataclass
class InferenceConfig:
    """딥러닝 추론에 필요한 실행 설정."""

    # 학습된 모델 파일 경로
    model_path: Path

    # 추론할 이미지 목록 CSV
    predict_csv: Path

    # CSV의 상대 이미지 경로 기준 폴더
    dataset_root: Path

    # 모델 입력 이미지 크기
    image_size: int = 480

    # 학습에 사용된 라벨만 추론 대상으로 제한한다.
    # None이면 모든 라벨을 추론한다.
    allowed_labels: set[int] | None = field(
        default_factory=lambda: set(LABEL_TO_INDEX.keys())
    )

    # 이 값보다 낮으면 재검토로 처리한다.
    confidence_threshold: float = 0.82

    # "cuda", "cpu", 또는 None
    device: str | None = None

    # 모델 내부 클래스 번호와 원본 라벨의 매핑
    label_map_reverse: dict[int, int] = field(
        default_factory=lambda: dict(INDEX_TO_LABEL)
    )

    # 오답 이미지와 평가 결과를 저장할 폴더
    result_dir: Path | None = None