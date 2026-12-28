"""학습된 ResNet18 체크포인트(.pth)를 ONNX와 C++ 연동용 메타데이터 JSON으로 내보낸다."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.core.labels import LABEL_NAMES, LABEL_TO_INDEX, LabelMapper
from python.core.model_factory import (
    build_resnet18_classifier,
    create_eval_transform,
    get_imagenet_normalization,
)
from python.inference.inference_config import InferenceConfig

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.pth"
INPUT_NAME = "input"
OUTPUT_NAME = "logits"


def parse_args() -> argparse.Namespace:
    """ONNX 내보내기 CLI 인자를 파싱한다."""
    parser = argparse.ArgumentParser(description="ResNet18 체크포인트를 ONNX 모델로 변환 및 검증")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="입력 .pth 체크포인트 경로")
    parser.add_argument("--output", type=Path, default=None, help="출력 .onnx 경로 (기본: 입력과 같은 폴더/이름)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 버전 (OpenCV DNN/ORT 호환 기본: 17)")
    parser.add_argument("--dynamic-batch", action="store_true", help="배치 차원(axis 0)을 동적으로 내보내기")
    parser.add_argument(
        "--threshold",
        type=float,
        default=InferenceConfig.confidence_threshold,
        help="메타데이터에 기록할 confidence 임계값",
    )
    parser.add_argument("--sample-image", type=Path, default=None, help="검증에 사용할 실제 이미지 경로 (선택)")
    parser.add_argument("--atol", type=float, default=1e-4, help="PyTorch vs ONNX 최대 허용 오차")
    return parser.parse_args()


def load_model_from_checkpoint(model_path: Path) -> tuple[torch.nn.Module, int, LabelMapper]:
    """체크포인트를 로드하고 eval 모드 모델, image_size, LabelMapper를 반환한다."""
    if not model_path.is_file():
        raise FileNotFoundError(f"체크포인트 파일이 없습니다: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"올바르지 않은 체크포인트 형식입니다: {model_path}")

    raw_label_map = checkpoint.get("label_map")
    label_map = (
        {int(k): int(v) for k, v in raw_label_map.items()}
        if isinstance(raw_label_map, dict)
        else dict(LABEL_TO_INDEX)
    )
    mapper = LabelMapper(label_map)

    image_size = int(checkpoint.get("image_size") or InferenceConfig.image_size)
    ckpt_class_count = checkpoint.get("class_count")
    if ckpt_class_count is not None and int(ckpt_class_count) != mapper.num_classes:
        raise ValueError(
            f"클래스 수 불일치: checkpoint={ckpt_class_count}, label_map={mapper.num_classes}"
        )

    model = build_resnet18_classifier(num_classes=mapper.num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, image_size, mapper


def build_dummy_input(image_size: int, sample_image: Path | None) -> torch.Tensor:
    """검증 및 트레이싱용 입력 텐서를 준비한다."""
    if sample_image is None:
        return torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    if not sample_image.is_file():
        raise FileNotFoundError(f"샘플 이미지가 없습니다: {sample_image}")

    transform = create_eval_transform(image_size)
    with Image.open(sample_image) as img:
        return transform(img.convert("RGB")).unsqueeze(0)


def export_to_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    opset: int,
    dynamic_batch: bool,
) -> None:
    """PyTorch 모델을 ONNX 파일로 내보낸다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "do_constant_folding": True,
    }
    if dynamic_batch:
        export_kwargs["dynamic_axes"] = {
            INPUT_NAME: {0: "batch"},
            OUTPUT_NAME: {0: "batch"},
        }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(output_path), **export_kwargs)


def verify_onnx_output(
    model: torch.nn.Module,
    onnx_path: Path,
    test_input: torch.Tensor,
    atol: float,
) -> dict[str, Any]:
    """PyTorch와 ONNX Runtime 출력(logits, softmax 확률) 오차를 비교한다."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return {"checked": False, "reason": "onnxruntime 미설치 (pip install onnxruntime)"}

    with torch.no_grad():
        pt_logits = model(test_input).cpu().numpy()
        pt_probs = torch.softmax(torch.from_numpy(pt_logits), dim=1).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run([OUTPUT_NAME], {INPUT_NAME: test_input.cpu().numpy()})[0]
    exp_logits = np.exp(ort_logits - np.max(ort_logits, axis=1, keepdims=True))
    ort_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    pt_pred = int(np.argmax(pt_probs[0]))
    ort_pred = int(np.argmax(ort_probs[0]))

    return {
        "checked": True,
        "passed": max_logit_diff <= atol and pt_pred == ort_pred,
        "atol": atol,
        "max_logit_diff": round(max_logit_diff, 8),
        "max_prob_diff": round(max_prob_diff, 8),
        "pytorch_pred_idx": pt_pred,
        "onnx_pred_idx": ort_pred,
    }


def save_metadata_json(
    output_path: Path,
    source_checkpoint: Path,
    image_size: int,
    mapper: LabelMapper,
    threshold: float,
    opset: int,
    dynamic_batch: bool,
    verification: dict[str, Any],
) -> Path:
    """C++ ONNX 검사기가 읽을 메타데이터 JSON을 저장한다."""
    mean, std = get_imagenet_normalization()
    meta_path = output_path.with_suffix(".json")
    payload = {
        "model_name": output_path.stem,
        "onnx_path": str(output_path),
        "source_checkpoint": str(source_checkpoint),
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
        "image_size": image_size,
        "dynamic_batch": dynamic_batch,
        "mean": mean,
        "std": std,
        "num_classes": mapper.num_classes,
        "label_map": {str(k): v for k, v in mapper.to_index.items()},
        "index_to_label": {str(k): v for k, v in mapper.to_label.items()},
        "label_names": {str(k): LABEL_NAMES.get(k, f"Class_{k}") for k in mapper.to_index},
        "confidence_threshold": threshold,
        "opset_version": opset,
        "verification": verification,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return meta_path


def main() -> None:
    args = parse_args()
    output_path = args.output or args.model.with_suffix(".onnx")

    print(f"체크포인트 로드: {args.model}")
    model, image_size, mapper = load_model_from_checkpoint(args.model)
    test_input = build_dummy_input(image_size, args.sample_image)

    print(f"ONNX export 시작: {output_path} (image_size={image_size}, opset={args.opset})")
    export_to_onnx(model, test_input, output_path, args.opset, args.dynamic_batch)

    verification = verify_onnx_output(model, output_path, test_input, args.atol)
    meta_path = save_metadata_json(
        output_path=output_path,
        source_checkpoint=args.model,
        image_size=image_size,
        mapper=mapper,
        threshold=args.threshold,
        opset=args.opset,
        dynamic_batch=args.dynamic_batch,
        verification=verification,
    )

    print(f"ONNX 저장 완료: {output_path}")
    print(f"메타데이터 저장 완료: {meta_path}")
    print(f"검증 결과: {verification}")


if __name__ == "__main__":
    main()
