"""ResNet18 결함 분류 학습 진입점."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from python.core.labels import LABEL_TO_INDEX, LabelMapper
from python.core.model_factory import build_resnet18_classifier, create_train_transforms
from python.training.dataset import CarinthiaDataset
from python.training.trainer import (
    CheckpointManager,
    EvaluationWeights,
    FitConfig,
    MetricsEvaluator,
    ResNetTrainer,
)


@dataclass
class TrainingConfig:
    """학습 하이퍼파라미터, 불균형 보정, 미세조정 및 저장 경로 설정."""

    image_size: int = 480
    batch_size: int = 8
    num_workers: int = 0
    random_seed: int | None = 50
    label_map: dict[int, int] = field(default_factory=lambda: dict(LABEL_TO_INDEX))

    epochs: int = 30
    learning_rate: float = 1e-4
    backbone_lr: float = 2e-5
    unfreeze_layer4_epoch: int = 5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5
    max_class_weight: float = 5.0
    use_weighted_sampler: bool = False
    lr_scheduler: str = "cosine"
    min_lr: float = 1e-6
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    macro_f1_weight: float = 0.7
    min_recall_weight: float = 0.3
    confidence_threshold: float = 0.75

    run_name: str = "exp_l4_sqrt_mcw6"
    train_csv: Path = PROJECT_ROOT / "data" / "sample" / "splits" / "train.csv"
    val_csv: Path = PROJECT_ROOT / "data" / "sample" / "splits" / "val.csv"
    dataset_root: Path = PROJECT_ROOT / "data" / "sample" / "images"
    val_dataset_root: Path = PROJECT_ROOT / "data" / "sample" / "images"
    train_roi_dir: Path | None = None
    output_dir: Path = PROJECT_ROOT / "models"
    base_checkpoint_name: str = "defect_resnet18_480_4cls.pth"

    @property
    def num_classes(self) -> int:
        return len(self.label_map)

    @property
    def model_path(self) -> Path:
        base = Path(self.base_checkpoint_name)
        if not self.run_name:
            return self.output_dir / base.name
        return self.output_dir / f"{base.stem}_{self.run_name}{base.suffix}"


def set_seed(seed: int | None) -> None:
    """재현성을 위해 Python/NumPy/PyTorch 시드를 고정한다."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_loaders(cfg: TrainingConfig, train_dataset, val_dataset, device: torch.device):
    """학습/검증 DataLoader와 손실에 적용할 클래스 가중치 지수를 반환한다."""
    common = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if cfg.use_weighted_sampler:
        # 샘플러로 보정하는 경우 손실 가중치는 적용하지 않는다.
        sampler = ResNetTrainer.build_weighted_sampler(train_dataset)
        train_loader = DataLoader(train_dataset, sampler=sampler, **common)
        power = 0.0
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, **common)
        power = cfg.class_weight_power
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_loader, val_loader, power


def _save_metrics(cfg: TrainingConfig, result) -> Path:
    """학습 이력을 모델 파일 옆에 JSON으로 저장한다."""
    metrics_path = cfg.model_path.with_suffix(".metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": cfg.run_name,
                "best_selection_score": result.best_selection_score,
                "best_val_accuracy": result.best_val_accuracy,
                "history": result.history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return metrics_path


def main(config: TrainingConfig | None = None) -> None:
    """학습에 필요한 객체를 조립하고 학습을 실행한다."""
    cfg = config or TrainingConfig()
    set_seed(cfg.random_seed)
    mapper = LabelMapper(cfg.label_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    train_transform, val_transform = create_train_transforms(cfg.image_size)
    roi_dir = (
        cfg.train_roi_dir
        if cfg.train_roi_dir is not None and cfg.train_roi_dir.is_dir()
        else None
    )

    train_dataset = CarinthiaDataset(
        csv_path=cfg.train_csv,
        dataset_root=cfg.dataset_root,
        transform=train_transform,
        roi_dir=roi_dir,
        label_map=cfg.label_map,
    )
    val_dataset = CarinthiaDataset(
        csv_path=cfg.val_csv,
        dataset_root=cfg.val_dataset_root,
        transform=val_transform,
        label_map=cfg.label_map,
    )
    print(f"학습 데이터: {len(train_dataset)} | 검증 데이터: {len(val_dataset)}")

    train_loader, val_loader, effective_power = _build_loaders(cfg, train_dataset, val_dataset, device)

    model = build_resnet18_classifier(
        num_classes=mapper.num_classes,
        pretrained=True,
        freeze_backbone=True,
    )
    evaluator = MetricsEvaluator(
        num_classes=mapper.num_classes,
        conf_threshold=cfg.confidence_threshold,
        weights=EvaluationWeights(cfg.macro_f1_weight, cfg.min_recall_weight),
        label_mapper=mapper,
    )
    ckpt_manager = CheckpointManager(cfg.model_path, cfg.image_size, mapper)
    trainer = ResNetTrainer(model, device, evaluator, ckpt_manager)

    class_weights = ResNetTrainer.compute_class_weights(
        train_dataset,
        mapper.num_classes,
        device,
        power=effective_power,
        max_weight=cfg.max_class_weight,
    )
    print(f"클래스 가중치(power={effective_power}): {[round(float(x), 4) for x in class_weights.cpu()]}")

    result = trainer.fit(
        train_loader,
        val_loader,
        train_criterion=nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing),
        val_criterion=nn.CrossEntropyLoss(),
        cfg=FitConfig(
            epochs=cfg.epochs,
            head_lr=cfg.learning_rate,
            backbone_lr=cfg.backbone_lr,
            weight_decay=cfg.weight_decay,
            unfreeze_layer4_epoch=cfg.unfreeze_layer4_epoch,
            lr_scheduler=cfg.lr_scheduler,
            min_lr=cfg.min_lr,
            grad_clip_norm=cfg.grad_clip_norm,
            early_stopping_patience=cfg.early_stopping_patience,
        ),
    )

    metrics_path = _save_metrics(cfg, result)
    print(f"학습 완료 | best_score={result.best_selection_score:.4f} | best_acc={result.best_val_accuracy:.4f}")
    print(f"메트릭 저장: {metrics_path}")


if __name__ == "__main__":
    main()