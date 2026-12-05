"""ResNet18 결함 분류 학습 진입점."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import CarinthiaDataset
from python.core.labels import LABEL_TO_INDEX
from python.core.model_factory import build_resnet18_classifier, create_train_transforms
from trainer import compute_class_weights, evaluate, save_checkpoint, train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrainingConfig:
    """학습 실행 및 경로 설정."""

    image_size: int = 480
    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 1e-4
    num_workers: int = 0
    random_seed: int | None = None
    label_map: dict[int, int] = field(default_factory=lambda: dict(LABEL_TO_INDEX))
    train_csv: Path = PROJECT_ROOT / "data" / "sample" / "splits" / "roi_train.csv"
    val_csv: Path = PROJECT_ROOT / "data" / "sample" / "splits" / "val.csv"
    dataset_root: Path = PROJECT_ROOT / "data" / "sample"
    val_dataset_root: Path = PROJECT_ROOT / "data" / "sample" / "data" / "images"
    train_roi_dir: Path | None = PROJECT_ROOT / "data" / "sample" / "data" / "train_rois"
    model_path: Path = PROJECT_ROOT / "models" / "defect_resnet18_480.pth"

    @property
    def num_classes(self) -> int:
        return len(self.label_map)


def main(config: TrainingConfig | None = None) -> None:
    """설정을 바탕으로 학습과 검증을 실행한다."""
    cfg = config if config is not None else TrainingConfig()

    if cfg.random_seed is not None:
        torch.manual_seed(cfg.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    train_transform, val_transform = create_train_transforms(cfg.image_size)

    train_roi_dir = (
        cfg.train_roi_dir
        if cfg.train_roi_dir is not None and cfg.train_roi_dir.exists()
        else None
    )

    train_dataset = CarinthiaDataset(
        csv_path=cfg.train_csv,
        dataset_root=cfg.dataset_root,
        transform=train_transform,
        roi_dir=train_roi_dir,
        label_map=cfg.label_map,
    )
    val_dataset = CarinthiaDataset(
        csv_path=cfg.val_csv,
        dataset_root=cfg.val_dataset_root,
        transform=val_transform,
        label_map=cfg.label_map,
    )

    print("학습 데이터:", len(train_dataset))
    print("검증 데이터:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model = build_resnet18_classifier(
        num_classes=cfg.num_classes,
        pretrained=True,
        freeze_backbone=True,
    ).to(device)

    class_weights = compute_class_weights(
        dataset=train_dataset,
        num_classes=cfg.num_classes,
        device=device,
    )
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=cfg.learning_rate,
    )

    best_accuracy = 0.0

    for epoch in range(cfg.epochs):
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_accuracy = evaluate(
            model=model,
            data_loader=val_loader,
            criterion=val_criterion,
            device=device,
        )

        print(
            f"[{epoch + 1:02d}/{cfg.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(
                checkpoint_path=cfg.model_path,
                model=model,
                num_classes=cfg.num_classes,
                image_size=cfg.image_size,
                best_val_accuracy=best_accuracy,
            )
            print("최고 모델 저장:", cfg.model_path)

    print("학습 완료. 최고 검증 정확도:", best_accuracy)


if __name__ == "__main__":
    main()
