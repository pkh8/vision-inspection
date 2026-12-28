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

from python.core.labels import LABEL_TO_INDEX
from python.core.model_factory import build_resnet18_classifier, create_train_transforms
from python.training.dataset import CarinthiaDataset
from python.training.trainer import (
    build_optimizer,
    build_weighted_sampler,
    compute_class_weights,
    evaluate_detailed,
    save_checkpoint,
    set_layer4_trainable,
    train_one_epoch,
)


@dataclass
class TrainingConfig:
    """학습 하이퍼파라미터, 불균형 보정, 미세조정 및 저장 경로 설정."""

    # 고정/기본 규격
    image_size: int = 480
    batch_size: int = 8
    num_workers: int = 0
    random_seed: int | None = 50
    label_map: dict[int, int] = field(default_factory=lambda: dict(LABEL_TO_INDEX))

# 튜닝 대상 파라미터
    epochs: int = 30                        # 전체 학습 반복 횟수; train_loader 루프 상한이자 조기 종료가 없으면 최대 도달 에폭
    learning_rate: float = 1e-4             # 분류 헤드(fc)용 AdamW 학습률; build_optimizer()의 head_lr로 전달
    backbone_lr: float = 2e-5               # layer4 미세조정용 낮은 학습률; 언프리즈 시 별도 파라미터 그룹에 적용
    unfreeze_layer4_epoch: int = 5          # layer4를 여는 에폭(0=초기 해제, epochs+1=사실상 고정); 도달 시 옵티마이저·스케줄러 재구성
    weight_decay: float = 1e-4              # AdamW L2 정규화 강도; fc·layer4 파라미터 그룹에 공통 적용
    label_smoothing: float = 0.05           # 정답 원-핫을 완만하게 깎아 과확신 억제; CrossEntropyLoss에 전달
    class_weight_power: float = 0.5         # 클래스 가중치 완화 지수(0=균등, 0.5=sqrt, 1=역빈도); use_weighted_sampler=True면 0으로 무시
    max_class_weight: float = 5.0           # 소수 클래스 가중치 폭주 방지 상한(및 하한 역수 클리핑); compute_class_weights()에서 적용
    use_weighted_sampler: bool = False      # True면 WeightedRandomSampler로 소수 클래스 과표집; 손실 가중치와 중복 방지용
    lr_scheduler: str = "cosine"            # 학습률 감쇠 방식("none" | "cosine"); _build_scheduler()에서 CosineAnnealingLR 생성
    min_lr: float = 1e-6                    # 코사인 스케줄러 하한(eta_min); 후반 에폭 학습률 붕괴 방지
    grad_clip_norm: float = 1.0             # 기울기 노름 클리핑 상한(0이면 비활성); train_one_epoch()에서 언프리즈·가중치 급변 완화
    early_stopping_patience: int = 8        # selection_score 미개선 허용 에폭 수(0=비활성); 초과 시 학습 루프 조기 종료
    macro_f1_weight: float = 0.7            # 체크포인트 선정 점수에서 Macro-F1 비중; evaluate_detailed()에서 정규화해 반영
    min_recall_weight: float = 0.3          # 체크포인트 선정 점수에서 클래스별 최저 Recall 비중; 소수 클래스 붕괴 방지
    confidence_threshold: float = 0.75      # 검증/운영 신뢰도 기준선; max softmax 확률 미만 비율(low_conf_ratio) 집계 및 HOLD 분기 기준

    # 경로 및 실험 격리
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
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainingConfig, t_max: int):
    if cfg.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(t_max, 1),
            eta_min=cfg.min_lr,
        )
    return None


def main(config: TrainingConfig | None = None) -> None:
    cfg = config if config is not None else TrainingConfig()
    set_seed(cfg.random_seed)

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

    print(f"학습 데이터: {len(train_dataset)} | 검증 데이터: {len(val_dataset)}")

    if cfg.use_weighted_sampler:
        sampler = build_weighted_sampler(train_dataset)
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        effective_weight_power = 0.0
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        effective_weight_power = cfg.class_weight_power

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_resnet18_classifier(
        num_classes=cfg.num_classes,
        pretrained=True,
        freeze_backbone=True,
    ).to(device)

    layer4_unfrozen = cfg.unfreeze_layer4_epoch <= 1
    set_layer4_trainable(model, unfreeze_layer4=layer4_unfrozen)

    class_weights = compute_class_weights(
        dataset=train_dataset,
        num_classes=num_classes if (num_classes := cfg.num_classes) else 1,
        device=device,
        power=effective_weight_power,
        max_weight=cfg.max_class_weight,
    )
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.label_smoothing,
    )
    val_criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(
        model=model,
        head_lr=cfg.learning_rate,
        backbone_lr=cfg.backbone_lr,
        weight_decay=cfg.weight_decay,
        layer4_unfrozen=layer4_unfrozen,
    )
    scheduler = _build_scheduler(optimizer, cfg, t_max=cfg.epochs)

    print(f"클래스 가중치(power={effective_weight_power}): {[round(float(x), 4) for x in class_weights.cpu()]}")

    best_selection_score = -1.0
    best_accuracy = 0.0
    epochs_without_improve = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, cfg.epochs + 1):
        if (not layer4_unfrozen) and epoch >= cfg.unfreeze_layer4_epoch:
            layer4_unfrozen = True
            set_layer4_trainable(model, unfreeze_layer4=True)
            optimizer = build_optimizer(
                model=model,
                head_lr=cfg.learning_rate,
                backbone_lr=cfg.backbone_lr,
                weight_decay=cfg.weight_decay,
                layer4_unfrozen=True,
            )
            scheduler = _build_scheduler(optimizer, cfg, t_max=cfg.epochs - epoch + 1)
            print(f"[Epoch {epoch:02d}] layer4 미세조정 활성화 (backbone_lr={cfg.backbone_lr})")

        train_loss, train_acc = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        if scheduler is not None:
            scheduler.step()

        val_metrics = evaluate_detailed(
            model=model,
            data_loader=val_loader,
            criterion=val_criterion,
            num_classes=cfg.num_classes,
            device=device,
            conf_threshold=cfg.confidence_threshold,
            macro_f1_weight=cfg.macro_f1_weight,
            min_recall_weight=cfg.min_recall_weight,
        )

        score = float(val_metrics["selection_score"])
        val_acc = float(val_metrics["acc"])
        per_class = val_metrics["per_class"]  # type: ignore[assignment]

        print(
            f"[{epoch:02d}/{cfg.epochs:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_acc:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} min_rec={val_metrics['min_recall']:.4f} "
            f"score={score:.4f} low_conf={val_metrics['low_conf_ratio']:.3f} | "
            f"rec(1/3/4/6)="
            f"{per_class.get('1', {}).get('recall', 0):.2f}/"
            f"{per_class.get('3', {}).get('recall', 0):.2f}/"
            f"{per_class.get('4', {}).get('recall', 0):.2f}/"
            f"{per_class.get('6', {}).get('recall', 0):.2f}"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, **val_metrics})

        if score > best_selection_score:
            best_selection_score = score
            best_accuracy = max(best_accuracy, val_acc)
            epochs_without_improve = 0
            save_checkpoint(
                checkpoint_path=cfg.model_path,
                model=model,
                num_classes=cfg.num_classes,
                image_size=cfg.image_size,
                best_val_accuracy=best_accuracy,
                best_selection_score=best_selection_score,
                label_map=cfg.label_map,
                val_metrics=val_metrics,
            )
            print(f"  -> 최고 모델 저장: {cfg.model_path} (score={best_selection_score:.4f})")
        else:
            epochs_without_improve += 1

        if cfg.early_stopping_patience > 0 and epochs_without_improve >= cfg.early_stopping_patience:
            print(f"조기 종료 발동 (epoch={epoch}, patience={cfg.early_stopping_patience})")
            break

    metrics_path = cfg.model_path.with_suffix(".metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": cfg.run_name,
                "best_selection_score": best_selection_score,
                "best_val_accuracy": best_accuracy,
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"학습 완료 | best_score={best_selection_score:.4f} | best_acc={best_accuracy:.4f}")
    print(f"메트릭 저장: {metrics_path}")


if __name__ == "__main__":
    main()