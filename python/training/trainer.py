"""ResNet18 분류 모델 학습, 평가, 체크포인트 저장을 담당하는 객체 모듈."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from python.core.labels import LabelMapper
from python.training.dataset import CarinthiaDataset


@dataclass(frozen=True)
class EvaluationWeights:
    """체크포인트 선정 점수용 지표 가중치."""

    macro_f1: float = 0.7
    min_recall: float = 0.3

    def score(self, macro_f1: float, min_recall: float) -> float:
        total = max(self.macro_f1 + self.min_recall, 1e-6)
        return (self.macro_f1 * macro_f1 + self.min_recall * min_recall) / total


class MetricsEvaluator:
    """혼동행렬 기반 분류 지표 및 체크포인트 선정 점수를 계산한다."""

    def __init__(
        self,
        num_classes: int,
        conf_threshold: float = 0.75,
        weights: EvaluationWeights | None = None,
        label_mapper: LabelMapper | None = None,
    ) -> None:
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.weights = weights or EvaluationWeights()
        self.label_mapper = label_mapper or LabelMapper.default()

    def evaluate(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> dict[str, Any]:
        """손실, 정확도, Macro-F1, 최저 Recall, 혼동행렬을 산출한다."""
        model.eval()
        total_loss = 0.0
        total = 0
        low_conf = 0
        conf_mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                total_loss += float(loss.item()) * images.size(0)
                total += int(labels.size(0))

                probs = torch.softmax(outputs, dim=1)
                confs, preds = probs.max(dim=1)
                low_conf += int((confs < self.conf_threshold).sum().item())

                for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                    conf_mat[t, p] += 1

        if total == 0:
            return {
                "loss": 0.0,
                "acc": 0.0,
                "macro_f1": 0.0,
                "min_recall": 0.0,
                "selection_score": 0.0,
                "low_conf_ratio": 0.0,
                "confusion_matrix": conf_mat.tolist(),
                "per_class": {},
            }

        recalls: list[float] = []
        f1s: list[float] = []
        per_class: dict[str, dict[str, float | int]] = {}

        for c in range(self.num_classes):
            tp = float(conf_mat[c, c])
            fp = float(conf_mat[:, c].sum() - tp)
            fn = float(conf_mat[c, :].sum() - tp)
            support = int(conf_mat[c, :].sum())

            recall = tp / max(tp + fn, 1.0)
            precision = tp / max(tp + fp, 1.0)
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            recalls.append(recall)
            f1s.append(f1)

            raw_label = self.label_mapper.decode(c)
            per_class[str(raw_label)] = {
                "support": support,
                "tp": int(tp),
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f1": round(f1, 4),
            }

        acc = float(np.trace(conf_mat)) / total
        macro_f1 = float(np.mean(f1s))
        min_recall = float(np.min(recalls))

        return {
            "loss": total_loss / total,
            "acc": acc,
            "macro_f1": macro_f1,
            "min_recall": min_recall,
            "selection_score": self.weights.score(macro_f1, min_recall),
            "low_conf_ratio": low_conf / total,
            "confusion_matrix": conf_mat.tolist(),
            "per_class": per_class,
        }


class CheckpointManager:
    """최고 성능 체크포인트 저장을 관리한다."""

    def __init__(self, checkpoint_path: Path, image_size: int, label_mapper: LabelMapper) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.image_size = image_size
        self.label_mapper = label_mapper

    def save(
        self,
        model: nn.Module,
        best_val_accuracy: float,
        best_selection_score: float,
        val_metrics: dict[str, Any],
    ) -> None:
        """체크포인트와 평가 메타데이터를 저장한다."""
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_count": self.label_mapper.num_classes,
                "image_size": self.image_size,
                "label_map": dict(self.label_mapper.to_index),
                "best_val_accuracy": best_val_accuracy,
                "best_selection_score": best_selection_score,
                "val_metrics": val_metrics,
            },
            self.checkpoint_path,
        )


@dataclass(frozen=True)
class FitConfig:
    """에폭 루프에 필요한 설정."""

    epochs: int
    head_lr: float
    backbone_lr: float
    weight_decay: float
    unfreeze_layer4_epoch: int
    lr_scheduler: str = "cosine"
    min_lr: float = 1e-6
    grad_clip_norm: float = 0.0
    early_stopping_patience: int = 0


@dataclass
class FitResult:
    """학습 결과 요약."""

    best_selection_score: float
    best_val_accuracy: float
    history: list[dict[str, object]]


class ResNetTrainer:
    """가중치 계산, 옵티마이저/언프리즈, 학습 루프를 담당한다."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        evaluator: MetricsEvaluator,
        checkpoint_manager: CheckpointManager,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.evaluator = evaluator
        self.checkpoint_manager = checkpoint_manager

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_criterion: nn.Module,
        val_criterion: nn.Module,
        cfg: FitConfig,
    ) -> FitResult:
        """에폭 루프를 실행한다. 점수가 오르면 저장하고, 정체되면 조기 종료한다."""
        unfrozen = cfg.unfreeze_layer4_epoch <= 1
        self.set_layer4_trainable(unfrozen)
        optimizer, scheduler = self._build_optimization(cfg, unfrozen, t_max=cfg.epochs)

        result = FitResult(best_selection_score=-1.0, best_val_accuracy=0.0, history=[])
        stagnant_epochs = 0

        for epoch in range(1, cfg.epochs + 1):
            if not unfrozen and epoch >= cfg.unfreeze_layer4_epoch:
                unfrozen = True
                self.set_layer4_trainable(True)
                optimizer, scheduler = self._build_optimization(cfg, True, t_max=cfg.epochs - epoch + 1)
                print(f"[Epoch {epoch:02d}] layer4 미세조정 활성화 (backbone_lr={cfg.backbone_lr})")

            train_loss, train_acc = self.train_one_epoch(
                train_loader, train_criterion, optimizer, cfg.grad_clip_norm
            )
            if scheduler is not None:
                scheduler.step()

            val_metrics = self.evaluator.evaluate(self.model, val_loader, val_criterion, self.device)
            self._log_epoch(epoch, cfg.epochs, train_loss, train_acc, val_metrics)
            result.history.append(
                {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, **val_metrics}
            )

            score = float(val_metrics["selection_score"])
            if score > result.best_selection_score:
                result.best_selection_score = score
                result.best_val_accuracy = max(result.best_val_accuracy, float(val_metrics["acc"]))
                stagnant_epochs = 0
                self.checkpoint_manager.save(
                    self.model, result.best_val_accuracy, score, val_metrics
                )
                print(f"  -> 최고 모델 저장: {self.checkpoint_manager.checkpoint_path} (score={score:.4f})")
            else:
                stagnant_epochs += 1

            if cfg.early_stopping_patience > 0 and stagnant_epochs >= cfg.early_stopping_patience:
                print(f"조기 종료 발동 (epoch={epoch}, patience={cfg.early_stopping_patience})")
                break

        return result

    def _build_optimization(self, cfg: FitConfig, layer4_unfrozen: bool, t_max: int):
        """옵티마이저와 스케줄러를 함께 생성한다."""
        optimizer = self.build_optimizer(cfg.head_lr, cfg.backbone_lr, cfg.weight_decay, layer4_unfrozen)
        scheduler = None
        if cfg.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(t_max, 1), eta_min=cfg.min_lr
            )
        return optimizer, scheduler

    @staticmethod
    def _log_epoch(
        epoch: int,
        total_epochs: int,
        train_loss: float,
        train_acc: float,
        metrics: dict[str, Any],
    ) -> None:
        per_class = metrics["per_class"]
        labels = "/".join(per_class)
        recalls = "/".join(f"{item['recall']:.2f}" for item in per_class.values())
        print(
            f"[{epoch:02d}/{total_epochs:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={metrics['loss']:.4f} val_acc={metrics['acc']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} min_rec={metrics['min_recall']:.4f} "
            f"score={metrics['selection_score']:.4f} low_conf={metrics['low_conf_ratio']:.3f} | "
            f"rec({labels})={recalls}"
        )

    @staticmethod
    def compute_class_weights(
        dataset: CarinthiaDataset,
        num_classes: int,
        device: torch.device,
        power: float = 0.5,
        max_weight: float = 4.0,
    ) -> torch.Tensor:
        """클래스 빈도 기반 완화 가중치 계산 (평균 1.0 정규화 + 상한 클리핑)."""
        counts = Counter(dataset.get_labels())
        if power <= 0.0:
            weights = np.ones(num_classes, dtype=np.float32)
        else:
            total = float(sum(counts.values()))
            raw = np.array(
                [(total / max(counts.get(i, 1), 1)) ** power for i in range(num_classes)],
                dtype=np.float32,
            )
            mean_val = float(raw.mean()) if raw.mean() > 0 else 1.0
            weights = np.clip(raw / mean_val, 1.0 / max_weight, max_weight)
        return torch.tensor(weights, dtype=torch.float32, device=device)

    @staticmethod
    def build_weighted_sampler(dataset: CarinthiaDataset) -> WeightedRandomSampler:
        """소수 클래스 과표집용 WeightedRandomSampler를 생성한다."""
        labels = dataset.get_labels()
        counts = Counter(labels)
        per_class = {cls_idx: 1.0 / max(cnt, 1) for cls_idx, cnt in counts.items()}
        sample_weights = [per_class[lbl] for lbl in labels]
        return WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )

    def set_layer4_trainable(self, unfreeze_layer4: bool) -> None:
        """분류 헤드(fc)는 유지하고, 지정 시점부터 layer4만 미세조정 대상으로 연다."""
        for name, param in self.model.named_parameters():
            if name.startswith("fc."):
                param.requires_grad = True
            elif name.startswith("layer4."):
                param.requires_grad = unfreeze_layer4
            else:
                param.requires_grad = False

    def build_optimizer(
        self,
        head_lr: float,
        backbone_lr: float,
        weight_decay: float,
        layer4_unfrozen: bool,
    ) -> torch.optim.Optimizer:
        """헤드/백본 분리 학습률을 적용한 AdamW 옵티마이저를 생성한다."""
        groups: list[dict[str, Any]] = [
            {
                "params": [p for p in self.model.fc.parameters() if p.requires_grad],
                "lr": head_lr,
                "weight_decay": weight_decay,
            }
        ]
        if layer4_unfrozen and hasattr(self.model, "layer4"):
            layer4_params = [p for p in self.model.layer4.parameters() if p.requires_grad]
            if layer4_params:
                groups.append(
                    {
                        "params": layer4_params,
                        "lr": backbone_lr,
                        "weight_decay": weight_decay,
                    }
                )
        return torch.optim.AdamW(groups)

    def train_one_epoch(
        self,
        data_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        grad_clip_norm: float = 0.0,
    ) -> tuple[float, float]:
        """1개 에폭 학습 후 평균 손실과 정확도를 반환한다."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in data_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            if grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip_norm)

            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))

        if total == 0:
            return 0.0, 0.0
        return running_loss / total, correct / total