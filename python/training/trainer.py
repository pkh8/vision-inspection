"""ResNet18 분류 모델 학습 및 검증 실행 모듈."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from python.core.labels import INDEX_TO_LABEL
from python.training.dataset import CarinthiaDataset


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


def build_weighted_sampler(dataset: CarinthiaDataset) -> WeightedRandomSampler:
    """소수 클래스 과표집용 WeightedRandomSampler 생성."""
    labels = dataset.get_labels()
    counts = Counter(labels)
    per_class = {cls_idx: 1.0 / max(cnt, 1) for cls_idx, cnt in counts.items()}
    sample_weights = [per_class[lbl] for lbl in labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def set_layer4_trainable(model: nn.Module, unfreeze_layer4: bool) -> None:
    """분류 헤드(fc)는 유지하고, 지정 시점부터 layer4만 미세조정 대상으로 연다."""
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        elif name.startswith("layer4."):
            param.requires_grad = unfreeze_layer4
        else:
            param.requires_grad = False


def build_optimizer(
    model: nn.Module,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    layer4_unfrozen: bool,
) -> torch.optim.Optimizer:
    """헤드/백본 분리 학습률을 적용한 AdamW 옵티마이저 생성."""
    param_groups: list[dict[str, Any]] = [
        {
            "params": [p for p in model.fc.parameters() if p.requires_grad],
            "lr": head_lr,
            "weight_decay": weight_decay,
        }
    ]
    if layer4_unfrozen and hasattr(model, "layer4"):
        layer4_params = [p for p in model.layer4.parameters() if p.requires_grad]
        if layer4_params:
            param_groups.append(
                {
                    "params": layer4_params,
                    "lr": backbone_lr,
                    "weight_decay": weight_decay,
                }
            )
    return torch.optim.AdamW(param_groups)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float = 0.0,
) -> tuple[float, float]:
    """1개 에폭 학습 후 평균 손실과 정확도를 반환한다."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        if grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        optimizer.step()

        running_loss += float(loss.item()) * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += int(labels.size(0))

    if total == 0:
        return 0.0, 0.0

    return running_loss / total, correct / total


def evaluate_detailed(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
    device: torch.device,
    conf_threshold: float = 0.75,
    macro_f1_weight: float = 0.7,
    min_recall_weight: float = 0.3,
) -> dict[str, Any]:
    """손실, 정확도, Macro-F1, 최저 Recall, 혼동행렬을 산출한다."""
    model.eval()
    total_loss = 0.0
    total = 0
    low_conf = 0
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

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
            low_conf += int((confs < conf_threshold).sum().item())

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

    for c in range(num_classes):
        tp = float(conf_mat[c, c])
        fp = float(conf_mat[:, c].sum() - tp)
        fn = float(conf_mat[c, :].sum() - tp)
        support = int(conf_mat[c, :].sum())

        recall = tp / max(tp + fn, 1.0)
        precision = tp / max(tp + fp, 1.0)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        recalls.append(recall)
        f1s.append(f1)

        raw_label = INDEX_TO_LABEL.get(c, c)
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
    weight_sum = max(macro_f1_weight + min_recall_weight, 1e-6)
    selection_score = (macro_f1_weight * macro_f1 + min_recall_weight * min_recall) / weight_sum

    return {
        "loss": total_loss / total,
        "acc": acc,
        "macro_f1": macro_f1,
        "min_recall": min_recall,
        "selection_score": selection_score,
        "low_conf_ratio": low_conf / total,
        "confusion_matrix": conf_mat.tolist(),
        "per_class": per_class,
    }


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    num_classes: int,
    image_size: int,
    best_val_accuracy: float,
    best_selection_score: float,
    label_map: dict[int, int],
    val_metrics: dict[str, Any],
) -> None:
    """최고 성능 체크포인트와 평가 메타데이터를 저장한다."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_count": num_classes,
            "image_size": image_size,
            "label_map": label_map,
            "best_val_accuracy": best_val_accuracy,
            "best_selection_score": best_selection_score,
            "val_metrics": val_metrics,
        },
        checkpoint_path,
    )