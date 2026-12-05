"""ResNet18 분류 모델 학습 및 검증 실행 모듈."""

from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import CarinthiaDataset


def compute_class_weights(
    dataset: CarinthiaDataset,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """클래스 빈도 역수 기반으로 손실 가중치를 계산한다."""
    labels = [sample["label"] for sample in dataset.samples]
    counts = Counter(labels)

    weights = [
        1.0 / counts.get(class_index, 1)
        for class_index in range(num_classes)
    ]
    class_weights = torch.tensor(weights, dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * num_classes
    return class_weights.to(device)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """1개 에폭 동안 학습을 수행하고 평균 손실과 정확도를 반환한다."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    if total == 0:
        return 0.0, 0.0

    return running_loss / total, correct / total


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """검증 데이터셋의 평균 손실과 정확도를 계산한다."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        return 0.0, 0.0

    return total_loss / total, correct / total


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    num_classes: int,
    image_size: int,
    best_val_accuracy: float,
) -> None:
    """최고 성능 체크포인트를 저장한다."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_count": num_classes,
            "image_size": image_size,
            "best_val_accuracy": best_val_accuracy,
        },
        checkpoint_path,
    )