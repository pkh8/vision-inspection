"""전처리 변환과 ResNet18 모델 생성을 담당하는 모듈."""

from torch import nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


def get_imagenet_normalization() -> tuple[list[float], list[float]]:
    """ResNet18 사전학습 가중치 기준 정규화 평균과 표준편차를 반환한다."""
    weights = ResNet18_Weights.DEFAULT
    weight_transforms = weights.transforms()
    return list(weight_transforms.mean), list(weight_transforms.std)


def create_eval_transform(image_size: int) -> transforms.Compose:
    """검증 및 추론용 결정적(deterministic) 전처리를 생성한다."""
    mean, std = get_imagenet_normalization()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def create_train_transforms(
    image_size: int,
    rotation_degrees: float = 10.0,
) -> tuple[transforms.Compose, transforms.Compose]:
    """학습용(증강 포함) 및 검증용 전처리를 생성한다."""
    mean, std = get_imagenet_normalization()
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(rotation_degrees),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_transform = create_eval_transform(image_size)
    return train_transform, val_transform


def build_resnet18_classifier(
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """ResNet18 분류 모델을 생성한다."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if pretrained and freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model