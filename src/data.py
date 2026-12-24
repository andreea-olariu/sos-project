import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.constants import BATCH_SIZE, DATA_ROOT, EMNIST_SPLIT, NUM_WORKERS


def fix_orientation(image: torch.Tensor) -> torch.Tensor:
    # EMNIST images are stored transposed: (1, H, W) -> (1, W, H).
    return image.transpose(1, 2)


def get_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), transforms.Lambda(fix_orientation)])


def get_loaders() -> tuple[DataLoader, DataLoader]:
    transform = get_transform()

    train_dataset = datasets.EMNIST(
        root=DATA_ROOT, split=EMNIST_SPLIT, train=True, download=True, transform=transform
    )
    test_dataset = datasets.EMNIST(
        root=DATA_ROOT, split=EMNIST_SPLIT, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    return train_loader, test_loader