import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Tuple


def get_cifar_transforms(dataset: str = 'cifar10', augment: bool = True):
    """
    Get transforms for CIFAR datasets
    
    Args:
        dataset: 'cifar10' or 'cifar100'
        augment: Whether to apply data augmentation for training
    
    Returns:
        train_transform, test_transform
    """
    # Normalization values for CIFAR
    if dataset == 'cifar10':
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
    else:  # cifar100
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
    
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    return train_transform, test_transform


def get_dataloaders(dataset: str = 'cifar10', data_path: str = './data',
                    batch_size: int = 128, num_workers: int = 4,
                    augment: bool = True) -> Tuple[DataLoader, DataLoader, int]:
    """
    Get data loaders for CIFAR datasets
    
    Args:
        dataset: 'cifar10' or 'cifar100'
        data_path: Path to store/load data
        batch_size: Batch size
        num_workers: Number of data loading workers
        augment: Whether to apply data augmentation
    
    Returns:
        train_loader, test_loader, num_classes
    """
    train_transform, test_transform = get_cifar_transforms(dataset, augment)
    
    if dataset == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_path, train=True, download=True, transform=train_transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_path, train=False, download=True, transform=test_transform
        )
        num_classes = 10
    elif dataset == 'cifar100':
        train_dataset = torchvision.datasets.CIFAR100(
            root=data_path, train=True, download=True, transform=train_transform
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_path, train=False, download=True, transform=test_transform
        )
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader, num_classes


def get_dataset_info(dataset: str) -> dict:
    """Get dataset information"""
    info = {
        'cifar10': {
            'num_classes': 10,
            'input_size': (3, 32, 32),
            'train_size': 50000,
            'test_size': 10000,
            'classes': ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
        },
        'cifar100': {
            'num_classes': 100,
            'input_size': (3, 32, 32),
            'train_size': 50000,
            'test_size': 10000,
            'classes': None  # 100 fine-grained classes
        }
    }
    return info.get(dataset, {})
