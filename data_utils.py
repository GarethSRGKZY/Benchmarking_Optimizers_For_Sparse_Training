import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

def get_cifar_transforms(dataset='cifar10', augment=True):
    """
    To augment CIFAR datasets
    """
    # Normalization values for CIFAR10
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

def get_dataloaders(dataset='cifar10', data_path='./data', batch_size=128, num_workers=4, augment=True):
    """
    Obtain training and testing data loaders for CIFAR10/100 datasets to avoid bottlenecks when augmenting the CIFAR dataset.
    This data would be then stored in a folder that is created (./data).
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

def get_dataset_info(dataset):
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
