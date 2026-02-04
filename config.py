import argparse

def get_args():
    parser = argparse.ArgumentParser(description='Benchmarking Optimizers for Sparse Neural Network Training')
    
    # Dataset settings
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'],
                        help='Dataset to use (default: cifar10)')
    parser.add_argument('--data-path', type=str, default='./data',
                        help='Path to dataset')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for training (default: 128)')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    
    # Model settings
    parser.add_argument('--arch', type=str, default='resnet50', choices=['resnet50', 'vgg16'],
                        help='Model architecture (default: resnet50)')
    
    # Optimizer settings
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['sgd', 'sgd_momentum', 'adam', 'rmsprop', 'lion'],
                        help='Optimizer to use (default: sgd)')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Initial learning rate (default: 0.1)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum for SGD/RMSProp (default: 0.9)')
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='Weight decay (default: 5e-4)')
    parser.add_argument('--beta1', type=float, default=0.9,
                        help='Beta1 for Adam/Lion (default: 0.9)')
    parser.add_argument('--beta2', type=float, default=0.999,
                        help='Beta2 for Adam/Lion (default: 0.999)')
    
    # Sparse training settings
    parser.add_argument('--sparse', action='store_true', default=True,
                        help='Enable sparse training')
    parser.add_argument('--sparsity', type=float, default=0.9,
                        help='Target sparsity level (default: 0.9)')
    parser.add_argument('--sparse-method', type=str, default='gradual',
                        choices=['gradual', 'oneshot', 'rigl'],
                        help='Sparse training method (default: gradual)')
    parser.add_argument('--prune-rate', type=float, default=0.5,
                        help='Pruning rate for regrowth methods (default: 0.5)')
    parser.add_argument('--update-frequency', type=int, default=100,
                        help='How often to update sparse topology (default: 100)')
    parser.add_argument('--init-density', type=float, default=1.0,
                        help='Initial density (default: 1.0 for dense-to-sparse)')
    
    # Training settings
    parser.add_argument('--epochs', type=int, default=160,
                        help='Number of training epochs (default: 160)')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                        help='Number of warmup epochs (default: 5)')
    parser.add_argument('--lr-schedule', type=str, default='cosine',
                        choices=['cosine', 'step', 'multistep'],
                        help='Learning rate schedule (default: cosine)')
    parser.add_argument('--milestones', nargs='+', type=int, default=[80, 120],
                        help='Milestones for multistep LR schedule')
    parser.add_argument('--gamma', type=float, default=0.1,
                        help='LR decay factor (default: 0.1)')
    
    # Logging and saving
    parser.add_argument('--save-dir', type=str, default='./results',
                        help='Directory to save results')
    parser.add_argument('--exp-name', type=str, default='',
                        help='Experiment name')
    parser.add_argument('--print-freq', type=int, default=50,
                        help='Print frequency (default: 50)')
    parser.add_argument('--save-model', action='store_true',
                        help='Save model checkpoints')
    
    # Reproducibility
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    
    # Device
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id to use (default: 0)')
    
    return parser.parse_args()


# Default configurations for benchmark experiments
BENCHMARK_CONFIGS = {
    'optimizers': ['sgd', 'sgd_momentum', 'adam', 'rmsprop', 'lion'],
    'sparsity_levels': [0.5, 0.75, 0.8, 0.9, 0.95],
    'architectures': ['resnet50', 'vgg16'],
    'datasets': ['cifar10', 'cifar100'],
    'learning_rates': {
        'sgd': [0.1, 0.05, 0.01],
        'sgd_momentum': [0.1, 0.05, 0.01],
        'adam': [0.001, 0.0005, 0.0001],
        'rmsprop': [0.01, 0.005, 0.001],
        'lion': [0.0001, 0.00005, 0.00001],
    }
}
