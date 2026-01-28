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