import os
import sys
import json
import gc
import torch
import torch.nn as nn
import numpy as np
import random
from datetime import datetime

from config import get_args, BENCHMARK_CONFIGS
from models import get_model, get_model_info
from data_utils import get_dataloaders
from optimizers import get_optimizer, get_scheduler, WarmupScheduler, get_default_lr
from sparse_utils import SparseMask, GradualPruner, calculate_flops
from train_utils import train_model, evaluate

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_single_experiment(arch, dataset, optimizer_name, sparsity, lr, epochs=160, batch_size=128, seed=42, 
                        device='cuda', save_dir='./results', sparse_method='gradual', data_path='./data'):
    """
    Run a single training experiment by taking all parameters from every python file

    Args:
        arch: Model architecture
        dataset: Dataset name
        optimizer_name: Optimizer name
        sparsity: Target sparsity (0 for dense)
        lr: Learning rate
        epochs: Number of training epochs
        batch_size: Batch size
        seed: Random seed
        device: Device to use
        save_dir: Directory to save results
        sparse_method: Sparse training method
        data_path: Where to download / read the dataset

    Returns:
        Dictionary with experiment results
    """
    set_seed(seed)

    exp_name = f"{arch}_{dataset}_{optimizer_name}_sparsity{int(sparsity*100)}_lr{lr}_seed{seed}"
    print(f"\n{'='*60}")
    print(f"Running experiment: {exp_name}")
    print(f"{'='*60}")

    num_classes = 10 if dataset == 'cifar10' else 100
    train_loader, test_loader, _ = get_dataloaders(
        dataset=dataset,
        data_path=data_path,
        batch_size=batch_size,
        num_workers=4,
    )
    
    model = get_model(arch, num_classes=num_classes)
    model = model.to(device)
    model_info = get_model_info(model)
    print(f"Model: {arch}, Parameters: {model_info['total_params']:,}")
    
    # Setup sparse training
    sparse_mask = None
    pruner = None
    
    if sparsity > 0:
        density = 1.0 - sparsity
        sparse_mask = SparseMask(model, density=1.0, sparse_init='erk') 
        
        method_map = {'gradual': 'granet', 'oneshot': 'gmp', 'rigl': 'rigl'}
        pruner = GradualPruner(
            model=model,
            sparse_mask=sparse_mask,
            init_density=1.0,
            final_density=density,
            prune_rate=0.5,
            begin_epoch=0,
            end_epoch=int(epochs * 0.75), 
            update_frequency=100,
            method=method_map.get(sparse_method, 'granet')
        )
        print(f"Sparse training enabled: target sparsity = {sparsity*100:.1f}%")
    
    # Setup optimizer
    optimizer = get_optimizer(
        model,
        optimizer_name=optimizer_name,
        lr=lr,
        weight_decay=5e-4 if optimizer_name not in ['adam', 'lion'] else 0.01
    )
    
    # Setup scheduler with warmup
    base_scheduler = get_scheduler(optimizer, 'cosine', epochs, warmup_epochs=0)
    scheduler = WarmupScheduler(optimizer, base_scheduler, warmup_epochs=5, warmup_lr=0.01 * lr)
    
    # Train
    start_time = datetime.now()
    
    results = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        device=device,
        sparse_mask=sparse_mask,
        pruner=pruner,
        print_freq=100
    )
    
    training_time = (datetime.now() - start_time).total_seconds()
    
    experiment_results = {
        'config': {
            'arch': arch,
            'dataset': dataset,
            'optimizer': optimizer_name,
            'sparsity': sparsity,
            'lr': lr,
            'epochs': epochs,
            'batch_size': batch_size,
            'seed': seed,
            'sparse_method': sparse_method
        },
        'model_info': model_info,
        'results': {
            'best_acc': results['best_acc'],
            'final_test_acc': results['final_test_acc'],
            'final_test_f1': results['final_test_f1'],
            'final_sparsity': results['final_sparsity'],
            'dense_flops': results['flops']['total_flops'],
            'sparse_flops': results['flops']['sparse_flops'],
            'block_sparse_flops': results['flops']['block_sparse_flops'],
            'flops_reduction': results['flops']['flops_reduction'],
            'effective_reduction': results['flops']['effective_reduction'],
            'training_time_seconds': training_time
        },
        'history': results['history']
    }
    
    # Save results
    os.makedirs(save_dir, exist_ok=True)
    result_path = os.path.join(save_dir, f"{exp_name}.json")
    with open(result_path, 'w') as f:
        json.dump(experiment_results, f, indent=2)
    
    print(f"\nExperiment completed!")
    print(f"Best Accuracy: {results['best_acc']:.2f}%")
    print(f"Final F1 Score: {results['final_test_f1']:.4f}")
    print(f"Final Sparsity: {results['final_sparsity']*100:.1f}%")
    print(f"Theoretical FLOPs Reduction: {results['flops']['flops_reduction']*100:.1f}%")
    print(f"Effective FLOPs Reduction (block-sparse): {results['flops']['effective_reduction']*100:.1f}%")
    print(f"Training Time: {training_time/60:.1f} minutes")
    print(f"Results saved to: {result_path}")
    
    # GPU cleanup to prevent crashing mid experiment
    del model, optimizer, scheduler, base_scheduler, train_loader, test_loader
    del sparse_mask, pruner, results
    gc.collect()
    torch.cuda.empty_cache()
    
    return experiment_results


def main():
    args = get_args()
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Run single experiment based on args
    results = run_single_experiment(
        arch=args.arch,
        dataset=args.dataset,
        optimizer_name=args.optimizer,
        sparsity=args.sparsity,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
        save_dir=args.save_dir,
        sparse_method=args.sparse_method,
        data_path=args.data_path,
    )
    
    return results

if __name__ == '__main__':
    main()