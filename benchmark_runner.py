"""
Benchmark Runner for Sparse Neural Network Training:

1. How do different optimizers affect sparse training?
2. How does different sparsity levels affect optimizers in sparse training?
3. How stable are different optimizers in sparse training? (Answered with Q1)
4. Whether optimizer's performance change under different architectures and different sparsity levels?

Below is how this code runs (TODO):
Datasets: CIFAR10/CIFAR100 - only CIFAR10 used for this experiment
Batch size of 128 and 4 data loading workers

Model architecture: ResNet50/VGG16 - ResNet50 mainly used for this experiment
Optimizers: Adam, RMSProp, Lion, SGD, SGD momentum - all given their default starting LR
Sparse training levels: 0, 0.5, 0.75, 0.8, 0.9, 0.95
Uses a gradual pruning system rather than RigL or GMP (Method can be changed from README)
"""
import os
import json
import torch
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from itertools import product
from main import run_single_experiment, set_seed
from config import BENCHMARK_CONFIGS

class BenchmarkRunner:
    def __init__(self, save_dir='./benchmark_results', device='cuda', epochs=160,
                 batch_size=128, seeds=[42, 123, 456], data_path='./data'):
        self.save_dir = save_dir
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.seeds = seeds
        self.data_path = data_path
        
        os.makedirs(save_dir, exist_ok=True)
        self.results = []
    
    def run_q1_optimizer_comparison(self, arch='resnet50', dataset='cifar10', sparsity=0.9, optimizers=None):
        # Use sparsity 0.75 too
        print("\n" + "="*70)
        print("Q1: Optimizer comparison and stability for sparse training")
        print("="*70)
        
        if optimizers is None:
            optimizers = BENCHMARK_CONFIGS['optimizers']
        
        # Default learning rates for each optimizer
        lr_configs = {
            'sgd': 0.1,
            'sgd_momentum': 0.1,
            'adam': 0.0003,
            'rmsprop': 0.001,
            'lion': 0.0001
        }
        
        results = []
        
        for opt_name in optimizers:
            lr = lr_configs.get(opt_name, 0.01)
            
            for seed in self.seeds:
                try:
                    result = run_single_experiment(
                        arch=arch,
                        dataset=dataset,
                        optimizer_name=opt_name,
                        sparsity=sparsity,
                        lr=lr,
                        epochs=self.epochs,
                        batch_size=self.batch_size,
                        seed=seed,
                        device=self.device,
                        save_dir=os.path.join(self.save_dir, 'q1_optimizers'),
                        data_path=self.data_path,
                    )
                    
                    results.append({
                        'optimizer': opt_name,
                        'seed': seed,
                        'accuracy': result['results']['final_test_acc'],
                        'f1_score': result['results']['final_test_f1'],
                        'dense_flops': result['results']['dense_flops'],
                        'sparse_flops': result['results']['sparse_flops'],
                        'flops_reduction': result['results']['flops_reduction'],
                        'training_time': result['results']['training_time_seconds']
                    })
                except Exception as e:
                    print(f"Error with {opt_name}, seed {seed}: {e}")
        
        df = pd.DataFrame(results)
        
        if df.empty:
            print("ERROR: No experiments completed successfully. Check errors above.")
            return df

        summary = df.groupby('optimizer').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
            'sparse_flops': 'mean',
            'training_time': 'mean'
        }).round(4)
        
        print("\n" + "="*50)
        print("Q1 Summary: Optimizer Comparison and Stability")
        print("="*50)
        print(summary)
        
        df.to_csv(os.path.join(self.save_dir, 'q1_optimizer_comparison.csv'), index=False)
        summary.to_csv(os.path.join(self.save_dir, 'q1_optimizer_summary.csv'))
        
        return df
    
    def run_q2_sparsity_comparison(self, arch='resnet50', dataset='cifar10', optimizer='sgd_momentum', sparsity_levels=None):
        print("\n" + "="*70)
        print("Q2: Sparsity level comparison")
        print("="*70)
        
        if sparsity_levels is None:
            sparsity_levels = BENCHMARK_CONFIGS['sparsity_levels']
        
        # Start from dense then increase sparsity level.
        all_sparsity = [0.0] + sparsity_levels
        
        lr_configs = {
            'sgd': 0.1,
            'sgd_momentum': 0.1,
            'adam': 0.0003,
            'rmsprop': 0.001,
            'lion': 0.0001
        }
        lr = lr_configs.get(optimizer, 0.01)
        
        results = []
        
        for sparsity in all_sparsity:
            for seed in self.seeds:
                try:
                    result = run_single_experiment(
                        arch=arch,
                        dataset=dataset,
                        optimizer_name=optimizer,
                        sparsity=sparsity,
                        lr=lr,
                        epochs=self.epochs,
                        batch_size=self.batch_size,
                        seed=seed,
                        device=self.device,
                        save_dir=os.path.join(self.save_dir, 'q2_sparsity'),
                        data_path=self.data_path,
                    )
                    
                    results.append({
                        'sparsity': sparsity,
                        'seed': seed,
                        'accuracy': result['results']['final_test_acc'],
                        'f1_score': result['results']['final_test_f1'],
                        'dense_flops': result['results']['dense_flops'],
                        'sparse_flops': result['results']['sparse_flops'],
                        'flops_reduction': result['results']['flops_reduction']
                    })
                except Exception as e:
                    print(f"Error with sparsity {sparsity}, seed {seed}: {e}")
        
        df = pd.DataFrame(results)
        
        summary = df.groupby('sparsity').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
            'flops_reduction': 'mean'
        }).round(4)
        
        print("\n" + "="*50)
        print("Q2 Summary: Sparsity Level Comparison")
        print("="*50)
        print(summary)
        
        df.to_csv(os.path.join(self.save_dir, 'q2_sparsity_comparison.csv'), index=False)
        summary.to_csv(os.path.join(self.save_dir, 'q2_sparsity_summary.csv'))
        
        return df
    
    def run_q3_architecture_comparison(self, dataset='cifar10', optimizer='sgd_momentum', sparsity_levels=None, architectures=None):
        print("\n" + "="*70)
        print("Q3: Architecture impact with different sparsity")
        print("="*70)
        
        if architectures is None:
            architectures = BENCHMARK_CONFIGS['architectures']
        if sparsity_levels is None:
            sparsity_levels = [0.0, 0.5, 0.9]
        
        lr_configs = {
            'sgd': 0.1,
            'sgd_momentum': 0.1,
            'adam': 0.0003,
            'rmsprop': 0.001,
            'lion': 0.0001
        }
        lr = lr_configs.get(optimizer, 0.01)
        
        results = []
        
        for arch in architectures:
            for sparsity in sparsity_levels:
                for seed in self.seeds:
                    try:
                        result = run_single_experiment(
                            arch=arch,
                            dataset=dataset,
                            optimizer_name=optimizer,
                            sparsity=sparsity,
                            lr=lr,
                            epochs=self.epochs,
                            batch_size=self.batch_size,
                            seed=seed,
                            device=self.device,
                            save_dir=os.path.join(self.save_dir, 'q3_architecture'),
                            data_path=self.data_path,
                        )
                        
                        results.append({
                            'architecture': arch,
                            'sparsity': sparsity,
                            'seed': seed,
                            'accuracy': result['results']['final_test_acc'],
                            'f1_score': result['results']['final_test_f1'],
                            'total_params': result['model_info']['total_params'],
                            'sparse_flops': result['results']['sparse_flops'],
                            'flops_reduction': result['results']['flops_reduction']
                        })
                    except Exception as e:
                        print(f"Error with {arch}, sparsity {sparsity}, seed {seed}: {e}")
        
        df = pd.DataFrame(results)
        
        summary = df.groupby(['architecture', 'sparsity']).agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std']
        }).round(4)
        
        print("\n" + "="*50)
        print("Q3 Summary: Architecture Impact")
        print("="*50)
        print(summary)
        
        df.to_csv(os.path.join(self.save_dir, 'q3_architecture_comparison.csv'), index=False)
        summary.to_csv(os.path.join(self.save_dir, 'q3_architecture_summary.csv'))
        
        return df
    
    def generate_tables(self, results_df, question):
        if question == 'q1':
            # Table 1: Optimizer comparison
            table = results_df.groupby('optimizer').agg({
                'accuracy': 'mean',
                'f1_score': 'mean',
                'sparse_flops': 'mean'
            }).round(4)
            table.columns = ['Accuracy (%)', 'F1 Score', 'FLOPs']
            return table
        
        elif question == 'q2':
            # Table 2: Sparsity levels
            table = results_df.groupby('sparsity').agg({
                'accuracy': 'mean',
                'f1_score': 'mean'
            }).round(4)
            table.columns = ['Accuracy (%)', 'F1 Score']
            return table
        
        return None

# Testing
def run_quick_benchmark():
    runner = BenchmarkRunner(
        save_dir='./quick_benchmark_results',
        epochs=10,
        seeds=[42]
    )
    
    print("\n" + "="*70)
    print("QUICK BENCHMARK: Testing setup")
    print("="*70)
    
    df_q1 = runner.run_q1_optimizer_comparison(
        arch='resnet50',
        dataset='cifar10',
        sparsity=0.9,
        optimizers=['sgd_momentum', 'adam']
    )
    
    return runner

if __name__ == '__main__':
    ### ISAMBARD cuda check
    print(torch.cuda.is_available())
    print(torch.version.cuda)
    
    if len(sys.argv) < 2:
        print("Usage: python benchmark_runner.py [q1|q2|q3|quick] [--data-path PATH]")
        sys.exit(1)
    
    question = sys.argv[1].lower()

    ##### Avoid data conflict clashing for qwuestions
    data_path = './data'
    for i, arg in enumerate(sys.argv):
        if arg == '--data-path' and i + 1 < len(sys.argv):
            data_path = sys.argv[i + 1]

    runner = BenchmarkRunner(
        save_dir='./benchmark_results',
        epochs=160,
        seeds=[42, 123, 456],
        data_path=data_path,
    )
    
    if question == 'q1':
        runner.run_q1_optimizer_comparison()
    elif question == 'q2':
        runner.run_q2_sparsity_comparison()
    elif question == 'q3':
        runner.run_q3_architecture_comparison()
    elif question == 'quick':
        run_quick_benchmark()
    else:
        print(f"Unknown option: {question}")