"""
Run after finishing benchmark_runner.py

Usage:
    python3 analysis.py              # loads everything under ./benchmark_results
    python3 analysis.py q1           # only loads from ./benchmark_results/q1_optimizers
    python3 analysis.py q2           # only loads from ./benchmark_results/q2_sparsity
    python3 analysis.py q3           # only loads from ./benchmark_results/q3_architecture
    python3 analysis.py q4           # only loads from ./benchmark_results/q4_full
    python3 analysis.py /some/path   # loads from a custom directory
"""
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from typing import Dict, List, Optional

QUESTION_SUBDIRS = {
    'q1': 'q1_optimizers',
    'q2': 'q2_sparsity',
    'q3': 'q3_architecture',
}

def set_plot_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'legend.fontsize': 11,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
    })

def load_results(results_dir: str) -> pd.DataFrame:
    """Load all JSON results from a directory (recursively)."""
    results = []

    for json_file in glob(os.path.join(results_dir, '**/*.json'), recursive=True):
        with open(json_file, 'r') as f:
            data = json.load(f)

            row = {
                'architecture': data['config']['arch'],
                'dataset': data['config']['dataset'],
                'optimizer': data['config']['optimizer'],
                'sparsity': data['config']['sparsity'],
                'lr': data['config']['lr'],
                'seed': data['config']['seed'],
                'accuracy': data['results']['final_test_acc'],
                'f1_score': data['results']['final_test_f1'],
                'best_acc': data['results']['best_acc'],
                'final_sparsity': data['results']['final_sparsity'],
                'dense_flops': data['results']['dense_flops'],
                'sparse_flops': data['results']['sparse_flops'],
                'block_sparse_flops': data['results'].get('block_sparse_flops', data['results']['sparse_flops']),
                'flops_reduction': data['results']['flops_reduction'],
                'effective_reduction': data['results'].get('effective_reduction', data['results']['flops_reduction']),
                'training_time': data['results']['training_time_seconds'],
                'total_params': data['model_info']['total_params'],
            }
            results.append(row)

    return pd.DataFrame(results)

def resolve_results_dir(arg: str, base_dir: str = './benchmark_results') -> str:
    """
    Figure out which directory to load results from.

    If arg is a question key like 'q1', return the matching subdirectory
    under base_dir. If it's already a path, just return it as-is.
    """
    if arg in QUESTION_SUBDIRS:
        return os.path.join(base_dir, QUESTION_SUBDIRS[arg])
    return arg

def plot_optimizer_comparison(
    df: pd.DataFrame,
    metric: str = 'accuracy',
    save_path: Optional[str] = None,
):
    """Bar chart comparing optimizers on a given metric (Q1)."""
    set_plot_style()

    fig, ax = plt.subplots(figsize=(10, 6))

    grouped = df.groupby('optimizer')[metric].agg(['mean', 'std']).reset_index()

    colors = sns.color_palette('husl', n_colors=len(grouped))
    bars = ax.bar(
        grouped['optimizer'], grouped['mean'], yerr=grouped['std'],
        capsize=5, color=colors, edgecolor='black', linewidth=1.5,
    )

    ax.set_xlabel('Optimizer')
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f'Optimizer Comparison: {metric.replace("_", " ").title()}')

    y_lo, y_hi = ax.get_ylim()
    label_pad = (y_hi - y_lo) * 0.02 

    for bar, mean, std in zip(bars, grouped['mean'], grouped['std']):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + label_pad,
            f'{mean:.2f}',
            ha='center', va='bottom', fontsize=10,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig


def plot_lr_sensitivity(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
):
    """LR sensitivity curves, one line per optimizer."""
    set_plot_style()

    fig, ax = plt.subplots(figsize=(12, 7))

    optimizers = df['optimizer'].unique()
    colors = sns.color_palette('husl', n_colors=len(optimizers))
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']

    for i, opt in enumerate(optimizers):
        opt_data = df[df['optimizer'] == opt]
        grouped = opt_data.groupby('lr')['accuracy'].agg(['mean', 'std']).reset_index()
        grouped = grouped.sort_values('lr')

        ax.errorbar(
            grouped['lr'], grouped['mean'], yerr=grouped['std'],
            label=opt, marker=markers[i % len(markers)],
            color=colors[i], capsize=5, linewidth=2, markersize=8,
        )

    ax.set_xscale('log')
    ax.set_xlabel('Learning Rate')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Learning Rate Sensitivity by Optimizer')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig

def plot_sparsity_accuracy_tradeoff(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
):
    """Side-by-side: accuracy vs sparsity, and FLOPs savings vs sparsity."""
    set_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: accuracy curve
    ax1 = axes[0]
    grouped = df.groupby('sparsity').agg({
        'accuracy': ['mean', 'min', 'max'],
        'f1_score': ['mean', 'min', 'max'],
    }).reset_index()
    grouped.columns = ['sparsity', 'acc_mean', 'acc_min', 'acc_max',
                        'f1_mean', 'f1_min', 'f1_max']

    # Asymmetric error bars
    acc_yerr = np.array([
        grouped['acc_mean'] - grouped['acc_min'],
        grouped['acc_max'] - grouped['acc_mean'],
    ])

    ax1.errorbar(
        grouped['sparsity'] * 100, grouped['acc_mean'],
        yerr=acc_yerr, marker='o', capsize=5,
        linewidth=2, markersize=8, color='steelblue',
    )
    ax1.set_xlabel('Sparsity (%)')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Accuracy vs Sparsity Level')
    ax1.grid(True, alpha=0.3)

    # Right: theoretical vs effective FLOPs reduction
    ax2 = axes[1]
    flops_grouped = df.groupby('sparsity').agg({
        'flops_reduction': 'mean',
        'effective_reduction': 'mean',
    }).reset_index()

    x = flops_grouped['sparsity'] * 100
    width = 4
    ax2.bar(
        x - width / 2, flops_grouped['flops_reduction'] * 100,
        color='coral', edgecolor='black', linewidth=1.5, width=width,
        label='Theoretical (per-weight)',
    )
    ax2.bar(
        x + width / 2, flops_grouped['effective_reduction'] * 100,
        color='steelblue', edgecolor='black', linewidth=1.5, width=width,
        label='Effective (block-sparse)',
    )
    ax2.set_xlabel('Sparsity (%)')
    ax2.set_ylabel('FLOPs Reduction (%)')
    ax2.set_title('Computational Savings vs Sparsity')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig

def plot_architecture_comparison(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
):
    """
    Line graph: accuracy and F1 vs sparsity, one line per architecture.

    Error bars show the cross-seed standard deviation at each sparsity
    level. Two side-by-side panels (accuracy + F1) to keep the figure
    self-contained.
    """
    set_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    architectures = sorted(df['architecture'].unique())
    colors = sns.color_palette('husl', n_colors=len(architectures))
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']

    for metric, ax, title, ylabel in [
        ('accuracy', axes[0], 'Accuracy vs Sparsity by Architecture', 'Accuracy (%)'),
        ('f1_score', axes[1], 'F1 Score vs Sparsity by Architecture', 'F1 Score'),
    ]:
        for i, arch in enumerate(architectures):
            arch_data = df[df['architecture'] == arch]
            grouped = (
                arch_data.groupby('sparsity')[metric]
                .agg(['mean', 'std'])
                .reset_index()
                .sort_values('sparsity')
            )
            yerr = grouped['std'].fillna(0)

            ax.errorbar(
                grouped['sparsity'] * 100, grouped['mean'],
                yerr=yerr, label=arch,
                marker=markers[i % len(markers)],
                color=colors[i], capsize=5,
                linewidth=2, markersize=8,
            )

        ax.set_xlabel('Sparsity (%)')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc='best', title='Architecture')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig

def plot_full_comparison_heatmap(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
):
    """Big heatmap for Q4: every (arch + optimizer) combo vs sparsity."""
    set_plot_style()

    df = df.copy()
    df['config'] = df['architecture'] + ' + ' + df['optimizer']

    fig, ax = plt.subplots(figsize=(12, 8))

    pivot = df.pivot_table(
        index='config', columns='sparsity',
        values='accuracy', aggfunc='mean',
    )

    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax,
                cbar_kws={'label': 'Accuracy (%)'}, linewidths=0.5)
    ax.set_title('Full Comparison: Accuracy by Configuration and Sparsity')
    ax.set_xlabel('Sparsity Level')
    ax.set_ylabel('Architecture + Optimizer')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig

def generate_latex_table(df: pd.DataFrame, table_type: str = 'optimizer') -> str:
    """Produce a LaTeX table string for the paper."""

    if table_type == 'optimizer':
        grouped = df.groupby('optimizer').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
            'sparse_flops': 'mean',
        }).reset_index()
        grouped.columns = ['_'.join(col).strip('_') for col in grouped.columns]

        latex = "\\begin{table}[h]\n\\centering\n"
        latex += "\\caption{Optimizer Comparison for Sparse Training}\n"
        latex += "\\begin{tabular}{lccc}\n\\hline\n"
        latex += "Optimizer & Accuracy (\\%) & F1 Score & FLOPs \\\\ \\hline\n"

        for _, row in grouped.iterrows():
            latex += f"{row['optimizer']} & "
            latex += f"{row['accuracy_mean']:.2f} $\\pm$ {row['accuracy_std']:.2f} & "
            latex += f"{row['f1_score_mean']:.4f} $\\pm$ {row['f1_score_std']:.4f} & "
            latex += f"{row['sparse_flops_mean']/1e9:.2f}G \\\\\n"

        latex += "\\hline\n\\end{tabular}\n\\end{table}"
        return latex

    elif table_type == 'sparsity':
        grouped = df.groupby('sparsity').agg({
            'accuracy': ['mean', 'std'],
            'f1_score': ['mean', 'std'],
        }).reset_index()
        grouped.columns = ['_'.join(col).strip('_') for col in grouped.columns]

        latex = "\\begin{table}[h]\n\\centering\n"
        latex += "\\caption{Performance at Different Sparsity Levels}\n"
        latex += "\\begin{tabular}{lcc}\n\\hline\n"
        latex += "Sparsity Level & Accuracy (\\%) & F1 Score \\\\ \\hline\n"

        for _, row in grouped.iterrows():
            sparsity = int(row['sparsity'] * 100)
            latex += f"{sparsity}\\% & "
            latex += f"{row['accuracy_mean']:.2f} $\\pm$ {row['accuracy_std']:.2f} & "
            latex += f"{row['f1_score_mean']:.4f} $\\pm$ {row['f1_score_std']:.4f} \\\\\n"

        latex += "\\hline\n\\end{tabular}\n\\end{table}"
        return latex

    return ""

def load_histories(results_dir: str) -> List[Dict]:
    """
    Load epoch-level training histories from every JSON result file.

    Each entry in the returned list contains the experiment config fields
    (architecture, optimizer, sparsity, seed, lr, …) plus numpy arrays for
    every tracked metric: train_loss, train_acc, test_acc, test_f1, lr,
    and sparsity — one value per epoch.
    """
    histories = []

    for json_file in glob(os.path.join(results_dir, '**/*.json'), recursive=True):
        with open(json_file, 'r') as f:
            data = json.load(f)

        hist = data.get('history')
        if not hist:
            continue

        entry = {
            'architecture': data['config']['arch'],
            'dataset': data['config']['dataset'],
            'optimizer': data['config']['optimizer'],
            'sparsity': data['config']['sparsity'],
            'seed': data['config']['seed'],
            'lr': data['config']['lr'],
            'epochs': np.arange(len(hist['train_loss'])),
            'train_loss': np.array(hist['train_loss']),
            'train_acc': np.array(hist['train_acc']),
            'test_acc': np.array(hist['test_acc']),
            'test_f1': np.array(hist['test_f1']),
            'lr_history': np.array(hist['lr']),
            'sparsity_history': np.array(hist['sparsity']),
        }
        histories.append(entry)

    return histories

def _group_histories_by(histories: List[Dict], key: str) -> Dict[str, List[Dict]]:
    """Group a list of history dicts by a config field (e.g. 'optimizer')."""
    groups: Dict[str, List[Dict]] = {}
    for h in histories:
        val = h[key]
        groups.setdefault(val, []).append(h)
    return groups

def plot_training_curves(
    histories: List[Dict],
    metric: str = 'test_acc',
    save_path: Optional[str] = None,
):
    """
    Overlay per-seed training curves grouped by optimizer.

    Draws individual seed runs as thin transparent lines and the mean as a
    thick line, giving a visual sense of how much each optimizer's
    trajectory varies across random seeds.
    """
    set_plot_style()

    groups = _group_histories_by(histories, 'optimizer')
    colors = sns.color_palette('husl', n_colors=len(groups))
    nice_name = metric.replace('_', ' ').title()

    fig, ax = plt.subplots(figsize=(12, 7))

    for color, (opt, runs) in zip(colors, sorted(groups.items())):
        min_len = min(len(r[metric]) for r in runs)
        matrix = np.stack([r[metric][:min_len] for r in runs])
        epochs = np.arange(min_len)

        # Individual seeds
        for row in matrix:
            ax.plot(epochs, row, color=color, alpha=0.2, linewidth=0.8)

        mean = matrix.mean(axis=0)
        ax.plot(epochs, mean, color=color, linewidth=2.2, label=opt)

    ax.set_xlabel('Epoch')
    ax.set_ylabel(nice_name)
    ax.set_title(f'Training Curves: {nice_name} by Optimizer')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    return fig

def plot_epoch_variance(
    histories: List[Dict],
    metric: str = 'test_acc',
    save_path: Optional[str] = None,
):
    """
    Plot the standard deviation of a metric across seeds at each epoch
    for every optimizer.  Lower values = more stable.
    """
    set_plot_style()

    groups = _group_histories_by(histories, 'optimizer')
    colors = sns.color_palette('husl', n_colors=len(groups))

    fig, ax = plt.subplots(figsize=(12, 6))

    for color, (opt, runs) in zip(colors, sorted(groups.items())):
        if len(runs) < 2:
            continue
        min_len = min(len(r[metric]) for r in runs)
        matrix = np.stack([r[metric][:min_len] for r in runs])
        std = matrix.std(axis=0)
        ax.plot(np.arange(min_len), std, color=color, linewidth=2, label=opt)

    ax.set_xlabel('Epoch')
    ax.set_ylabel(f'Std Dev of {metric.replace("_", " ").title()} across Seeds')
    ax.set_title('Optimizer Stability: Cross-Seed Variance Over Training')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    return fig

def plot_smoothness(
    histories: List[Dict],
    metric: str = 'test_acc',
    window: int = 5,
    save_path: Optional[str] = None,
):
    """
    Plot the rolling mean of absolute epoch-to-epoch changes (|Δmetric|)
    for each optimizer.  A higher value means the training is more
    erratic / less smooth.
    """
    set_plot_style()

    groups = _group_histories_by(histories, 'optimizer')
    colors = sns.color_palette('husl', n_colors=len(groups))

    fig, ax = plt.subplots(figsize=(12, 6))

    for color, (opt, runs) in zip(colors, sorted(groups.items())):
        min_len = min(len(r[metric]) for r in runs)
        matrix = np.stack([r[metric][:min_len] for r in runs])
        mean_curve = matrix.mean(axis=0)

        abs_diff = np.abs(np.diff(mean_curve))
        kernel = np.ones(window) / window
        smoothed = np.convolve(abs_diff, kernel, mode='valid')

        ax.plot(
            np.arange(len(smoothed)) + window // 2,
            smoothed, color=color, linewidth=2, label=opt,
        )

    ax.set_xlabel('Epoch')
    ax.set_ylabel(f'Rolling |Δ{metric.replace("_", " ").title()}| (window={window})')
    ax.set_title('Training Smoothness by Optimizer')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    return fig

def plot_pruning_impact(
    histories: List[Dict],
    update_frequency: int = 100,
    batch_per_epoch: int = 390,
    end_fraction: float = 0.75,
    save_path: Optional[str] = None,
):
    """
    Show how test accuracy reacts around epochs where pruning topology
    updates happen.

    update_frequency is in *iterations* (default 100), so we convert to
    approximate epoch boundaries.  For CIFAR-10 with batch 128 and 50 000
    training samples (drop_last=True → ~390 batches/epoch), a topology
    update happens roughly every update_frequency/batch_per_epoch epochs.
    """
    set_plot_style()

    groups = _group_histories_by(histories, 'optimizer')
    colors = sns.color_palette('husl', n_colors=len(groups))

    fig, ax = plt.subplots(figsize=(12, 6))

    # Estimate which epochs contain a topology update
    sample_run = histories[0]
    total_epochs = len(sample_run['test_acc'])
    prune_end_epoch = int(total_epochs * end_fraction)
    updates_per_epoch = batch_per_epoch / update_frequency
    prune_epochs = sorted(set(
        int(i / updates_per_epoch)
        for i in range(int(prune_end_epoch * updates_per_epoch))
    ))

    for color, (opt, runs) in zip(colors, sorted(groups.items())):
        min_len = min(len(r['test_acc']) for r in runs)
        matrix = np.stack([r['test_acc'][:min_len] for r in runs])
        mean_curve = matrix.mean(axis=0)

        # Epoch-to-epoch change
        deltas = np.diff(mean_curve)
        ax.plot(np.arange(len(deltas)), deltas, color=color, alpha=0.7,
                linewidth=1.5, label=opt)

    # Shade the pruning phase
    if prune_epochs:
        ax.axvspan(0, min(prune_end_epoch, total_epochs - 1),
                   alpha=0.08, color='red', label='Pruning phase')

    ax.axhline(0, color='grey', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Δ Test Accuracy (epoch-to-epoch)')
    ax.set_title('Epoch-to-Epoch Accuracy Change During Training')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    return fig

def compute_stability_metrics(histories: List[Dict]) -> pd.DataFrame:
    """
    Compute a set of numeric stability metrics for each optimizer.

    Returned columns:
        mean_acc: Mean final test accuracy across seeds.
        std_acc             – Std of final test accuracy across seeds.
        mean_smoothness     – Average |epoch-to-epoch Δtest_acc| (lower = smoother).
        max_drop            – Largest single-epoch accuracy drop during training.
        recovery_epochs     – After the worst drop, how many epochs until accuracy
                              re-attains the pre-drop level (∞ if never).
        pruning_phase_std   – Std of test accuracy *during* the pruning phase
                              (first 75 % of epochs), averaged over seeds.
        fine_tune_phase_std – Same but for the last 25 % of epochs (post-pruning).
    """
    groups = _group_histories_by(histories, 'optimizer')
    rows = []

    for opt, runs in sorted(groups.items()):
        min_len = min(len(r['test_acc']) for r in runs)
        matrix = np.stack([r['test_acc'][:min_len] for r in runs])
        mean_curve = matrix.mean(axis=0)

        final_accs = [r['test_acc'][-1] for r in runs]

        # Smoothness: mean difference in accuracy
        abs_deltas = np.abs(np.diff(mean_curve))
        mean_smoothness = float(abs_deltas.mean())

        # Worst single-epoch drop
        deltas = np.diff(mean_curve)
        max_drop = float(deltas.min())  # most negative value
        drop_idx = int(np.argmin(deltas))

        # Recovery: epochs until accuracy >= pre-drop level again
        pre_drop_level = mean_curve[drop_idx]
        recovery = np.inf
        for j in range(drop_idx + 1, len(mean_curve)):
            if mean_curve[j] >= pre_drop_level:
                recovery = j - drop_idx
                break

        # Phase-specific variance
        prune_end = int(min_len * 0.75)
        pruning_phase_std = float(matrix[:, :prune_end].std(axis=0).mean())
        finetune_phase_std = float(matrix[:, prune_end:].std(axis=0).mean()) if prune_end < min_len else 0.0

        rows.append({
            'optimizer': opt,
            'mean_acc': float(np.mean(final_accs)),
            'std_acc': float(np.std(final_accs)),
            'mean_smoothness': mean_smoothness,
            'max_drop': max_drop,
            'recovery_epochs': recovery,
            'pruning_phase_std': pruning_phase_std,
            'finetune_phase_std': finetune_phase_std,
        })

    return pd.DataFrame(rows)

def generate_stability_latex(stability_df: pd.DataFrame) -> str:
    """Produce a LaTeX table for the stability metrics."""
    latex = "\\begin{table}[h]\n\\centering\n"
    latex += "\\caption{Optimizer Stability During Sparse Training}\n"
    latex += "\\begin{tabular}{lcccccc}\n\\hline\n"
    latex += ("Optimizer & Acc (\\%) & $\\sigma_{\\text{acc}}$ & "
              "Smoothness & Max Drop & Recovery & Prune $\\sigma$ \\\\ \\hline\n")

    for _, row in stability_df.iterrows():
        rec = int(row['recovery_epochs']) if np.isfinite(row['recovery_epochs']) else '---'
        latex += (
            f"{row['optimizer']} & "
            f"{row['mean_acc']:.2f} & "
            f"{row['std_acc']:.2f} & "
            f"{row['mean_smoothness']:.3f} & "
            f"{row['max_drop']:.2f} & "
            f"{rec} & "
            f"{row['pruning_phase_std']:.3f} \\\\\n"
        )

    latex += "\\hline\n\\end{tabular}\n\\end{table}"
    return latex

def create_analysis_report(results_dir: str, output_dir: str = './analysis',
                           question: Optional[str] = None):
    """
    Load results, make plots, dump a summary report.

    If *question* is given ('q1', 'q2', 'q3) only the plots
    relevant to that question are produced.  If None, everything is
    generated.
    """
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()

    df = load_results(results_dir)

    if df.empty:
        print("No results found!")
        return

    print(f"Loaded {len(df)} experiment results")
    print(f"Configurations: {df.groupby(['architecture', 'optimizer', 'sparsity']).ngroups}")
    print("\nGenerating visualizations...")

    # Q1: optimizer bar charts
    if question in (None, 'q1') and 'optimizer' in df.columns:
        plot_optimizer_comparison(
            df, 'accuracy',
            os.path.join(output_dir, 'optimizer_accuracy.png'),
        )
        plot_optimizer_comparison(
            df, 'f1_score',
            os.path.join(output_dir, 'optimizer_f1.png'),
        )

    # Q2: sparsity trade-off
    if question in (None, 'q2') and 'sparsity' in df.columns and df['sparsity'].nunique() > 1:
        plot_sparsity_accuracy_tradeoff(
            df,
            os.path.join(output_dir, 'sparsity_tradeoff.png'),
        )

    # Q3: architecture heatmaps
    if question in (None, 'q3') and 'architecture' in df.columns and df['architecture'].nunique() > 1:
        plot_architecture_comparison(
            df,
            os.path.join(output_dir, 'architecture_comparison.png'),
        )

    plot_full_comparison_heatmap(
        df,
        os.path.join(output_dir, 'full_comparison.png'),
    )

    print("\nLoading epoch-level histories for stability analysis...")
    histories = load_histories(results_dir)

    stability_df = None
    if histories:
        print(f"  Loaded {len(histories)} training histories")

        plot_training_curves(
            histories, 'test_acc',
            os.path.join(output_dir, 'stability_training_curves.png'),
        )
        plot_training_curves(
            histories, 'train_loss',
            os.path.join(output_dir, 'stability_loss_curves.png'),
        )
        plot_epoch_variance(
            histories, 'test_acc',
            os.path.join(output_dir, 'stability_epoch_variance.png'),
        )
        plot_smoothness(
            histories, 'test_acc',
            save_path=os.path.join(output_dir, 'stability_smoothness.png'),
        )
        plot_pruning_impact(
            histories,
            save_path=os.path.join(output_dir, 'stability_pruning_impact.png'),
        )

        stability_df = compute_stability_metrics(histories)
        stability_df.to_csv(
            os.path.join(output_dir, 'stability_metrics.csv'), index=False,
        )
        print("\n  Stability Metrics:")
        print(stability_df.to_string(index=False))
    else:
        print("  No epoch-level histories found — skipping stability plots.")

    print("\nGenerating summary statistics...")

    summary_stats = {
        'Overall Statistics': df[['accuracy', 'f1_score', 'flops_reduction', 'effective_reduction']].describe(),
        'By Optimizer': df.groupby('optimizer')[['accuracy', 'f1_score']].mean(),
        'By Sparsity': df.groupby('sparsity')[['accuracy', 'f1_score']].mean(),
        'By Architecture': df.groupby('architecture')[['accuracy', 'f1_score']].mean(),
    }

    with open(os.path.join(output_dir, 'summary_report.txt'), 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("SPARSE NEURAL NETWORK TRAINING BENCHMARK REPORT\n")
        f.write("=" * 70 + "\n\n")

        for name, stats in summary_stats.items():
            f.write(f"\n{name}:\n")
            f.write("-" * 50 + "\n")
            f.write(stats.to_string() + "\n\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("LATEX TABLES\n")
        f.write("=" * 70 + "\n\n")

        f.write("Table 1: Optimizer Comparison\n")
        f.write(generate_latex_table(df, 'optimizer') + "\n\n")

        f.write("Table 2: Sparsity Comparison\n")
        f.write(generate_latex_table(df, 'sparsity') + "\n\n")

        if stability_df is not None:
            f.write("\n" + "=" * 70 + "\n")
            f.write("STABILITY ANALYSIS\n")
            f.write("=" * 70 + "\n\n")

            f.write("Stability Metrics by Optimizer:\n")
            f.write("-" * 50 + "\n")
            f.write(stability_df.to_string(index=False) + "\n\n")

            f.write("Metric definitions:\n")
            f.write("  mean_smoothness  – avg |epoch-to-epoch Δacc|; lower = smoother\n")
            f.write("  max_drop         – worst single-epoch accuracy decrease\n")
            f.write("  recovery_epochs  – epochs to recover from worst drop\n")
            f.write("  pruning_phase_std – cross-seed std during pruning (first 75%)\n")
            f.write("  finetune_phase_std – cross-seed std post-pruning (last 25%)\n\n")

            f.write("Table 3: Stability Comparison (LaTeX)\n")
            f.write(generate_stability_latex(stability_df) + "\n")

    print(f"\nAnalysis complete! Results saved to: {output_dir}")
    print(f"  - Visualizations: {output_dir}/*.png")
    print(f"  - Stability plots: {output_dir}/stability_*.png")
    print(f"  - Stability metrics: {output_dir}/stability_metrics.csv")
    print(f"  - Summary report: {output_dir}/summary_report.txt")

    return df

if __name__ == '__main__':
    import sys

    results_dir = './benchmark_results'
    output_dir = './analysis'
    question = None

    positional = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--output-dir' and i + 1 < len(sys.argv):
            output_dir = sys.argv[i + 1]
            i += 2
        else:
            positional.append(sys.argv[i])
            i += 1

    if positional:
        if positional[0] in QUESTION_SUBDIRS:
            question = positional[0]
        results_dir = resolve_results_dir(positional[0])

    create_analysis_report(results_dir, output_dir=output_dir, question=question)