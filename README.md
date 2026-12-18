# Benchmarking Optimizers for Sparse Neural Network Training

This project benchmarks how different optimizers perform under various sparsity levels and architectures during sparse neural network training. Experiments are run mainly on the CIFAR-10 dataset using the GraNet gradual pruning method, with support for alternative methods (GMP, RigL). This experiment was mainly executed with SLURM jobs in ISAMBARD-AI.

## Research Questions

1. **Optimizer Comparison** — How do different optimizers (SGD, SGD+Momentum, Adam, RMSProp, Lion) affect sparse training at different sparsity levels? (Answered on `run_q1_optimizer_comparison`)
2. **Sparsity Sensitivity** — How does increasing sparsity (0%, 50%, 75%, 80%, 90%, 95%) impact model performance for a given optimizer? (Answered on `run_q2_sparsity_comparison`)
3. **Optimizer Stability** — How stable are optimizers (SGD, SGD+Momentum, Adam, RMSProp, Lion) throughout different sparsity levels? (Answered on `run_q1_optimizer_comparison`)
4. **Architecture Impact** — Do optimizer and sparsity trends hold across different architectures (ResNet-50, VGG-16)? (Answered on `run_q3_architecture_comparison`) 

## Project Structure

```
├── analysis1(x)           # Folder for data gathered in the experiment for question 1 and 3 at x sparsity level
├── analysis2              # Folder for data gathered in the experiment for question 2
├── analysis3              # Folder for data gathered in the experiment for question 3
├── README.md              # Current file
├── main.py                # Single-experiment entry point
├── benchmark_runner.py    # Multi-experiment benchmark orchestrator
├── analysis.py            # Post-training analysis and plotting
├── config.py              # CLI argument parser and benchmark configs
├── models.py              # ResNet-50 and VGG-16 definitions
├── optimizers.py          # Optimizer and LR scheduler setup
├── sparse_utils.py        # Sparse masks, gradual pruning, FLOPs calculation
├── train_utils.py         # Training loop, evaluation, metrics
├── data_utils.py          # CIFAR-10/100 data loading and augmentation
├── job.sh                 # SLURM job script for Q1
├── job2.sh                # SLURM job script for Q2
├── job3.sh                # SLURM job script for Q4
└── requirements.txt       # Python dependencies
```

## Setup

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (tested with CUDA 12.6)

### Installation

```bash
pip install -r requirements.txt
```

For CUDA-specific PyTorch builds:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

## Usage

### Running a Single Experiment

```bash
python main.py \
  --arch resnet50 \
  --dataset cifar10 \
  --optimizer sgd_momentum \
  --sparsity 0.9 \
  --lr 0.1 \
  --epochs 160 \
  --seed 42
```

### Running Benchmarks

Each research question can be run independently:

```bash
# Q1 and Q3: Optimizer comparison and stability at x% sparsity
python benchmark_runner.py q1 --data-path ./data_q1
# Q2: Sparsity level sweep with SGD+Momentum
python benchmark_runner.py q2 --data-path ./data_q2
# Q4: Architecture comparison (ResNet-50 vs VGG-16)
python benchmark_runner.py q3 --data-path ./data_q3
# Quick sanity check (10 epochs, single seed)
python benchmark_runner.py quick
```

### Running on SLURM (HPC)

```bash
sbatch job.sh    # Q1 and Q3
sbatch job2.sh   # Q2
sbatch job3.sh   # Q4
```

If the program is run with SLURM jobs, the outputs for the experiment will come with a file e.g. `question1.out` depending on which job you are running.

### Post-Training Analysis

```bash
python analysis.py q1 --output-dir ./analysis_q1
python analysis.py q2 --output-dir ./analysis_q2
python analysis.py q3 --output-dir ./analysis_q3
```

After running the `bash` commands for post-training analysis, analysis folders will show up with graphs that correspond to their respective questions are generated along with heatmaps for full comparisons, stability graphs and a summary.txt file to the question.

## Configuration

### Default Hyperparameters

| Parameter       | Value   |
|-----------------|---------|
| Batch size      | 128     |
| Epochs          | 160     |
| Weight decay    | 5e-4    |
| LR schedule     | Cosine  |
| Warmup epochs   | 5       |
| Seeds           | 42, 123, 456 |

### Optimizer Learning Rates

| Optimizer     | Default LR |
|---------------|-----------|
| SGD           | 0.1       |
| SGD+Momentum  | 0.1       |
| Adam          | 0.0003    |
| RMSProp       | 0.001     |
| Lion          | 0.0001    |

### Sparse Training

The default method is **gradual pruning** (dense-to-sparse), which starts from a fully dense network and incrementally prunes to the desired target sparsity during training. Alternative methods (`oneshot`, `rigl`) can be selected via the `--sparse-method` flag. Alternative CIFAR datasets (`cifar100`) can also be selected via the `--dataset` flag or manually changing the `dataset` variable in the functions under `benchmark_runner.py`.

### Modifiable Variables For Each Question

Under `benchmark_runner.py`:

The `sparsity` variable can be changed to different values ranging from 0.0 to 1.0 under the `run_q1_optimizer_comparison` function to do a comparsion of different test accuracies between optimizers with different sparsity levels.
The `optimizer` variable can be changed to different optimizers such as `adam` under the `run_q3_architecture_comparison` function to compare the difference of optimizer performance throughout different sparsity levels between architecture.

Note: If the function for the research question has been ran before and another experiment with different values need to be conducted, it is advisable to save or create a backup of the results that you have before running it again like the analysis folders used as the data from the experiment will be appended and modified if the specific function under `benchmark_runner.py` is ran more than once. If not, the results may be different from what is expected after running the analysis functions from `analysis.py`. If the data needs to be cumulative like finding overall optimizer stability, then rerunning the experiment with a different sparsity value would be fine. If not, backup the results and delete the corresponding data folders that was generated previously (`./data_q1`, `./data_q2`, `./data_q3`) to the question you want to rerun. 

## Metrics

- **Top-1 / Top-5 Accuracy**
- **Macro F1 Score**
- **Theoretical FLOPs Reduction** (element-wise sparsity)
- **Effective FLOPs Reduction** (block-sparse estimate)
- **Training Time**

## Results

Benchmark results are saved as CSV files under `./benchmark_results/` and JSON files that will be generated per experiment once the functions in `benchmark_runner.py` starts running. Analysis outputs (plots and summary tables) are written to the specified `--output-dir`.
