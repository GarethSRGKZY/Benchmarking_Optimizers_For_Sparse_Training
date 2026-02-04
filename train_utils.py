import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.metrics import f1_score
from tqdm import tqdm

from sparse_utils import SparseMask, GradualPruner, calculate_flops


class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer,
    sparse_mask: Optional[SparseMask] = None,
    pruner: Optional[GradualPruner] = None,
    epoch: int = 0,
    device: str = 'cuda',
    print_freq: int = 50
) -> Dict[str, float]:
    """
    Train for one epoch
    
    Returns:
        Dictionary with training metrics
    """
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    batch_time = AverageMeter()
    
    all_preds = []
    all_targets = []
    
    end = time.time()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', leave=False)
    for i, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Measure accuracy
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))
        top5.update(acc5, images.size(0))
        
        # Store predictions for F1 calculation
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Apply mask to gradients if using sparse training
        if sparse_mask is not None:
            for name, module in model.named_modules():
                if name in sparse_mask.masks and hasattr(module, 'weight') and module.weight.grad is not None:
                    module.weight.grad *= sparse_mask.masks[name].to(device)
        
        optimizer.step()
        
        # Apply sparse mask to weights
        if sparse_mask is not None:
            sparse_mask.apply_masks()
        
        # Pruning step
        if pruner is not None:
            pruner.step(epoch, i)
        
        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc': f'{top1.avg:.2f}%'
        })
    
    # Calculate F1 score
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    return {
        'loss': losses.avg,
        'top1_acc': top1.avg,
        'top5_acc': top5.avg,
        'f1_score': f1,
        'batch_time': batch_time.avg
    }


def evaluate(
    model: nn.Module,
    test_loader,
    criterion: nn.Module,
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    Evaluate model on test set
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc='Evaluating', leave=False):
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1, images.size(0))
            top5.update(acc5, images.size(0))
            
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    return {
        'loss': losses.avg,
        'top1_acc': top1.avg,
        'top5_acc': top5.avg,
        'f1_score': f1
    }


def train_model(
    model: nn.Module,
    train_loader,
    test_loader,
    optimizer,
    scheduler,
    epochs: int,
    device: str = 'cuda',
    sparse_mask: Optional[SparseMask] = None,
    pruner: Optional[GradualPruner] = None,
    print_freq: int = 50,
    save_path: Optional[str] = None
) -> Dict:
    """
    Full training loop
    
    Returns:
        Dictionary with training history and final metrics
    """
    criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'test_loss': [],
        'test_acc': [],
        'test_f1': [],
        'lr': [],
        'sparsity': []
    }
    
    best_acc = 0.0
    
    for epoch in range(epochs):
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer,
            sparse_mask=sparse_mask, pruner=pruner,
            epoch=epoch, device=device, print_freq=print_freq
        )
        
        # Evaluate
        test_metrics = evaluate(model, test_loader, criterion, device)
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Calculate current sparsity
        current_sparsity = 0.0
        if sparse_mask is not None:
            current_sparsity = sparse_mask.get_total_sparsity()
        
        # Log metrics
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['top1_acc'])
        history['train_f1'].append(train_metrics['f1_score'])
        history['test_loss'].append(test_metrics['loss'])
        history['test_acc'].append(test_metrics['top1_acc'])
        history['test_f1'].append(test_metrics['f1_score'])
        history['lr'].append(current_lr)
        history['sparsity'].append(current_sparsity)
        
        # Print progress
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_metrics['loss']:.4f} | "
              f"Train Acc: {train_metrics['top1_acc']:.2f}% | "
              f"Test Acc: {test_metrics['top1_acc']:.2f}% | "
              f"Test F1: {test_metrics['f1_score']:.4f} | "
              f"Sparsity: {current_sparsity*100:.1f}% | "
              f"LR: {current_lr:.6f}")
        
        # Save best model
        if test_metrics['top1_acc'] > best_acc:
            best_acc = test_metrics['top1_acc']
            if save_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'sparse_mask': sparse_mask.masks if sparse_mask else None
                }, save_path)
    
    # Calculate final FLOPs
    flops_info = calculate_flops(model, sparse_mask=sparse_mask)
    
    return {
        'history': history,
        'best_acc': best_acc,
        'final_test_acc': history['test_acc'][-1],
        'final_test_f1': history['test_f1'][-1],
        'final_sparsity': history['sparsity'][-1],
        'flops': flops_info
    }


def count_nonzero_params(model: nn.Module) -> Tuple[int, int]:
    """Count total and non-zero parameters"""
    total = 0
    nonzero = 0
    
    for param in model.parameters():
        total += param.numel()
        nonzero += (param != 0).sum().item()
    
    return total, nonzero
