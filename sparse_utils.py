import torch
import torch.nn as nn
import numpy as np
import math
from typing import Dict, List, Tuple, Optional

# Manage Sparse Mask for NN layers
class SparseMask:
    def __init__(self, model, density=1.0, sparse_init='erk'):
        """
        Args:
            model: Neural network model
            density: Target density (1 - sparsity)
            sparse_init: Initialization method ('uniform', 'erk', 'random')
        """
        self.model = model
        self.density = density
        self.sparse_init = sparse_init
        self.masks: Dict[str, torch.Tensor] = {}
        self.names: List[str] = []
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.names.append(name)
                self.masks[name] = torch.ones_like(module.weight.data)
        
        # Initialize masks based on density
        if density < 1.0:
            self.init_masks()
    
    def init_masks(self):
        """Initialize masks based on sparse_init method"""
        if self.sparse_init == 'uniform':
            self.uniform_init()
        elif self.sparse_init == 'erk':
            self.erk_init()
        elif self.sparse_init == 'random':
            self.random_init()
        else:
            raise ValueError(f"Unknown sparse_init: {self.sparse_init}")
    
    def uniform_init(self):
        """
        Uniform sparsity across all layers
        """
        for name, module in self.model.named_modules():
            if name in self.names:
                mask = self.masks[name]
                num_params = mask.numel()
                num_keep = int(num_params * self.density)
                
                # Random selection
                flat_mask = mask.view(-1)
                indices = torch.randperm(num_params)[:num_params - num_keep]
                flat_mask[indices] = 0
    
    def erk_init(self):
        total_params = 0
        layer_params = {}
        
        for name, module in self.model.named_modules():
            if name in self.names:
                layer_params[name] = module.weight.numel()
                total_params += layer_params[name]
        
        # Calculate ERK ratios
        erk_ratios = {}
        for name, module in self.model.named_modules():
            if name in self.names:
                if isinstance(module, nn.Conv2d):
                    fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                    fan_out = module.out_channels
                    erk_ratios[name] = (fan_in + fan_out) / (fan_in * fan_out)
                else:
                    fan_in = module.in_features
                    fan_out = module.out_features
                    erk_ratios[name] = (fan_in + fan_out) / (fan_in * fan_out)
        
        total_erk = sum(erk_ratios[n] * layer_params[n] for n in self.names)
        
        for name in self.names:
            layer_density = self.density * erk_ratios[name] * total_params / total_erk
            layer_density = min(1.0, layer_density)  # Cap at 1.0
            
            mask = self.masks[name]
            num_params = mask.numel()
            num_keep = int(num_params * layer_density)
            num_keep = max(1, num_keep)  # Keep at least 1
            
            flat_mask = mask.view(-1)
            flat_mask.zero_()
            indices = torch.randperm(num_params)[:num_keep]
            flat_mask[indices] = 1
    
    def random_init(self):
        for name in self.names:
            mask = self.masks[name]
            self.masks[name] = (torch.rand_like(mask) < self.density).float()
    
    def apply_masks(self):
        for name, module in self.model.named_modules():
            if name in self.masks:
                module.weight.data *= self.masks[name].to(module.weight.device)
    
    def get_mask(self, name):
        return self.masks.get(name)
    
    def set_mask(self, name, mask):
        self.masks[name] = mask
    
    def get_total_sparsity(self):
        total_zeros = 0
        total_params = 0
        
        for name in self.names:
            mask = self.masks[name]
            total_zeros += (mask == 0).sum().item()
            total_params += mask.numel()
        
        return total_zeros / total_params if total_params > 0 else 0.0
    
    def get_layer_sparsities(self):
        """Get sparsity for each layer"""
        sparsities = {}
        for name in self.names:
            mask = self.masks[name]
            sparsities[name] = (mask == 0).sum().item() / mask.numel()
        return sparsities

# GraNet Magnitude Pruning
class GradualPruner:
    def __init__(self, model, sparse_mask, init_density=1.0, final_density=0.1, prune_rate=0.5,
        begin_epoch=0, 
        end_epoch=100, #End Pruning at n epochs
        update_frequency=100, 
        method='granet' #Change sparse methods to either GraNet, GMP or RigL
    ):
        self.model = model
        self.sparse_mask = sparse_mask
        self.init_density = init_density
        self.final_density = final_density
        self.prune_rate = prune_rate
        self.begin_epoch = begin_epoch
        self.end_epoch = end_epoch
        self.update_frequency = update_frequency
        self.method = method
        
        self.current_density = init_density
        self.step_count = 0
    
    def get_current_density(self, epoch: int) -> float:
        """Calculate current density based on training progress"""
        if epoch < self.begin_epoch:
            return self.init_density
        if epoch >= self.end_epoch:
            return self.final_density
        
        # Cubic schedule (following GraNet)
        progress = (epoch - self.begin_epoch) / (self.end_epoch - self.begin_epoch)
        density = self.final_density + (self.init_density - self.final_density) * (1 - progress) ** 3
        return density
    
    def step(self, epoch: int, iteration: int):
        """Perform one pruning/regrowth step"""
        self.step_count += 1
        
        if self.step_count % self.update_frequency != 0:
            return
        
        target_density = self.get_current_density(epoch)

        if self.method == 'gmp':
            self.prune_to_density(target_density)
        elif self.method == 'granet':
            self.granet_update(target_density)
        elif self.method == 'rigl':
            self.rigl_update(target_density)
        
        self.current_density = target_density
        self.sparse_mask.apply_masks()

    def prune_to_density(self, target_density):
        """Simple magnitude-based pruning to target density"""
        for name, module in self.model.named_modules():
            if name in self.sparse_mask.names:
                weight = module.weight.data.abs()
                mask = self.sparse_mask.masks[name]
                
                num_params = mask.numel()
                num_keep = int(num_params * target_density)
                num_keep = max(1, num_keep)
                
                # Get threshold
                flat_weight = weight.view(-1)
                if num_keep < num_params:
                    threshold = torch.topk(flat_weight, num_keep, largest=True)[0][-1]
                    new_mask = (weight >= threshold).float()
                else:
                    new_mask = torch.ones_like(mask)
                
                self.sparse_mask.masks[name] = new_mask.to(mask.device)
    
    def granet_update(self, target_density):
        """
        Prunes low-magnitude weights and regrows based on gradient magnitude
        """
        for name, module in self.model.named_modules():
            if name in self.sparse_mask.names:
                weight = module.weight.data
                mask = self.sparse_mask.masks[name].to(weight.device)
                
                active_weight = weight * mask
                
                num_params = mask.numel()
                target_nonzero = int(num_params * target_density)
                current_nonzero = int(mask.sum().item())
                
                if current_nonzero <= target_nonzero:
                    continue
                
                num_prune = int(current_nonzero * self.prune_rate)
                
                if num_prune <= 0:
                    continue
                
                active_weights_flat = active_weight.view(-1)
                mask_flat = mask.view(-1)
                
                active_indices = torch.where(mask_flat > 0)[0]
                active_values = active_weights_flat[active_indices].abs()
                
                _, prune_indices = torch.topk(active_values, num_prune, largest=False)
                indices_to_prune = active_indices[prune_indices]
                
                mask_flat[indices_to_prune] = 0
                
                if self.method == 'granet' and module.weight.grad is not None:
                    grad = module.weight.grad.data.abs()
                    grad_flat = grad.view(-1)
                    
                    inactive_indices = torch.where(mask_flat == 0)[0]
                    inactive_grads = grad_flat[inactive_indices]
                    
                    current_after_prune = current_nonzero - num_prune
                    num_regrow = max(0, target_nonzero - current_after_prune)
                    num_regrow = min(num_regrow, len(inactive_indices))
                    
                    if num_regrow > 0:
                        _, regrow_indices = torch.topk(inactive_grads, num_regrow, largest=True)
                        indices_to_regrow = inactive_indices[regrow_indices]
                        mask_flat[indices_to_regrow] = 1
                
                self.sparse_mask.masks[name] = mask_flat.view(mask.shape)

    def rigl_update(self, target_density):
        for name, module in self.model.named_modules():
            if name in self.sparse_mask.names:
                weight = module.weight.data
                mask = self.sparse_mask.masks[name].to(weight.device)
                
                current_nonzero = int(mask.sum().item())
                num_update = int(current_nonzero * self.prune_rate)
                
                if num_update <= 0 or module.weight.grad is None:
                    continue
                active_weight = (weight * mask).view(-1)
                mask_flat = mask.view(-1)
                
                active_indices = torch.where(mask_flat > 0)[0]
                active_values = active_weight[active_indices].abs()
                
                _, prune_indices = torch.topk(active_values, num_update, largest=False)
                indices_to_prune = active_indices[prune_indices]
                mask_flat[indices_to_prune] = 0
                
                grad = module.weight.grad.data.abs().view(-1)
                inactive_indices = torch.where(mask_flat == 0)[0]
                inactive_grads = grad[inactive_indices]
                
                _, regrow_indices = torch.topk(inactive_grads, num_update, largest=True)
                indices_to_regrow = inactive_indices[regrow_indices]
                mask_flat[indices_to_regrow] = 1
                
                self.sparse_mask.masks[name] = mask_flat.view(mask.shape)

def spatial_positions(output_shape):
    """how many times each filter is applied."""
    batch, _, out_h, out_w = output_shape
    return batch * out_h * out_w

def dense_flops(module, input_shape, output_shape):
    """Dense FLOPs for a Conv2d or Linear layer."""
    if isinstance(module, nn.Conv2d):
        kernel_h, kernel_w = module.kernel_size
        in_c_per_group = module.in_channels // module.groups
        _, out_c, _, _ = output_shape
        weight_ops = kernel_h * kernel_w * in_c_per_group * out_c
        return weight_ops * spatial_positions(output_shape) * 2
    else:
        return module.in_features * module.out_features * input_shape[0] * 2

def nonzero_flops(module, mask, input_shape, output_shape):
    """Theoretical sparse FLOPs only non-zero weights cost anything."""
    nonzero = mask.count_nonzero().item()
    if isinstance(module, nn.Conv2d):
        return nonzero * spatial_positions(output_shape) * 2
    else:
        return nonzero * input_shape[0] * 2

def _count_active_weight_slots(mask, block_size):
    """
    How many weight slots cost FLOPs under block-sparse execution.
    """
    flat = mask.reshape(-1)
    num_weights = flat.numel()
 
    remainder = num_weights % block_size
    if remainder != 0:
        flat = torch.cat([flat, torch.ones(block_size - remainder, device=flat.device)])
 
    blocks = flat.reshape(-1, block_size)
    dense_blocks = (blocks.sum(dim=1) > 0).sum().item()
 
    return min(dense_blocks * block_size, num_weights)

def block_sparse_flops(module, mask, input_shape, output_shape, block_size=16):
    """Practical FLOPs estimate. Only fully-zero blocks are skipped."""
    active_slots = _count_active_weight_slots(mask, block_size)
    if isinstance(module, nn.Conv2d):
        return active_slots * spatial_positions(output_shape) * 2
    else:
        return active_slots * input_shape[0] * 2

def layer_flops(module, mask, input_shape, output_shape, block_size=16):
    """
    Compute all three FLOPs estimates for a single layer.
    """
    dense = dense_flops(module, input_shape, output_shape)
 
    if mask is not None:
        device_mask = mask.to(module.weight.device)
        theoretical = nonzero_flops(module, device_mask, input_shape, output_shape)
        block = block_sparse_flops(module, device_mask, input_shape, output_shape, block_size)
    else:
        theoretical = dense
        block = dense
    return {'dense': dense, 'sparse_theoretical': theoretical, 'sparse_block': block}

def calculate_flops(model, input_size=(1, 3, 32, 32), sparse_mask=None, block_size=16):
    """
    Returns results of:
        total_flops: dense FLOPs (no sparsity at all)
        sparse_flops: theoretical sparse FLOPs
        block_sparse_flops: only fully-zero blocks are skipped
        flops_reduction: theoretical FLOPs reduction
        effective_reduction: block-sparse FLOPs reduction
        layer_flops: per-layer breakdown
    """
    per_layer: Dict[str, Dict[str, int]] = {}
    hooks = []

    def make_hook(name, mask):
        def hook(module, inputs, output):
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                return
            per_layer[name] = layer_flops(
                module, mask, inputs[0].shape, output.shape, block_size
            )
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            mask = sparse_mask.masks.get(name) if sparse_mask else None
            hooks.append(module.register_forward_hook(make_hook(name, mask)))

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_size, device=device))
    model.train()
 
    for h in hooks:
        h.remove()

    total_flops = sum(v['dense'] for v in per_layer.values())
    sparse_flops = sum(v['sparse_theoretical'] for v in per_layer.values())
    block_sparse_flops = sum(v['sparse_block'] for v in per_layer.values())

    return {
        'total_flops': total_flops,
        'sparse_flops': sparse_flops,
        'block_sparse_flops': block_sparse_flops,
        'flops_reduction': 1 - sparse_flops / total_flops if total_flops else 0,
        'effective_reduction': 1 - block_sparse_flops / total_flops if total_flops else 0,
        'block_size': block_size,
        'layer_flops': per_layer,
    }