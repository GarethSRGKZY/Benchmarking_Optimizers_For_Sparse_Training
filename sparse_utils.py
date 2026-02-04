import torch
import torch.nn as nn
import numpy as np
import math
from typing import Dict, List, Tuple, Optional

# Manage Sparse Mask for NN layers
class SparseMask:
    def __init__(self, model: nn.Module, density: float = 1.0, sparse_init: str = 'erk'):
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
            self._init_masks()
    
    def _init_masks(self):
        """Initialize masks based on sparse_init method"""
        if self.sparse_init == 'uniform':
            self._uniform_init()
        elif self.sparse_init == 'erk':
            self._erk_init()
        elif self.sparse_init == 'random':
            self._random_init()
        else:
            raise ValueError(f"Unknown sparse_init: {self.sparse_init}")
    
    def _uniform_init(self):
        """Uniform sparsity across all layers"""
        for name, module in self.model.named_modules():
            if name in self.names:
                mask = self.masks[name]
                num_params = mask.numel()
                num_keep = int(num_params * self.density)
                
                # Random selection
                flat_mask = mask.view(-1)
                indices = torch.randperm(num_params)[:num_params - num_keep]
                flat_mask[indices] = 0
    
    def _erk_init(self):
        """
        Erdos-Renyi-Kernel (ERK) initialization
        Distributes sparsity based on layer dimensions
        """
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
                    erk_ratios[name] = (fan_in + fan_out) / fan_in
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
    
    def _random_init(self):
        """Random initialization with target density"""
        for name in self.names:
            mask = self.masks[name]
            self.masks[name] = (torch.rand_like(mask) < self.density).float()
    
    def apply_masks(self):
        """Apply masks to model weights"""
        for name, module in self.model.named_modules():
            if name in self.masks:
                module.weight.data *= self.masks[name].to(module.weight.device)
    
    def get_mask(self, name: str) -> torch.Tensor:
        """Get mask for a specific layer"""
        return self.masks.get(name)
    
    def set_mask(self, name: str, mask: torch.Tensor):
        """Set mask for a specific layer"""
        self.masks[name] = mask
    
    def get_total_sparsity(self) -> float:
        """Calculate total sparsity across all masked layers"""
        total_zeros = 0
        total_params = 0
        
        for name in self.names:
            mask = self.masks[name]
            total_zeros += (mask == 0).sum().item()
            total_params += mask.numel()
        
        return total_zeros / total_params if total_params > 0 else 0.0
    
    def get_layer_sparsities(self) -> Dict[str, float]:
        """Get sparsity for each layer"""
        sparsities = {}
        for name in self.names:
            mask = self.masks[name]
            sparsities[name] = (mask == 0).sum().item() / mask.numel()
        return sparsities

# GraNet Magnitude Pruning
class GradualPruner:
    def __init__(
        self,
        model: nn.Module,
        sparse_mask: SparseMask,
        init_density: float = 1.0,
        final_density: float = 0.1,
        prune_rate: float = 0.5,
        begin_epoch: int = 0,
        end_epoch: int = 100,
        update_frequency: int = 100,
        method: str = 'granet'  # 'granet', 'gmp', 'rigl'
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
            self._prune_to_density(target_density)
        elif self.method == 'granet':
            self._granet_update(target_density)
        elif self.method == 'rigl':
            self._rigl_update(target_density)
        
        self.current_density = target_density
        self.sparse_mask.apply_masks()
    
    def _prune_to_density(self, target_density: float):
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
    
    def _granet_update(self, target_density: float):
        """
        GraNet: Gradual pruning with neuroregeneration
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
                num_prune = min(num_prune, current_nonzero - target_nonzero)
                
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
                    
                    num_regrow = min(num_prune, len(inactive_indices))
                    if num_regrow > 0:
                        _, regrow_indices = torch.topk(inactive_grads, num_regrow, largest=True)
                        indices_to_regrow = inactive_indices[regrow_indices]
                        mask_flat[indices_to_regrow] = 1
                
                self.sparse_mask.masks[name] = mask_flat.view(mask.shape)
    
    def _rigl_update(self, target_density: float):
        """
        RigL: Rigged Lottery update
        """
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


def calculate_flops(model: nn.Module, input_size: Tuple[int, ...] = (1, 3, 32, 32), 
                    sparse_mask: Optional[SparseMask] = None) -> Dict[str, float]:
    """
    Calculate FLOPs for the model
    If sparse_mask is provided, calculate sparse FLOPs
    """
    total_flops = 0
    sparse_flops = 0
    
    def conv_flops(module, input_shape, output_shape):
        batch, in_c, in_h, in_w = input_shape
        batch, out_c, out_h, out_w = output_shape
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels // module.groups)
        flops = kernel_ops * out_c * out_h * out_w * batch
        return flops * 2  # multiply-add
    
    def linear_flops(module, input_shape, output_shape):
        batch = input_shape[0]
        flops = module.in_features * module.out_features * batch
        return flops * 2  # multiply-add
    
    hooks = []
    layer_flops = {}
    
    def hook_fn(name, sparsity=0.0):
        def hook(module, input, output):
            nonlocal total_flops, sparse_flops
            
            if isinstance(module, nn.Conv2d):
                flops = conv_flops(module, input[0].shape, output.shape)
            elif isinstance(module, nn.Linear):
                flops = linear_flops(module, input[0].shape, output.shape)
            else:
                return
            
            total_flops += flops
            sparse_flops += flops * (1 - sparsity)
            layer_flops[name] = {'dense': flops, 'sparse': flops * (1 - sparsity)}
        return hook
    
    # Register hooks
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            sparsity = 0.0
            if sparse_mask and name in sparse_mask.masks:
                mask = sparse_mask.masks[name]
                sparsity = (mask == 0).sum().item() / mask.numel()
            hooks.append(module.register_forward_hook(hook_fn(name, sparsity)))
    
    # Forward pass
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)
    model.eval()
    with torch.no_grad():
        model(dummy_input)
    model.train()
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    return {
        'total_flops': total_flops,
        'sparse_flops': sparse_flops,
        'flops_reduction': 1 - (sparse_flops / total_flops) if total_flops > 0 else 0,
        'layer_flops': layer_flops
    }
