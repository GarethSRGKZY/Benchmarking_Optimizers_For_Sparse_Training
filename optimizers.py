#pytorch optimizer imports (no Lion preset)
import math
import torch
from lion_pytorch import Lion
from torch.optim import Optimizer

#Optimizers for experiment
def get_optimizer(model, optimizer_name, lr, weight_decay = 5e-4,
                  momentum = 0.9, beta1 = 0.9, beta2 = 0.999):
    params = model.parameters()
    
    if optimizer_name == 'sgd':
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    
    elif optimizer_name == 'sgd_momentum':
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    
    elif optimizer_name == 'adam':
        return torch.optim.Adam(params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
    
    elif optimizer_name == 'adamw':
        return torch.optim.AdamW(params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
    
    elif optimizer_name == 'rmsprop':
        return torch.optim.RMSprop(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    elif optimizer_name == 'lion':
        return Lion(params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
    
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

def get_scheduler(optimizer, scheduler_name, epochs, warmup_epochs = 5,
                  milestones = None, gamma = 0.1):
    if scheduler_name == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=0
        )
    elif scheduler_name == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=epochs // 3, gamma=gamma
        )
    elif scheduler_name == 'multistep':
        if milestones is None:
            milestones = [epochs // 2, 3 * epochs // 4]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    return scheduler


class WarmupScheduler:
    def __init__(self, optimizer, scheduler, warmup_epochs: int, warmup_lr: float = 0.0):
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.warmup_lr = warmup_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
    
    def step(self, epoch: Optional[int] = None):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            alpha = self.current_epoch / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.warmup_lr + alpha * (self.base_lrs[i] - self.warmup_lr)
        else:
            self.scheduler.step()
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


# Default learning rates for each optimizer
DEFAULT_LRS = {
    'sgd': 0.1,
    'sgd_momentum': 0.1,
    'adam': 0.001,
    'adamw': 0.001,
    'rmsprop': 0.01,
    'lion': 0.0001
}

def get_default_lr(optimizer_name):
    return DEFAULT_LRS.get(optimizer_name, 0.01)