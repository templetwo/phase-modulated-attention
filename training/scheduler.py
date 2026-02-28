"""Learning rate scheduler: cosine with linear warmup."""

import math
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    """Cosine annealing with linear warmup.

    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of linear warmup steps
        max_steps: Total training steps
        min_lr_ratio: Minimum LR as fraction of peak LR
    """
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)
