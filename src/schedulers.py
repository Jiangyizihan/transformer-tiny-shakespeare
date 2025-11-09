\
import math

class WarmupCosine:
    """
    Warmup linearly to lr, then cosine decay to min_lr.
    step() should be called every optimizer step.
    """
    def __init__(self, optimizer, warmup_steps, total_steps, base_lr, min_lr=1e-5):
        self.optimizer = optimizer
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(self.warmup_steps+1, int(total_steps))
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.step_num = 0

    def get_lr(self, step):
        if step < self.warmup_steps:
            return self.base_lr * (step / self.warmup_steps)
        # cosine phase
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def step(self):
        self.step_num += 1
        lr = self.get_lr(self.step_num)
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr
