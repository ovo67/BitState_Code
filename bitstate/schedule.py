"""Learning-rate schedules shared by scale-pretraining entry points."""

from dataclasses import dataclass
import math


@dataclass
class LinearWarmupCosineDecay:
    """Linearly warm up, then cosine-decay to a non-zero LR factor."""

    total_steps: int
    warmup_steps: int
    warmup_start_factor: float = 0.01
    min_factor: float = 0.1

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError("total_steps must be positive")
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("warmup_steps must be in [0, total_steps)")
        if not 0 < self.warmup_start_factor <= 1:
            raise ValueError("warmup_start_factor must be in (0, 1]")
        if not 0 < self.min_factor <= 1:
            raise ValueError("min_factor must be in (0, 1]")

    def __call__(self, step: int) -> float:
        step = min(max(int(step), 0), self.total_steps)
        if self.warmup_steps and step <= self.warmup_steps:
            progress = step / self.warmup_steps
            return self.warmup_start_factor + (
                1.0 - self.warmup_start_factor
            ) * progress

        decay_steps = self.total_steps - self.warmup_steps
        progress = (step - self.warmup_steps) / decay_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_factor + (1.0 - self.min_factor) * cosine
