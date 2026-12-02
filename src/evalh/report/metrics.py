from collections.abc import Sequence
from typing import TypedDict

import numpy as np


class Estimate(TypedDict):
    value: float
    low: float
    high: float


def bootstrap(values: Sequence[bool], seed: int, draws: int = 2000) -> Estimate:
    if not values:
        raise ValueError("at least one observation is required")
    vector = np.asarray(values, dtype=np.bool_)
    generator = np.random.default_rng(seed)
    means = np.empty(draws)
    batch = max(1, min(256, 1_000_000 // len(vector)))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        indices = generator.integers(len(vector), size=(size, len(vector)))
        means[start : start + size] = vector[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"value": float(vector.mean()), "low": float(low), "high": float(high)}
