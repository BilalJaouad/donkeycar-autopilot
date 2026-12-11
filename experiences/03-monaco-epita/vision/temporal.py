"""Causal image history shared by training and live inference."""
import numpy as np


def history_indices(times, current, frames=3, interval=.15):
    """Never use future images; repeat the first frame during startup."""
    targets = times[current] - np.arange(frames - 1, -1, -1) * interval
    return np.clip(np.searchsorted(times, targets, side='right') - 1, 0, current)
