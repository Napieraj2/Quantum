"""Pure statistical primitives shared by detector alarm calibrations."""

import numpy as np


# Project implementation for comparing proposal §2 scores across check counts.
def standardize(values, centers, scales):
    values, centers, scales = (np.asarray(x, float) for x in (values, centers, scales))
    delta = values - centers
    scores = np.zeros_like(delta, dtype=float)
    np.divide(delta, scales, out=scores, where=scales > 0)
    zero = np.broadcast_to(scales == 0, delta.shape)
    scores[zero & (delta > 0)] = np.inf
    scores[zero & (delta < 0)] = -np.inf
    return scores


# Proposal §2 sets the false-alarm target. The simulation randomizes ties.
def randomized_cutoff(samples, target):
    rank = int(np.ceil((1 - target) * len(samples))) - 1
    cutoff = np.partition(samples, rank, axis=0)[rank]
    above = (samples > cutoff).mean(axis=0)
    tied = (samples == cutoff).mean(axis=0)
    tie_probability = np.divide(
        target - above, tied, out=np.zeros_like(tied, float), where=tied != 0,
    )
    return cutoff, np.clip(tie_probability, 0.0, 1.0)
