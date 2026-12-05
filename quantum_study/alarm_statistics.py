"""Pure statistical primitives shared by detector alarm calibrations."""

import numpy as np
from scipy.special import betainc, betaincinv


# Project implementation for comparing proposal §2 scores across check counts.
def standardize(values, centers, scales):
    values, centers, scales = (np.asarray(x, float) for x in (values, centers, scales))
    if np.isnan(values).any() or not np.isfinite(centers).all():
        raise ValueError("scores cannot contain NaN and centers must be finite")
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("score scales must be finite and nonnegative")
    delta = values - centers
    scores = np.zeros_like(delta, dtype=float)
    np.divide(delta, scales, out=scores, where=scales > 0)
    zero = np.broadcast_to(scales == 0, delta.shape)
    scores[zero & (delta > 0)] = np.inf
    scores[zero & (delta < 0)] = -np.inf
    return scores


# Proposal §2 sets the false-alarm target. The simulation randomizes ties.
def randomized_cutoff(samples, target):
    if not np.isscalar(target) or not 0 < target < 1:
        raise ValueError("target false-alarm probability must lie strictly between zero and one")
    samples = np.asarray(samples, dtype=float)
    if not samples.ndim or not len(samples) or np.isnan(samples).any():
        raise ValueError("cutoff samples must be nonempty and cannot contain NaN")
    rank = int(np.ceil((1 - target) * len(samples))) - 1
    cutoff = np.partition(samples, rank, axis=0)[rank]
    above = (samples > cutoff).mean(axis=0)
    tied = (samples == cutoff).mean(axis=0)
    # Each cutoff is a sample value, so its empirical tie mass is positive.
    tie_probability = np.asarray((target - above) / tied, dtype=float)
    return cutoff, np.clip(tie_probability, 0.0, 1.0)


# Mannalath, Zapatero, and Curty (2025), Appendix IV, Eq. (60).
def bernoulli_interval(errors, trials, *, tail_probability=0.025):
    """Bound the mean rate of independent Bernoulli trials, per tail."""
    errors = np.asarray(errors)
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if np.any(~np.isfinite(errors) | (errors < 0) | (errors > trials) | (errors != np.floor(errors))):
        raise ValueError("errors must be integer counts between zero and trials")
    if not 0 < tail_probability <= 0.25:
        raise ValueError("tail probability must be in (0, 0.25]")

    def lower(counts):
        # Use a positive beta shape even for zero counts, then set their lower bound to zero.
        a = np.maximum(counts, 1)
        b = trials - a + 1
        transition = betainc(a, b, (a - 1) / trials)
        beta_bound = betaincinv(a, b, tail_probability)
        linear_bound = a / trials - (1 - tail_probability) / (trials * (1 - transition))
        return np.where(counts == 0, 0, np.where(tail_probability <= transition, beta_bound, linear_bound))

    return lower(errors), 1 - lower(trials - errors)
