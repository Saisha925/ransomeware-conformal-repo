"""Random-search threshold calibration (as in the base paper's Algorithm 1).

Goal: pick one threshold per PREDICTED class that maximises F1 of retained ransomware-positive
predictions, while rejecting at most `max_rejection` of the calibration predictions.
Only calibration data is used, never the outer test labels.
"""
import numpy as np


def retained_positive_f1(y, pred, retained):
    tp = np.sum((pred == 1) & (y == 1) & retained)
    fp = np.sum((pred == 1) & (y == 0) & retained)
    fn = np.sum((pred == 0) & (y == 1) & retained)
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2 * tp / denom


def search_thresholds(score, pred, y, max_rejection, iters, patience, seed):
    """score: trust score per calibration sample (p-value, or max probability for the baseline).
    Returns (tau array of length 2 indexed by predicted class, calibration rejection rate)."""
    rng = np.random.RandomState(seed)
    best_tau = np.zeros(2)                       # accept everything
    best_f = retained_positive_f1(y, pred, np.ones(len(y), dtype=bool))
    best_rej = 0.0
    stale = 0
    for _ in range(iters):
        tau = rng.uniform(0.0, 1.0, size=2)
        retained = score >= tau[pred]
        rej = 1.0 - retained.mean()
        if rej > max_rejection:
            stale += 1
        else:
            f = retained_positive_f1(y, pred, retained)
            # better F1, or same F1 with fewer rejections (deterministic tie-break)
            if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and rej < best_rej):
                improved = f > best_f + 1e-12
                best_tau, best_f, best_rej = tau, f, rej
                stale = 0 if improved else stale + 1
            else:
                stale += 1
        if stale >= patience:
            break
    return best_tau, best_rej
