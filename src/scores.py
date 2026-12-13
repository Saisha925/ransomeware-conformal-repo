"""Nonconformity scores, class-conditional p-values, and leave-one-out calibration p-values."""
import numpy as np


def nonconformity(proba, labels):
    """alpha(x, c) = 1 - P(c | x). proba: (n, 2). labels: (n,) class index per row."""
    return 1.0 - proba[np.arange(len(labels)), labels]


class ReferenceBank:
    """Per-class reference scores from calibration files whose TRUE label is that class."""

    def __init__(self, proba_cal, y_cal):
        a = nonconformity(proba_cal, y_cal)
        self.scores = {c: np.sort(a[y_cal == c]) for c in (0, 1)}

    def pvalue(self, proba, labels):
        """p_c(x) = #{ref scores of class c >= alpha(x, c)} / n_c, for a chosen class per row."""
        a = nonconformity(proba, labels)
        out = np.empty(len(labels))
        for c in (0, 1):
            m = labels == c
            ref = self.scores[c]
            # count of ref >= a  ==  n - (number of ref < a)
            out[m] = (len(ref) - np.searchsorted(ref, a[m], side="left")) / max(len(ref), 1)
        return out

    def pvalue_loo(self, proba, labels, y_true):
        """Calibration p-values with the file's own score removed from the bank."""
        a = nonconformity(proba, labels)
        out = np.empty(len(labels))
        for c in (0, 1):
            m = labels == c
            ref = self.scores[c]
            n = len(ref)
            ge = n - np.searchsorted(ref, a[m], side="left")
            own = (y_true[m] == c)              # own score sits in this bank only if true class == c
            ge = ge - own.astype(int)           # a file always counts itself (alpha >= alpha), remove it
            den = n - own.astype(int)
            out[m] = ge / np.maximum(den, 1)
        return out
