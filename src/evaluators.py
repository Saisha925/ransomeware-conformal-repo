"""ICE, CCE (paper / agree / soft vote) and a probability-only baseline.

Each 'Member' = one Logistic Regression trained on the train part of a split, plus the
reference bank and thresholds learned on that split's calibration part.
`mode` ('random' or 'family') only changes HOW the splits were made (see splits.inner_folds).
"""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from .scores import ReferenceBank
from .thresholds import search_thresholds


def make_lr(cfg):
    return LogisticRegression(C=cfg.lr_C, class_weight="balanced",
                              solver="liblinear", max_iter=cfg.lr_max_iter)


class Member:
    def __init__(self, X, y, train_pos, cal_pos, cfg, seed, use_pvalue=True):
        self.use_pvalue = use_pvalue
        self.model = make_lr(cfg).fit(X[train_pos], y[train_pos])
        proba = self.model.predict_proba(X[cal_pos])
        pred = proba.argmax(1)
        y_cal = y[cal_pos]
        self.bank = ReferenceBank(proba, y_cal)
        if use_pvalue:
            score = self.bank.pvalue_loo(proba, pred, y_cal)
        else:                                    # baseline: raw probability of the predicted class
            score = proba[np.arange(len(pred)), pred]
        self.tau, self.cal_rejection = search_thresholds(
            score, pred, y_cal, cfg.max_cal_rejection, cfg.search_iters, cfg.search_patience, seed)

    def score(self, X):
        proba = self.model.predict_proba(X)
        return proba

    def trust(self, proba, labels):
        if self.use_pvalue:
            return self.bank.pvalue(proba, labels)
        return proba[np.arange(len(labels)), labels]


class ICE:
    """One model, one calibration part. Rejects when the trust score is below the class threshold."""

    def __init__(self, X, y, folds, cfg, seed, use_pvalue=True):
        t0 = time.perf_counter()
        tr, ca = folds[0]
        self.m = Member(X, y, tr, ca, cfg, seed, use_pvalue)
        self.fit_time = time.perf_counter() - t0
        self.cal_rejection = self.m.cal_rejection

    def predict(self, X):
        t0 = time.perf_counter()
        proba = self.m.score(X)
        pred = proba.argmax(1)
        trust = self.m.trust(proba, pred)
        accept = trust >= self.m.tau[pred]
        return dict(pred=pred, accept=accept, reliability=trust, time=time.perf_counter() - t0)


class CCE:
    """k models (one per fold), each with its own reference bank and thresholds.

    Base prediction for every CCE variant = majority vote of the k models.
    vote='paper': TRANSCENDENT's rule. Each model judges ITS OWN prediction against its own
                  threshold; accept if at least `quorum` models accept (no class agreement needed).
    vote='agree': stricter variant. A model counts only if its own prediction equals the majority
                  class and it accepts that class. Accept if at least `quorum` models count.
    vote='soft' : our variant. Average of (p-value - own threshold) for the majority class; accept if >= 0.
    """

    def __init__(self, X, y, folds, cfg, seed, vote="paper"):
        t0 = time.perf_counter()
        self.members = [Member(X, y, tr, ca, cfg, seed + j) for j, (tr, ca) in enumerate(folds)]
        self.fit_time = time.perf_counter() - t0
        self.quorum = cfg.vote_quorum
        self.vote = vote
        # average of the members' own calibration rejection rates (an approximation: the exact
        # ensemble rate cannot be measured on calibration folds without leakage)
        self.cal_rejection = float(np.mean([m.cal_rejection for m in self.members]))

    def predict(self, X):
        t0 = time.perf_counter()
        k = len(self.members)
        probas = [m.score(X) for m in self.members]
        own = np.array([p.argmax(1) for p in probas])                       # (k, n) each model's own label
        yhat = (own.sum(0) * 2 > k).astype(int)                             # majority vote of the models
        trusts = np.array([m.trust(p, yhat) for m, p in zip(self.members, probas)])   # (k, n)
        taus = np.array([m.tau[yhat] for m in self.members])                          # (k, n)
        if self.vote == "paper":
            accepts = np.array([m.trust(p, o) >= m.tau[o] for m, p, o in zip(self.members, probas, own)])
            accept = accepts.sum(0) >= self.quorum
        elif self.vote == "agree":
            accept = ((trusts >= taus) & (own == yhat)).sum(0) >= self.quorum
        elif self.vote == "soft":
            accept = (trusts - taus).mean(0) >= 0.0
        else:
            raise ValueError(f"unknown vote '{self.vote}'")
        return dict(pred=yhat, accept=accept, reliability=trusts.mean(0), time=time.perf_counter() - t0)
