"""ICE, CCE (hard vote), CCE (soft vote) and a probability-only baseline.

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
    """k models (one per fold). vote='hard': at least `quorum` models accept the same class.
    vote='soft': accept if the average margin (trust - own threshold) is >= 0."""

    def __init__(self, X, y, folds, cfg, seed, vote="hard"):
        t0 = time.perf_counter()
        self.members = [Member(X, y, tr, ca, cfg, seed + j) for j, (tr, ca) in enumerate(folds)]
        self.fit_time = time.perf_counter() - t0
        self.quorum = cfg.vote_quorum
        self.vote = vote
        self.cal_rejection = float(np.mean([m.cal_rejection for m in self.members]))

    def predict(self, X):
        t0 = time.perf_counter()
        probas = [m.score(X) for m in self.members]
        yhat = np.mean(probas, axis=0).argmax(1)          # ensemble label used for all metrics
        trusts = np.array([m.trust(p, yhat) for m, p in zip(self.members, probas)])  # (k, n)
        taus = np.array([m.tau[yhat] for m in self.members])                          # (k, n)
        if self.vote == "hard":
            own = np.array([p.argmax(1) == yhat for p in probas])
            votes = ((trusts >= taus) & own).sum(0)
            accept = votes >= self.quorum
        else:
            accept = (trusts - taus).mean(0) >= 0.0
        return dict(pred=yhat, accept=accept, reliability=trusts.mean(0), time=time.perf_counter() - t0)
