import numpy as np
import pytest

from src.config import Config
from src.scores import ReferenceBank
from src.splits import inner_folds, outer_splits
from src.thresholds import search_thresholds


def make_groups(seed=0):
    rng = np.random.RandomState(seed)
    groups, y = [], []
    for f in range(16):
        n = rng.randint(20, 40)
        groups += [f"fam:{f}"] * n; y += [1] * n
    for b in range(20):
        groups += [f"ben:{b}"] * 40; y += [0] * 40
    return np.array(groups, dtype=object), np.array(y)


def test_outer_split_has_no_group_overlap():
    groups, y = make_groups()
    cfg = Config()
    for name, dev, test in outer_splits(groups, y, cfg):
        assert not (set(groups[dev]) & set(groups[test])), name
        assert len(set(dev) & set(test)) == 0


def test_lofo_holds_out_exactly_one_family():
    groups, y = make_groups()
    cfg = Config(protocol="lofo")
    splits = list(outer_splits(groups, y, cfg))
    assert len(splits) == 16
    for name, dev, test in splits:
        assert len({g for g in groups[test] if g.startswith("fam:")}) == 1
        assert not (set(groups[dev]) & set(groups[test]))


def test_family_folds_keep_families_together_and_both_classes():
    groups, y = make_groups()
    cfg = Config()
    folds = inner_folds(y, groups, "family", cfg, seed=0)
    for tr, ca in folds:
        fam_tr = {g for g in groups[tr] if g.startswith("fam:")}
        fam_ca = {g for g in groups[ca] if g.startswith("fam:")}
        assert not (fam_tr & fam_ca)          # a ransomware family is never on both sides
        assert (y[ca] == 0).sum() >= cfg.min_cal_per_class and (y[ca] == 1).sum() >= cfg.min_cal_per_class


def test_random_folds_cover_everything_once():
    groups, y = make_groups()
    folds = inner_folds(y, groups, "random", Config(), seed=0)
    cal = np.concatenate([ca for _, ca in folds])
    assert sorted(cal) == list(range(len(y)))


def test_pvalue_definition():
    # class-1 reference scores come from true-1 files: alpha = 1 - P(1|x)
    proba = np.array([[0.1, 0.9], [0.2, 0.8], [0.4, 0.6], [0.9, 0.1]])
    y = np.array([1, 1, 1, 0])
    bank = ReferenceBank(proba, y)
    # ref scores for class 1 = [0.1, 0.2, 0.4]. A new file with alpha=0.3 -> 1 of 3 scores >= 0.3
    new = np.array([[0.3, 0.7]])
    assert bank.pvalue(new, np.array([1]))[0] == pytest.approx(1 / 3)
    # the strangest possible file gets p = 0 and the most normal gets p = 1
    assert bank.pvalue(np.array([[1.0, 0.0]]), np.array([1]))[0] == 0.0
    assert bank.pvalue(np.array([[0.0, 1.0]]), np.array([1]))[0] == 1.0


def test_loo_pvalue_excludes_own_score():
    proba = np.array([[0.1, 0.9], [0.2, 0.8], [0.4, 0.6]])
    y = np.array([1, 1, 1])
    bank = ReferenceBank(proba, y)
    p = bank.pvalue_loo(proba, np.array([1, 1, 1]), y)
    # file 0 has alpha 0.1 (most normal): others 0.2, 0.4 are both >= 0.1 -> 2/2
    assert p[0] == pytest.approx(1.0)
    # file 2 has alpha 0.4 (strangest): none of the others >= 0.4 -> 0/2
    assert p[2] == pytest.approx(0.0)


def test_threshold_search_respects_rejection_cap():
    rng = np.random.RandomState(0)
    n = 400
    y = rng.randint(0, 2, n)
    pred = np.where(rng.rand(n) < 0.8, y, 1 - y)
    score = np.where(pred == y, rng.beta(5, 2, n), rng.beta(2, 5, n))
    tau, rej = search_thresholds(score, pred, y, 0.2, 5000, 1000, 0)
    retained = score >= tau[pred]
    assert 1 - retained.mean() <= 0.2 + 1e-9
    assert rej == pytest.approx(1 - retained.mean())
