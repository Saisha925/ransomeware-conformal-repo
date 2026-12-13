"""Family-disjoint outer splits and inner folds (family-aware or random)."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def _group_lists(groups):
    """Eligible families = real families with enough samples. 'SMALL' is never held out."""
    fam = sorted({g for g in groups if g.startswith("fam:")})
    ben = sorted({g for g in groups if g.startswith("ben:")})
    if not fam:
        raise RuntimeError("No eligible families (all are smaller than min_family_size). Lower it in the config.")
    return fam, ben


def _n_test_benign(cfg, ben):
    """About the same share of benign groups as of families, at most cfg.n_test_benign_groups."""
    return max(1, min(cfg.n_test_benign_groups, int(round(cfg.test_family_frac * len(ben)))))


def outer_splits(groups, y, cfg):
    """Yield (name, dev_idx, test_idx). Test rows come from families the model never trains on."""
    groups = np.asarray(groups, dtype=object)
    fam, ben = _group_lists(groups)
    n_b = _n_test_benign(cfg, ben)
    if cfg.protocol == "lofo":
        for i, f in enumerate(fam):
            bens = [ben[(i * n_b + t) % len(ben)] for t in range(n_b)]
            test_mask = np.isin(groups, [f] + bens)
            yield f"lofo:{f}", np.where(~test_mask)[0], np.where(test_mask)[0]
        return
    n_f = max(1, int(round(cfg.test_family_frac * len(fam))))
    for seed in cfg.outer_seeds:
        rng = np.random.RandomState(seed)
        for _ in range(500):
            fams = list(rng.permutation(fam)[:n_f])
            bens = list(rng.permutation(ben)[:n_b])
            test_mask = np.isin(groups, fams + bens)
            yt, yd = y[test_mask], y[~test_mask]
            if min((yt == 1).sum(), (yt == 0).sum()) >= cfg.min_test_per_class and \
               min((yd == 1).sum(), (yd == 0).sum()) >= 5 * cfg.inner_folds * cfg.min_cal_per_class:
                break
        else:
            raise RuntimeError("Could not draw a large enough family-disjoint test set; "
                               "lower min_test_per_class or merge more small families.")
        yield f"seed{seed}", np.where(~test_mask)[0], np.where(test_mask)[0]


def inner_folds(y_dev, groups_dev, mode, cfg, seed):
    """Return list of (train_pos, cal_pos) index arrays, positions relative to the dev set.

    mode='family': whole ransomware families go to one fold (StratifiedGroupKFold); benign files are
    spread randomly. The seed is advanced
    deterministically until every calibration fold has >= min_cal_per_class of each class.
    mode='random': ordinary stratified k-fold (the base paper's style).
    """
    k = cfg.inner_folds
    # Only ransomware FAMILIES are kept together. Benign files have no families, so each benign
    # file gets its own group (spread randomly over the folds).
    groups_dev = np.array([f"b#{i}" if str(g).startswith("ben:") else g for i, g in enumerate(groups_dev)],
                          dtype=object)
    if mode == "random":
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return [(tr, ca) for tr, ca in skf.split(np.zeros(len(y_dev)), y_dev)]
    for s in range(seed, seed + 500):
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        folds = [(tr, ca) for tr, ca in sgkf.split(np.zeros(len(y_dev)), y_dev, groups_dev)]
        ok = all(min((y_dev[ca] == 0).sum(), (y_dev[ca] == 1).sum()) >= cfg.min_cal_per_class
                 for _, ca in folds)
        if ok:
            return folds
    raise RuntimeError("No inner seed gave every calibration fold both classes.")
