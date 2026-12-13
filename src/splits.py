"""Family-disjoint outer splits and inner folds (family-aware or random)."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def _group_lists(groups):
    fam = sorted({g for g in groups if g.startswith("fam:") or g == "SMALL"})
    ben = sorted({g for g in groups if g.startswith("ben:")})
    return fam, ben


def outer_splits(groups, y, cfg):
    """Yield (name, dev_idx, test_idx). Test rows come from families the model never trains on."""
    groups = np.asarray(groups, dtype=object)
    fam, ben = _group_lists(groups)
    if cfg.protocol == "lofo":
        n_b = cfg.n_test_benign_groups
        for i, f in enumerate(fam):
            bens = [ben[(i * n_b + t) % len(ben)] for t in range(n_b)]
            test_mask = np.isin(groups, [f] + bens)
            yield f"lofo:{f}", np.where(~test_mask)[0], np.where(test_mask)[0]
        return
    n_f = max(1, int(round(cfg.test_family_frac * len(fam))))
    n_b = min(cfg.n_test_benign_groups, len(ben) - 1)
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

    mode='family': whole groups go to one fold (StratifiedGroupKFold). The seed is advanced
    deterministically until every calibration fold has >= min_cal_per_class of each class.
    mode='random': ordinary stratified k-fold (the base paper's style).
    """
    k = cfg.inner_folds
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
