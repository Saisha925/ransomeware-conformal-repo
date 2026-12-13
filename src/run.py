"""Run the full experiment: classifier comparison + five evaluators + baseline, on every outer split."""
import argparse
import dataclasses
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import brier_score_loss

from .config import Config
from .data import build_groups, load_dataset
from .evaluators import CCE, ICE, make_lr
from .metrics import evaluate
from .splits import inner_folds, outer_splits


def compare_classifiers(Xd, yd, Xt, yt, cfg, seed):
    rows = []
    models = {"LogisticRegression": make_lr(cfg),
              "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                     n_jobs=-1, random_state=seed)}
    for name, m in models.items():
        t0 = time.perf_counter(); m.fit(Xd, yd); fit_t = time.perf_counter() - t0
        t0 = time.perf_counter(); proba = m.predict_proba(Xt)[:, 1]; pred_t = time.perf_counter() - t0
        pred = (proba >= 0.5).astype(int)
        rows.append(dict(classifier=name, accuracy=(pred == yt).mean(),
                         false_alarm_on_benign=((pred == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1),
                         brier=brier_score_loss(yt, proba), fit_time_s=fit_t,
                         predict_ms_per_sample=1000 * pred_t / len(yt)))
    return rows


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    X, y, family = load_dataset(cfg)
    groups = build_groups(X, y, family, cfg)
    print(f"Loaded {X.shape[0]} rows, {X.shape[1]} features, "
          f"{(y == 1).sum()} ransomware / {(y == 0).sum()} benign, "
          f"{len({f for f in family if f})} families")
    rows, comp_rows = [], []
    for i, (name, dev, test) in enumerate(outer_splits(groups, y, cfg)):
        assert not (set(groups[dev]) & set(groups[test])), "group leakage between dev and test!"
        sel = VarianceThreshold(0.0).fit(X[dev])          # fitted on development data only
        Xd, Xt = sel.transform(X[dev]).tocsr(), sel.transform(X[test]).tocsr()
        yd, yt, gd = y[dev], y[test], groups[dev]
        fr = inner_folds(yd, gd, "random", cfg, i)
        ff = inner_folds(yd, gd, "family", cfg, i)
        seed = cfg.search_seed + 1000 * i
        for r in compare_classifiers(Xd, yd, Xt, yt, cfg, i):
            comp_rows.append(dict(split=name, **r))

        ice, fa_ice = ICE(Xd, yd, fr, cfg, seed), ICE(Xd, yd, ff, cfg, seed)
        prob = ICE(Xd, yd, ff, cfg, seed, use_pvalue=False)
        cce, fa_cce = CCE(Xd, yd, fr, cfg, seed), CCE(Xd, yd, ff, cfg, seed)
        jobs = [("ICE", ice, None), ("FA-ICE", fa_ice, None), ("PROB-baseline (family folds)", prob, None),
                ("CCE (random folds, 3-of-5)", cce, "hard"), ("CCE-soft (random folds)", cce, "soft"),
                ("FA-CCE (family folds, 3-of-5)", fa_cce, "hard"), ("FA-CCE-soft (family folds)", fa_cce, "soft")]
        for label, ev, vote in jobs:
            if vote:
                ev.vote = vote
            out = ev.predict(Xt)
            rows.append(dict(split=name, method=label, n_dev=len(dev), n_test=len(test),
                             test_ransomware=int((yt == 1).sum()), fit_time_s=ev.fit_time,
                             **evaluate(yt, out, ev.cal_rejection)))
        print(f"[{name}] done  dev={len(dev)} test={len(test)}")
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir, "results.csv"), index=False)
    pd.DataFrame(comp_rows).to_csv(os.path.join(cfg.out_dir, "classifier_comparison.csv"), index=False)
    print("Saved results to", cfg.out_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="single CSV/parquet (layout single_table)")
    p.add_argument("--data-dir", help="folder with the MLRan files (layout mlran_files)")
    p.add_argument("--id-col"); p.add_argument("--label-col"); p.add_argument("--family-col")
    p.add_argument("--protocol", choices=["seeds", "lofo"]); p.add_argument("--seeds", type=int)
    p.add_argument("--out"); p.add_argument("--iters", type=int)
    a = p.parse_args()
    cfg = Config()
    upd = {}
    if a.data: upd["data_path"] = a.data; upd["layout"] = "single_table"
    if a.data_dir: upd["data_dir"] = a.data_dir
    if a.id_col: upd["id_col"] = a.id_col
    if a.label_col: upd["label_col"] = a.label_col
    if a.family_col: upd["family_col"] = a.family_col
    if a.protocol: upd["protocol"] = a.protocol
    if a.seeds: upd["outer_seeds"] = tuple(range(a.seeds))
    if a.out: upd["out_dir"] = a.out
    if a.iters: upd["search_iters"] = a.iters
    run(dataclasses.replace(cfg, **upd))


if __name__ == "__main__":
    main()
