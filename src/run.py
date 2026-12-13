"""Run the full experiment: classifier comparison + evaluators + baseline, on every outer split."""
import argparse
import dataclasses
import json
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
from .metrics import evaluate, risk_coverage_points
from .splits import inner_folds, outer_splits


def compare_classifiers(Xd, yd, Xt, yt, cfg, seed):
    rows = []
    models = {"LogisticRegression": make_lr(cfg),
              "RandomForest": RandomForestClassifier(n_estimators=cfg.rf_trees, class_weight="balanced",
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


def check_family_overlap(family, y, dev, test):
    """Real ransomware families must never appear on both sides of the split."""
    fd = set(family[dev][y[dev] == 1])
    ft = set(family[test][y[test] == 1])
    both = fd & ft
    if both:
        raise AssertionError(f"Families on both sides of the split: {sorted(both)[:5]}")


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config_used.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2, default=list)
    X, y, family, bgroup = load_dataset(cfg)
    groups = build_groups(X, y, family, bgroup, cfg)
    n_fam = len({f for f in family if f})
    n_elig = len({g for g in groups if g.startswith("fam:")})
    print(f"Loaded {X.shape[0]} rows, {X.shape[1]} features, {(y == 1).sum()} ransomware / "
          f"{(y == 0).sum()} benign, {n_fam} families ({n_elig} eligible for hold-out)")
    pd.DataFrame({"group": groups, "label": y, "family": family}).groupby(["group", "label"]) \
        .size().rename("n").reset_index().to_csv(os.path.join(cfg.out_dir, "group_sizes.csv"), index=False)
    rows, comp_rows, curve_rows = [], [], []
    for i, (name, dev, test) in enumerate(outer_splits(groups, y, cfg)):
        assert not (set(groups[dev]) & set(groups[test])), "group leakage between dev and test!"
        check_family_overlap(family, y, dev, test)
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
        jobs = [("ICE", ice, None), ("FA-ICE", fa_ice, None), ("PROB-baseline (family folds)", prob, None)]
        for vote in ("paper", "agree", "soft"):
            jobs.append((f"CCE-{vote} (random folds)", cce, vote))
        for vote in ("paper", "agree", "soft"):
            jobs.append((f"FA-CCE-{vote} (family folds)", fa_cce, vote))
        for label, ev, vote in jobs:
            if vote:
                ev.vote = vote
            out = ev.predict(Xt)
            rows.append(dict(split=name, method=label, n_dev=len(dev), n_test=len(test),
                             test_ransomware=int((yt == 1).sum()), fit_time_s=ev.fit_time,
                             **evaluate(yt, out, ev.cal_rejection)))
            for c, e in risk_coverage_points(yt, out):
                curve_rows.append(dict(split=name, method=label, coverage=c, error_rate=e))
        print(f"[{name}] done  dev={len(dev)} test={len(test)}")
    pd.DataFrame(rows).to_csv(os.path.join(cfg.out_dir, "results.csv"), index=False)
    pd.DataFrame(comp_rows).to_csv(os.path.join(cfg.out_dir, "classifier_comparison.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(os.path.join(cfg.out_dir, "risk_coverage.csv"), index=False)
    print("Saved results to", cfg.out_dir)


def build_config(args):
    cfg = Config()
    upd = {}
    if args.config:
        with open(args.config) as f:
            for k, v in json.load(f).items():
                if not hasattr(cfg, k):
                    raise ValueError(f"Unknown setting '{k}' in {args.config}")
                upd[k] = tuple(v) if isinstance(v, list) else v
    if args.data:
        upd["data_path"] = args.data; upd["layout"] = "single_table"
    if args.data_dir: upd["data_dir"] = args.data_dir
    if args.id_col: upd["id_col"] = args.id_col
    if args.label_col: upd["label_col"] = args.label_col
    if args.family_col: upd["family_col"] = args.family_col
    if args.benign_group_col: upd["benign_group_col"] = args.benign_group_col
    if args.protocol: upd["protocol"] = args.protocol
    if args.seeds: upd["outer_seeds"] = tuple(range(args.seeds))
    if args.out: upd["out_dir"] = args.out
    if args.iters: upd["search_iters"] = args.iters
    return dataclasses.replace(cfg, **upd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="JSON file with settings, e.g. configs/mlran.json")
    p.add_argument("--data", help="single CSV/parquet (layout single_table)")
    p.add_argument("--data-dir", help="folder with the MLRan files (layout mlran_files)")
    p.add_argument("--id-col"); p.add_argument("--label-col"); p.add_argument("--family-col")
    p.add_argument("--benign-group-col")
    p.add_argument("--protocol", choices=["seeds", "lofo"]); p.add_argument("--seeds", type=int)
    p.add_argument("--out"); p.add_argument("--iters", type=int)
    run(build_config(p.parse_args()))


if __name__ == "__main__":
    main()
