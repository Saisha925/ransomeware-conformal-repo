"""Mean, std and bootstrap 95% CI (over outer splits) for every method and metric."""
import argparse
import os

import numpy as np
import pandas as pd

KEY = ["original_accuracy", "retained_accuracy", "retained_f1", "rejection_rate",
       "error_detection_rate", "error_detection_auroc", "aurc",
       "calibration_rejection", "calibration_gap", "calibration_gap_abs", "predict_time_s"]


def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    means = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarize(results_csv, out_csv):
    df = pd.read_csv(results_csv)
    rows = []
    for method, g in df.groupby("method", sort=False):
        row = {"method": method, "n_splits": len(g)}
        for m in KEY:
            lo, hi = boot_ci(g[m])
            row[m] = f"{g[m].mean():.3f} +/- {g[m].std():.3f}  [{lo:.3f}, {hi:.3f}]"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def per_split_table(results_csv, out_csv):
    """One row per split (for leave-one-family-out this is a per-family table)."""
    df = pd.read_csv(results_csv)
    t = df.pivot_table(index="split", columns="method", values=["error_detection_auroc", "rejection_rate"])
    t.to_csv(out_csv)
    return t


def plot_risk_coverage(curves_csv, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = pd.read_csv(curves_csv).groupby(["method", "coverage"], sort=False)["error_rate"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in c.groupby("method", sort=False):
        ax.plot(g["coverage"], g["error_rate"], label=m, linewidth=1.2)
    ax.set_xlabel("coverage (share of test predictions kept, most trusted first)")
    ax.set_ylabel("error rate among kept predictions")
    ax.legend(fontsize=6); plt.tight_layout(); plt.savefig(png, dpi=150)


def plot(results_csv, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(results_csv)
    g = df.groupby("method", sort=False)[["error_detection_auroc", "calibration_gap_abs"]].agg(["mean", "std"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, col, title in zip(ax, ["error_detection_auroc", "calibration_gap_abs"],
                             ["Error detection AUROC (higher is better)",
                              "|Calibration gap| = |test rejection - calibration rejection| (lower is better)"]):
        a.barh(g.index, g[(col, "mean")], xerr=g[(col, "std")].fillna(0))
        a.set_title(title, fontsize=9); a.invert_yaxis()
    plt.tight_layout(); plt.savefig(png, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results")
    a = ap.parse_args()
    out = summarize(os.path.join(a.dir, "results.csv"), os.path.join(a.dir, "summary.csv"))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(out.T.to_string())
    plot(os.path.join(a.dir, "results.csv"), os.path.join(a.dir, "summary.png"))
    per_split_table(os.path.join(a.dir, "results.csv"), os.path.join(a.dir, "per_split.csv"))
    curves = os.path.join(a.dir, "risk_coverage.csv")
    if os.path.exists(curves):
        plot_risk_coverage(curves, os.path.join(a.dir, "risk_coverage.png"))
