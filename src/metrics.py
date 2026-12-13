import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(y, out, cal_rejection):
    pred, accept, rel = out["pred"], out["accept"], out["reliability"]
    err = pred != y
    kept = accept
    n_err = err.sum()
    tp = np.sum(kept & (pred == 1) & (y == 1))
    fp = np.sum(kept & (pred == 1) & (y == 0))
    fn = np.sum(kept & (pred == 0) & (y == 1))
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
    auroc = roc_auc_score(err.astype(int), 1.0 - rel) if 0 < n_err < len(y) else np.nan
    order = np.argsort(-rel, kind="stable")             # most trusted first
    risk = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    rej = 1.0 - kept.mean()
    return dict(
        original_accuracy=1.0 - err.mean(),
        retained_accuracy=(1.0 - err[kept].mean()) if kept.any() else np.nan,
        retained_error_rate=err[kept].mean() if kept.any() else np.nan,
        retained_precision=prec, retained_recall=rec, retained_f1=f1,
        rejection_rate=rej,
        error_detection_rate=(err & ~kept).sum() / n_err if n_err > 0 else np.nan,
        error_detection_auroc=auroc,
        aurc=risk.mean(),                               # area under risk-coverage curve (lower is better)
        calibration_rejection=cal_rejection,
        calibration_gap=rej - cal_rejection,            # test rejection minus calibration rejection
        calibration_gap_abs=abs(rej - cal_rejection),   # size of the mismatch, sign ignored
        predict_time_s=out["time"],
    )


def risk_coverage_points(y, out, n_points=20):
    """Error rate among the most trusted predictions at several coverage levels."""
    err = out["pred"] != y
    order = np.argsort(-out["reliability"], kind="stable")
    e = err[order]
    pts = []
    for c in np.linspace(1.0 / n_points, 1.0, n_points):
        k = max(1, int(np.ceil(c * len(y))))
        pts.append((float(c), float(e[:k].mean())))
    return pts
