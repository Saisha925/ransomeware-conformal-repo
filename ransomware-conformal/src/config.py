"""All experiment settings live here so every run is reproducible."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- data (EDIT for your MLRan files) ----
    data_path: str = "data/mlran.csv"      # csv or parquet
    label_col: str = "label"               # column that says benign / ransomware
    family_col: str = "family"             # ransomware family (empty/NaN for benign)
    positive_labels: tuple = ("ransomware", "1", "malware")  # values meaning ransomware
    drop_cols: tuple = ()                  # ids, hashes, dates, anything non-feature
    binarize: bool = False                 # True if features are counts and you want 0/1

    # ---- grouping and splits ----
    min_family_size: int = 5               # smaller families are merged into one "SMALL" group
    n_benign_groups: int = 20              # SVD + KMeans pseudo-groups for benign files
    svd_components: int = 50
    test_family_frac: float = 0.25         # share of families held out
    n_test_benign_groups: int = 5
    min_test_per_class: int = 20           # redraw if the test set is too small
    inner_folds: int = 5
    min_cal_per_class: int = 2
    outer_seeds: tuple = (0, 1, 2, 3, 4)
    protocol: str = "seeds"                # "seeds" or "lofo" (leave one family out)

    # ---- model ----
    lr_C: float = 1.0
    lr_max_iter: int = 2000

    # ---- thresholds ----
    max_cal_rejection: float = 0.20
    search_iters: int = 20000
    search_patience: int = 3000
    search_seed: int = 0

    # ---- CCE ----
    vote_quorum: int = 3                   # 3 of 5

    # ---- output ----
    out_dir: str = "results"
