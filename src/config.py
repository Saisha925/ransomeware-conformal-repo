"""All experiment settings live here so every run is reproducible.

Column names for the MLRan files can be kept in configs/mlran.json (see --config) so that
updating the code never overwrites them.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- data layout ----
    # "mlran_files": separate feature / label / metadata CSVs (the MLRan repo layout)
    # "single_table": one CSV or parquet with label, family and features together
    layout: str = "mlran_files"

    # --- used when layout == "mlran_files" (files copied into data/mlran/) ---
    data_dir: str = "data/mlran"
    x_files: tuple = ("MLRan_X_train_RFE.csv", "MLRan_X_test_RFE.csv")  # stacked, then re-split by us
    labels_file: str = "MLRan_labels.csv"
    metadata_file: str = "mlran_dataset_metadata.csv"
    id_col: str = ""        # sample-id column name ("" = try to auto-detect)

    # --- used when layout == "single_table" ---
    data_path: str = "data/synthetic.csv"

    # --- columns (put them in configs/mlran.json) ---
    label_col: str = ""         # column saying ransomware vs goodware (labels file, then metadata)
    family_col: str = ""        # ransomware family column (labels file, then metadata)
    benign_group_col: str = ""  # optional: goodware category column used to group benign files
    positive_labels: tuple = ("ransomware", "1", "malware", "malicious", "true")
    drop_cols: tuple = ()       # ids, hashes, dates or anything else that is not a feature
    binarize: bool = False      # True if features are counts and you want 0/1
    log1p_counts: bool = False  # True to apply log(1 + x), which tames large counts but keeps them

    # ---- grouping and splits ----
    min_family_size: int = 10              # smaller families are merged into "SMALL" and ALWAYS stay in development
    n_benign_groups: int = 20              # SVD + KMeans groups, used only if benign_group_col is empty
    svd_components: int = 50
    test_family_frac: float = 0.25         # share of ELIGIBLE families held out
    n_test_benign_groups: int = 5
    min_test_per_class: int = 20           # redraw if the test set is too small
    inner_folds: int = 5
    min_cal_per_class: int = 2
    outer_seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    protocol: str = "seeds"                # "seeds" or "lofo" (leave one eligible family out)

    # ---- model ----
    lr_C: float = 1.0
    lr_max_iter: int = 2000
    rf_trees: int = 300

    # ---- thresholds (random search, as in the base paper) ----
    max_cal_rejection: float = 0.20        # overall (not per class)
    search_iters: int = 20000
    search_patience: int = 3000
    search_seed: int = 0

    # ---- CCE ----
    vote_quorum: int = 3                   # 3 of 5

    # ---- output ----
    out_dir: str = "results"
