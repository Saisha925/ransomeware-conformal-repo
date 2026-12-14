<<<<<<< HEAD
"""All experiment settings live here so every run is reproducible.

Column names for the MLRan files can be kept in configs/mlran.json (see --config) so that
updating the code never overwrites them.
"""
=======

"""All experiment settings live here so every run is reproducible."""

>>>>>>> 46a0c12f7e7ce75f12bdb9da45fa625e6411e748
from dataclasses import dataclass


@dataclass
class Config:

    # --------------------------------------------------
    # DATASET CONFIGURATION
    # --------------------------------------------------

    layout: str = "mlran_files"

    data_dir: str = "data/mlran"

    # Feature files: stacked before our experimental split
    x_files: tuple = (
        "MLRan_X_train_RFE.csv",
        "MLRan_X_test_RFE.csv",
    )

    labels_file: str = "MLRan_labels.csv"
    metadata_file: str = "mlran_dataset_metadata.csv"
<<<<<<< HEAD
    id_col: str = ""        # sample-id column name ("" = try to auto-detect)
=======
>>>>>>> 46a0c12f7e7ce75f12bdb9da45fa625e6411e748

    # Dataset columns verified using inspect_mlran.py
    id_col: str = "sample_id"
    label_col: str = "sample_type"
    family_col: str = "family_label"

    # Not used with mlran_files layout
    data_path: str = "data/synthetic.csv"

<<<<<<< HEAD
    # --- columns (put them in configs/mlran.json) ---
    label_col: str = ""         # column saying ransomware vs goodware (labels file, then metadata)
    family_col: str = ""        # ransomware family column (labels file, then metadata)
    benign_group_col: str = ""  # optional: goodware category column used to group benign files
    positive_labels: tuple = ("ransomware", "1", "malware", "malicious", "true")
    drop_cols: tuple = ()       # ids, hashes, dates or anything else that is not a feature
    binarize: bool = False      # True if features are counts and you want 0/1

    # ---- grouping and splits ----
    min_family_size: int = 10              # smaller families are merged into "SMALL" and ALWAYS stay in development
    n_benign_groups: int = 20              # SVD + KMeans groups, used only if benign_group_col is empty
    svd_components: int = 50
    test_family_frac: float = 0.25         # share of ELIGIBLE families held out
=======
    # Binary classification:
    # 0 = Goodware
    # 1 = Ransomware
    positive_labels: tuple = (
        "ransomware",
        "1",
        "malware",
        "malicious",
        "true",
    )

    # Do not remove or transform features without validation
    drop_cols: tuple = ()
    binarize: bool = False

    # --------------------------------------------------
    # GROUPING AND OUTER SPLITS
    # --------------------------------------------------

    min_family_size: int = 5
    n_benign_groups: int = 20
    svd_components: int = 50

    # Hold out approximately 25% of ransomware families
    test_family_frac: float = 0.25

    # Number of benign pseudo-groups held out
>>>>>>> 46a0c12f7e7ce75f12bdb9da45fa625e6411e748
    n_test_benign_groups: int = 5

    min_test_per_class: int = 20

    # --------------------------------------------------
    # INNER CALIBRATION FOLDS
    # --------------------------------------------------

    inner_folds: int = 5
    min_cal_per_class: int = 2
<<<<<<< HEAD
    outer_seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    protocol: str = "seeds"                # "seeds" or "lofo" (leave one eligible family out)
=======
>>>>>>> 46a0c12f7e7ce75f12bdb9da45fa625e6411e748

    outer_seeds: tuple = (0, 1, 2, 3, 4)

    # "seeds" or "lofo"
    protocol: str = "seeds"

    # --------------------------------------------------
    # CLASSIFICATION MODEL
    # --------------------------------------------------

    lr_C: float = 1.0
    lr_max_iter: int = 2000
    rf_trees: int = 300

<<<<<<< HEAD
    # ---- thresholds (random search, as in the base paper) ----
    max_cal_rejection: float = 0.20        # overall (not per class)
=======
    # --------------------------------------------------
    # CONFORMAL REJECTION THRESHOLDS
    # --------------------------------------------------

    max_cal_rejection: float = 0.20
>>>>>>> 46a0c12f7e7ce75f12bdb9da45fa625e6411e748
    search_iters: int = 20000
    search_patience: int = 3000
    search_seed: int = 0

    # --------------------------------------------------
    # CROSS-CALIBRATED ENSEMBLE
    # --------------------------------------------------

    vote_quorum: int = 3

    # --------------------------------------------------
    # OUTPUT
    # --------------------------------------------------

    out_dir: str = "results"
