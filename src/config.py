
"""All experiment settings live here so every run is reproducible."""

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

    # Dataset columns verified using inspect_mlran.py
    id_col: str = "sample_id"
    label_col: str = "sample_type"
    family_col: str = "family_label"

    # Not used with mlran_files layout
    data_path: str = "data/synthetic.csv"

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
    n_test_benign_groups: int = 5

    min_test_per_class: int = 20

    # --------------------------------------------------
    # INNER CALIBRATION FOLDS
    # --------------------------------------------------

    inner_folds: int = 5
    min_cal_per_class: int = 2

    outer_seeds: tuple = (0, 1, 2, 3, 4)

    # "seeds" or "lofo"
    protocol: str = "seeds"

    # --------------------------------------------------
    # CLASSIFICATION MODEL
    # --------------------------------------------------

    lr_C: float = 1.0
    lr_max_iter: int = 2000

    # --------------------------------------------------
    # CONFORMAL REJECTION THRESHOLDS
    # --------------------------------------------------

    max_cal_rejection: float = 0.20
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
