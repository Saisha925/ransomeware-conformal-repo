# Family-aware conformal evaluation for ransomware (MLRan)

Base paper: TRANSCENDENT (Barbero et al., IEEE S&P 2022).
Question: can conformal evaluation flag unreliable ransomware predictions on UNSEEN families,
and does building the calibration data from whole families (FA-ICE, FA-CCE) change how honest
the rejection is compared with random-split calibration?

## 1. Setup (Windows Command Prompt, from the repo folder)
    pip install -r requirements.txt
    python -m pytest -q                     (13 tests should pass)

## 2. Smoke test on fake data (checks the code only, never report these numbers)
    python scripts/make_synthetic.py
    python -m src.run --data data/synthetic.csv --label-col label --family-col family --benign-group-col category --seeds 2 --iters 2000 --out results/smoke
    python -m src.summarize --dir results/smoke

## 3. MLRan data
Copy these four files into data/mlran/ (the folder is git-ignored):
    6_experiments/FS_MLRan_Datasets/MLRan_X_train_RFE.csv
    6_experiments/FS_MLRan_Datasets/MLRan_X_test_RFE.csv
    6_experiments/FS_MLRan_Datasets/MLRan_labels.csv
    2_collected_samples_metadata/mlran_dataset_metadata.csv
Then:
    python scripts/inspect_mlran.py --dir data/mlran
Fill the column names in configs/mlran.json (id_col only if it is not found automatically,
label_col, family_col, optional benign_group_col = goodware category column, drop_cols).

## 4. Experiments
    python -m src.run --config configs/mlran.json --seeds 2 --iters 3000 --out results/try
    python -m src.run --config configs/mlran.json --out results/mlran_seeds              (10 seeds, 0-9)
    python -m src.run --config configs/mlran.json --protocol lofo --out results/mlran_lofo
    python -m src.summarize --dir results/mlran_seeds
    python -m src.summarize --dir results/mlran_lofo

## 5. What is saved in each results folder
    config_used.json         exact settings of the run
    group_sizes.csv          samples per group (families, benign groups, SMALL)
    classifier_comparison.csv  Logistic Regression vs Random Forest per split
    results.csv              every metric, every method, every split
    summary.csv / summary.png  mean +/- std and bootstrap 95% interval per method
    per_split.csv            per split (per family for the leave-one-family-out run)
    risk_coverage.csv / .png  error rate vs share of predictions kept
