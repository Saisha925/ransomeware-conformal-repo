# Family-aware conformal evaluation for ransomware (MLRan)

Base paper: TRANSCENDENT (Barbero et al., IEEE S&P 2022).
Question: can conformal evaluation flag unreliable ransomware predictions on UNSEEN families,
and does building the calibration data from whole families (FA-ICE, FA-CCE) change how honest
the rejection is compared with random-split calibration?

## Quick start (Windows Command Prompt: use .venv\Scripts\activate.bat)
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q
    python scripts/make_synthetic.py
    python -m src.run --data data/synthetic.csv --label-col label --family-col family --seeds 2 --iters 3000 --out results/smoke
    python -m src.summarize --dir results/smoke

## MLRan run
1. Copy these files from the MLRan repo into data/mlran/:
   6_experiments/FS_MLRan_Datasets/MLRan_X_train_RFE.csv, MLRan_X_test_RFE.csv, MLRan_labels.csv
   and 2_collected_samples_metadata/mlran_dataset_metadata.csv
2. python scripts/inspect_mlran.py --dir data/mlran      (shows columns, label values, families, id overlap)
3. Edit src/config.py: label_col, family_col (and id_col / drop_cols if the inspector says so)
4. python -m src.run --seeds 2 --iters 3000 --out results/try
5. python -m src.run --seeds 10 --out results/mlran_seeds
6. python -m src.run --protocol lofo --out results/mlran_lofo
7. python -m src.summarize --dir results/mlran_seeds
