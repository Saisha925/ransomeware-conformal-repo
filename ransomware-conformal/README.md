# Family-aware conformal evaluation for ransomware (MLRan)

Base paper: TRANSCENDENT (Barbero et al., IEEE S&P 2022).
Question: can conformal evaluation flag unreliable ransomware predictions on UNSEEN families,
and does building the calibration data from whole families (FA-ICE, FA-CCE) change how honest
the rejection is compared with random-split calibration?

## Quick start
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q                                   # unit tests
    python scripts/make_synthetic.py                      # fake data, for a smoke test only
    python -m src.run --data data/synthetic.csv --seeds 2 --iters 3000 --out results/smoke
    python -m src.summarize --dir results/smoke

## Real run (after editing src/config.py for the MLRan columns)
    python -m src.run --data data/mlran.csv --seeds 10 --out results/mlran_seeds
    python -m src.run --data data/mlran.csv --protocol lofo --out results/mlran_lofo
    python -m src.summarize --dir results/mlran_seeds
