"""Print what you need to fill in src/config.py. Usage (from the repo folder):
    python scripts/inspect_mlran.py --dir data/mlran
Copy the files listed in Config (x_files, labels_file, metadata_file) into that folder first.
"""
import argparse
import os

import numpy as np
import pandas as pd

KEYWORDS = ("label", "class", "family", "type", "date", "submission", "categor", "source", "name")
ID_NAMES = {"sample_id", "sampleid", "id", "sha256", "md5", "sha1", "hash", "file_hash",
            "sample", "unnamed: 0", "index"}
FILES = ["MLRan_X_train_RFE.csv", "MLRan_X_test_RFE.csv", "MLRan_labels.csv", "mlran_dataset_metadata.csv"]


def describe(path):
    df = pd.read_csv(path)
    print("=" * 78)
    print(os.path.basename(path), "| shape:", df.shape)
    print("first columns:", list(df.columns[:10]))
    ids = [c for c in df.columns if str(c).strip().lower() in ID_NAMES]
    print("possible id columns:", ids or "NONE FOUND")
    num = df.select_dtypes(include=[np.number])
    print(f"numeric columns: {num.shape[1]} of {df.shape[1]}")
    for c in df.columns:
        low = str(c).lower()
        if any(k in low for k in KEYWORDS):
            vc = df[c].astype(str).value_counts()
            print(f"  column '{c}': {df[c].nunique()} distinct values, top: "
                  f"{dict(vc.head(8))}")
    if num.shape[1] > 50:                              # looks like a feature matrix
        sample = num.iloc[:, :300]
        binary_share = np.mean([set(np.unique(sample[c].dropna())) <= {0, 1, 0.0, 1.0} for c in sample.columns])
        print(f"feature check: {binary_share:.0%} of the first 300 numeric columns contain only 0/1 values; "
              f"max value seen = {sample.max().max():g}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="data/mlran")
    a = ap.parse_args()
    frames = {}
    for f in FILES:
        p = os.path.join(a.dir, f)
        if os.path.exists(p):
            frames[f] = describe(p)
        else:
            print("=" * 78); print("MISSING:", p)
    # do the ids line up across files?
    def first_id(df):
        for c in df.columns:
            if str(c).strip().lower() in ID_NAMES:
                return set(df[c].astype(str).str.strip())
        return None
    id_sets = {f: first_id(d) for f, d in frames.items()}
    print("=" * 78)
    for f, s in id_sets.items():
        print(f"{f}: {len(s) if s else 'no id column'} ids")
    names = [f for f, s in id_sets.items() if s]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"ids shared by {names[i]} and {names[j]}: {len(id_sets[names[i]] & id_sets[names[j]])}")
    print("\nNow set label_col, family_col (and id_col if needed) in src/config.py.")
