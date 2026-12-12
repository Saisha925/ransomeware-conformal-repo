"""Load a dataset into (X sparse, y, family). ADAPT load_table() to the real MLRan files."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


def load_table(cfg):
    """Return X (csr), y (0 benign, 1 ransomware), family (object array, '' for benign)."""
    if cfg.data_path.endswith(".parquet"):
        df = pd.read_parquet(cfg.data_path)
    else:
        df = pd.read_csv(cfg.data_path)
    pos = {str(v).lower() for v in cfg.positive_labels}
    y = df[cfg.label_col].astype(str).str.lower().isin(pos).astype(int).to_numpy()
    if cfg.family_col in df.columns:
        family = df[cfg.family_col].fillna("").astype(str).to_numpy()
    else:
        family = np.array([""] * len(df), dtype=object)
    family = np.where(y == 1, family, "")
    if (family[y == 1] == "").any():
        raise ValueError("Some ransomware rows have no family label. Fix the data or drop them.")
    feats = df.drop(columns=[c for c in (cfg.label_col, cfg.family_col, *cfg.drop_cols) if c in df.columns])
    feats = feats.select_dtypes(include=[np.number])
    X = sp.csr_matrix(feats.to_numpy(dtype=np.float32))
    if cfg.binarize:
        X.data[:] = 1.0
    return X, y, family


def build_groups(X, y, family, cfg, seed=0):
    """Group id per row. Ransomware: its family (tiny families merged). Benign: SVD+KMeans cluster."""
    groups = np.empty(len(y), dtype=object)
    fam_ids = family[y == 1]
    counts = pd.Series(fam_ids).value_counts()
    small = set(counts[counts < cfg.min_family_size].index)
    for i in np.where(y == 1)[0]:
        groups[i] = "SMALL" if family[i] in small else "fam:" + family[i]
    ben = np.where(y == 0)[0]
    n_comp = min(cfg.svd_components, X.shape[1] - 1, max(2, len(ben) - 1))
    Z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X[ben])
    km = KMeans(n_clusters=cfg.n_benign_groups, n_init=10, random_state=seed).fit(Z)
    for i, c in zip(ben, km.labels_):
        groups[i] = f"ben:{c}"
    return groups
