"""Load a dataset into (X sparse, y, family) and build split groups.

Two layouts are supported (see Config.layout):
  * "mlran_files": the MLRan repo layout (feature CSVs + labels CSV + metadata CSV, joined on a sample id)
  * "single_table": one CSV/parquet containing label, family and features together
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

ID_NAMES = {"sample_id", "sampleid", "id", "sha256", "md5", "sha1", "hash", "file_hash",
            "sample", "unnamed: 0", "index"}


def _finish(df_feats, y, family, cfg):
    """Turn a feature DataFrame + labels into the arrays the pipeline uses."""
    pos_y = np.asarray(y, dtype=int)
    family = np.where(pos_y == 1, family, "").astype(object)
    if (family[pos_y == 1] == "").any():
        raise ValueError("Some ransomware rows have no family label. Fix the data or drop them.")
    if pos_y.min() == pos_y.max():
        raise ValueError("Only one class found. Check label_col and positive_labels in config.py.")
    feats = df_feats.drop(columns=[c for c in cfg.drop_cols if c in df_feats.columns])
    feats = feats.select_dtypes(include=[np.number])
    X = sp.csr_matrix(feats.to_numpy(dtype=np.float32))
    if cfg.binarize:
        X.data[:] = 1.0
    return X, pos_y, family


def _to_binary_label(series, cfg):
    pos = {str(v).strip().lower() for v in cfg.positive_labels}
    return series.astype(str).str.strip().str.lower().isin(pos).astype(int).to_numpy()


def load_table(cfg):
    """layout='single_table'."""
    if cfg.data_path.endswith(".parquet"):
        df = pd.read_parquet(cfg.data_path)
    else:
        df = pd.read_csv(cfg.data_path)
    y = _to_binary_label(df[cfg.label_col], cfg)
    fam = df[cfg.family_col].fillna("").astype(str).to_numpy() if cfg.family_col in df.columns \
        else np.array([""] * len(df), dtype=object)
    feats = df.drop(columns=[c for c in (cfg.label_col, cfg.family_col) if c in df.columns])
    return _finish(feats, y, fam, cfg)


def _find_id(df, fname, hint):
    if hint:
        if hint not in df.columns:
            raise ValueError(f"id_col '{hint}' is not a column of {fname}. Columns start with {list(df.columns[:8])}")
        return hint
    for c in df.columns:
        if str(c).strip().lower() in ID_NAMES:
            return c
    raise ValueError(f"Could not find a sample-id column in {fname}. Columns start with "
                     f"{list(df.columns[:8])}. Set id_col in src/config.py "
                     f"(run python scripts/inspect_mlran.py to see the columns).")


def _read(cfg, fname):
    path = os.path.join(cfg.data_dir, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Copy the MLRan files into {cfg.data_dir}/ "
                                f"(see the setup section of the plan).")
    df = pd.read_csv(path)
    idc = _find_id(df, fname, cfg.id_col)
    df = df.rename(columns={idc: "__id__"})
    df["__id__"] = df["__id__"].astype(str).str.strip()
    return df


def _pick(col, frames, what):
    """Return a Series indexed by __id__ for column `col`, searching frames in order."""
    if not col:
        avail = {n: [c for c in f.columns if c != "__id__"][:12] for n, f in frames}
        raise ValueError(f"Set {what} in src/config.py. Columns seen (first 12 per file): {avail}")
    for n, f in frames:
        if col in f.columns:
            return f.drop_duplicates("__id__").set_index("__id__")[col]
    raise ValueError(f"{what} '{col}' is not in any of: {[n for n, _ in frames]}")


def load_mlran_files(cfg):
    """layout='mlran_files': stack the feature files, then attach label and family by sample id."""
    xs = [_read(cfg, f) for f in cfg.x_files]
    cols0 = set(xs[0].columns)
    for f, x in zip(cfg.x_files, xs):
        if set(x.columns) != cols0:
            raise ValueError(f"{f} has different columns from {cfg.x_files[0]}")
    X = pd.concat(xs, ignore_index=True)
    if X["__id__"].duplicated().any():
        raise ValueError("Duplicate sample ids across the feature files.")
    lab, meta = _read(cfg, cfg.labels_file), _read(cfg, cfg.metadata_file)
    frames = [("labels", lab), ("metadata", meta)]
    label = _pick(cfg.label_col, frames, "label_col")
    family = _pick(cfg.family_col, frames, "family_col") if cfg.family_col else None
    ids = X["__id__"]
    have = ids.isin(label.index)
    if have.sum() == 0:
        raise ValueError("No sample ids matched between the feature files and the labels. "
                         "Check id_col (ids may be formatted differently).")
    if (~have).any():
        print(f"WARNING: dropping {(~have).sum()} rows with no label.")
    X = X[have].reset_index(drop=True)
    ids = X["__id__"]
    y = _to_binary_label(label.loc[ids].reset_index(drop=True), cfg)
    fam = family.reindex(ids).fillna("").astype(str).to_numpy() if family is not None \
        else np.array([""] * len(ids), dtype=object)
    feats = X.drop(columns=["__id__", cfg.label_col, cfg.family_col], errors="ignore")
    return _finish(feats, y, fam, cfg)


def load_dataset(cfg):
    return load_mlran_files(cfg) if cfg.layout == "mlran_files" else load_table(cfg)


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
