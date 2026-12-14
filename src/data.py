"""Load a dataset into (X sparse, y, family, benign_group) and build split groups.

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


def _finish(df_feats, y, family, bgroup, cfg):
    """Turn a feature DataFrame + labels into the arrays the pipeline uses."""
    y = np.asarray(y, dtype=int)
    family = np.where(y == 1, family, "").astype(object)
    bgroup = np.where(y == 0, bgroup, "").astype(object)
    if (family[y == 1] == "").any():
        raise ValueError("Some ransomware rows have no family label. Fix the data or drop them.")
    if y.min() == y.max():
        raise ValueError("Only one class found. Check label_col and positive_labels in the config.")
    feats = df_feats.drop(columns=[c for c in cfg.drop_cols if c in df_feats.columns])
    feats = feats.select_dtypes(include=[np.number])
    X = sp.csr_matrix(feats.to_numpy(dtype=np.float32))
    if cfg.binarize:
        X.data[:] = 1.0
    elif cfg.log1p_counts:
        if X.data.size and X.data.min() < 0:
            raise ValueError("log1p_counts needs non-negative features.")
        X.data = np.log1p(X.data)
    return X, y, family, bgroup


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
    empty = np.array([""] * len(df), dtype=object)
    fam = df[cfg.family_col].fillna("").astype(str).to_numpy() if cfg.family_col in df.columns else empty
    bg = df[cfg.benign_group_col].fillna("").astype(str).to_numpy() \
        if cfg.benign_group_col and cfg.benign_group_col in df.columns else empty
    drop = [c for c in (cfg.label_col, cfg.family_col, cfg.benign_group_col) if c in df.columns]
    return _finish(df.drop(columns=drop), y, fam, bg, cfg)


def _find_id(df, fname, hint):
    if hint:
        if hint not in df.columns:
            raise ValueError(f"id_col '{hint}' is not a column of {fname}. Columns start with {list(df.columns[:8])}")
        return hint
    for c in df.columns:
        if str(c).strip().lower() in ID_NAMES:
            return c
    raise ValueError(f"Could not find a sample-id column in {fname}. Columns start with "
                     f"{list(df.columns[:8])}. Set id_col in configs/mlran.json "
                     f"(run python scripts/inspect_mlran.py to see the columns).")


def _read(cfg, fname):
    path = os.path.join(cfg.data_dir, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Copy the MLRan files into {cfg.data_dir}/")
    df = pd.read_csv(path)
    idc = _find_id(df, fname, cfg.id_col)
    df = df.rename(columns={idc: "__id__"})
    df["__id__"] = df["__id__"].astype(str).str.strip()
    return df


def _pick(col, frames, what):
    """Return a Series indexed by __id__ for column `col`, searching frames in order."""
    if not col:
        avail = {n: [c for c in f.columns if c != "__id__"][:12] for n, f in frames}
        raise ValueError(f"Set {what} in configs/mlran.json. Columns seen (first 12 per file): {avail}")
    for n, f in frames:
        if col in f.columns:
            return f.drop_duplicates("__id__").set_index("__id__")[col]
    raise ValueError(f"{what} '{col}' is not in any of: {[n for n, _ in frames]}")


def load_mlran_files(cfg):
    """layout='mlran_files': stack the feature files, then attach label, family and benign group by id."""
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
    bgroup = _pick(cfg.benign_group_col, frames, "benign_group_col") if cfg.benign_group_col else None
    have = X["__id__"].isin(label.index)
    if have.sum() == 0:
        raise ValueError("No sample ids matched between the feature files and the labels. "
                         "Check id_col (ids may be formatted differently).")
    if (~have).any():
        print(f"WARNING: dropping {(~have).sum()} rows with no label.")
    X = X[have].reset_index(drop=True)
    ids = X["__id__"]
    y = _to_binary_label(label.loc[ids].reset_index(drop=True), cfg)
    empty = np.array([""] * len(ids), dtype=object)
    fam = family.reindex(ids).fillna("").astype(str).to_numpy() if family is not None else empty
    bg = bgroup.reindex(ids).fillna("").astype(str).to_numpy() if bgroup is not None else empty
    # SAFETY: any column of the feature files that also appears in the labels or metadata file
    # (for example sample_type, family_label, type_label) is a label, not a feature. Remove it.
    label_like = {c for f in (lab, meta) for c in f.columns if c != "__id__"}
    leaked = [c for c in X.columns if c in label_like]
    if leaked:
        print(f"Removed label-like columns from the features: {leaked}")
    drop = ["__id__", cfg.label_col, cfg.family_col, cfg.benign_group_col] + leaked
    feats = X.drop(columns=[c for c in drop if c], errors="ignore")
    return _finish(feats, y, fam, bg, cfg)


def load_dataset(cfg):
    return load_mlran_files(cfg) if cfg.layout == "mlran_files" else load_table(cfg)


def build_groups(X, y, family, bgroup, cfg, seed=0):
    """Group id per row.

    Ransomware: "fam:<family>" for families with at least min_family_size samples, otherwise "SMALL"
    (SMALL is never held out for testing). Benign: the goodware category if one was given for every
    benign row, otherwise SVD + KMeans clusters (computed on all benign rows: a documented limitation).
    """
    groups = np.empty(len(y), dtype=object)
    counts = pd.Series(family[y == 1]).value_counts()
    small = set(counts[counts < cfg.min_family_size].index)
    for i in np.where(y == 1)[0]:
        groups[i] = "SMALL" if family[i] in small else "fam:" + family[i]
    ben = np.where(y == 0)[0]
    if cfg.benign_group_col and (bgroup[ben] != "").all():
        for i in ben:
            groups[i] = "ben:" + bgroup[i]
        return groups
    n_comp = min(cfg.svd_components, X.shape[1] - 1, max(2, len(ben) - 1))
    Z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X[ben])
    km = KMeans(n_clusters=cfg.n_benign_groups, n_init=10, random_state=seed).fit(Z)
    for i, c in zip(ben, km.labels_):
        groups[i] = f"ben:{c}"
    return groups
