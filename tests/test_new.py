import json
import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.data import build_groups, load_dataset
from src.evaluators import CCE
from src.run import build_config, check_family_overlap
from src.splits import outer_splits


class _Args:
    config = data = data_dir = id_col = label_col = family_col = benign_group_col = None
    protocol = seeds = out = iters = None


def test_small_family_group_is_never_held_out():
    rng = np.random.RandomState(0)
    groups, y = [], []
    for f in range(14):
        groups += [f"fam:{f}"] * 30; y += [1] * 30
    groups += ["SMALL"] * 12; y += [1] * 12
    for b in range(20):
        groups += [f"ben:{b}"] * 40; y += [0] * 40
    groups, y = np.array(groups, dtype=object), np.array(y)
    for name, dev, test in outer_splits(groups, y, Config()):
        assert "SMALL" not in set(groups[test])
        assert "SMALL" in set(groups[dev])


def test_family_overlap_check_raises():
    family = np.array(["a", "a", "b", ""], dtype=object)
    y = np.array([1, 1, 1, 0])
    check_family_overlap(family, y, np.array([0, 2]), np.array([3]))     # fine
    with pytest.raises(AssertionError):
        check_family_overlap(family, y, np.array([0]), np.array([1]))    # family 'a' on both sides


class _Stub:
    """A fake CCE member with fixed probabilities, p-values and thresholds."""
    def __init__(self, proba, trust, tau):
        self.proba, self._trust, self.tau, self.cal_rejection = proba, trust, np.array(tau), 0.0
    def score(self, X):
        return self.proba
    def trust(self, proba, labels):
        return np.array([self._trust[i][l] for i, l in enumerate(labels)])


def _cce(members, vote):
    c = CCE.__new__(CCE)
    c.members, c.quorum, c.vote, c.fit_time, c.cal_rejection = members, 3, vote, 0.0, 0.0
    return c


def test_cce_vote_rules():
    # one test sample. Three models predict class 1 and two predict class 0.
    p1, p0 = np.array([[0.2, 0.8]]), np.array([[0.7, 0.3]])
    # trust[i][class]; thresholds tau[class]
    accept = {0: 0.9, 1: 0.9}; reject = {0: 0.0, 1: 0.0}
    tau = [0.5, 0.5]
    # models 0-2 predict 1 but only model 0 accepts; models 3-4 predict 0 and both accept
    ms = [_Stub(p1, [accept], tau), _Stub(p1, [reject], tau), _Stub(p1, [reject], tau),
          _Stub(p0, [accept], tau), _Stub(p0, [accept], tau)]
    X = np.zeros((1, 1))
    # paper rule: accepts counted from each model's OWN prediction, class agreement not needed -> 3 accepts
    assert _cce(ms, "paper").predict(X)["accept"][0]
    # agree rule: majority class is 1; only model 0 accepts class 1 -> reject
    assert not _cce(ms, "agree").predict(X)["accept"][0]
    # base prediction is the majority of the members
    assert _cce(ms, "paper").predict(X)["pred"][0] == 1
    # soft rule: margins for class 1 = [0.4, -0.5, -0.5, 0.4, 0.4] -> mean 0.04 >= 0 -> accept
    assert _cce(ms, "soft").predict(X)["accept"][0]


def _write_fake_mlran(tmp, with_category=True):
    rng = np.random.RandomState(0)
    n = 200
    ids = [f"s{i}" for i in range(n)]
    X = pd.DataFrame(rng.randint(0, 2, (n, 6)), columns=[f"f{i}" for i in range(6)])
    X.insert(0, "sample_id", ids)
    X.iloc[:150].to_csv(tmp / "MLRan_X_train_RFE.csv", index=False)
    X.iloc[150:].to_csv(tmp / "MLRan_X_test_RFE.csv", index=False)
    lab = pd.DataFrame({"sample_id": ids, "label": ["ransomware"] * 100 + ["goodware"] * 100})
    lab.to_csv(tmp / "MLRan_labels.csv", index=False)
    meta = pd.DataFrame({"sample_id": ids, "family": [f"F{i % 4}" for i in range(100)] + [""] * 100,
                         "goodware_category": [""] * 100 + [f"c{i % 5}" for i in range(100)]})
    meta.to_csv(tmp / "mlran_dataset_metadata.csv", index=False)


def test_loader_joins_files_and_uses_benign_category(tmp_path):
    _write_fake_mlran(tmp_path)
    cfg = Config(data_dir=str(tmp_path), label_col="label", family_col="family",
                 benign_group_col="goodware_category", min_family_size=5)
    X, y, fam, bg = load_dataset(cfg)
    assert X.shape == (200, 6) and y.sum() == 100
    assert set(fam[y == 1]) == {"F0", "F1", "F2", "F3"} and set(fam[y == 0]) == {""}
    groups = build_groups(X, y, fam, bg, cfg)
    assert {g for g in groups if g.startswith("ben:")} == {f"ben:c{i}" for i in range(5)}


def test_loader_tells_you_which_column_to_set(tmp_path):
    _write_fake_mlran(tmp_path)
    with pytest.raises(ValueError, match="label_col"):
        load_dataset(Config(data_dir=str(tmp_path)))


def test_config_json_overrides_and_rejects_unknown_keys(tmp_path):
    good = tmp_path / "c.json"; good.write_text(json.dumps({"label_col": "label", "drop_cols": ["a", "b"]}))
    a = _Args(); a.config = str(good)
    cfg = build_config(a)
    assert cfg.label_col == "label" and cfg.drop_cols == ("a", "b")
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"labell_col": "x"}))
    a.config = str(bad)
    with pytest.raises(ValueError):
        build_config(a)

def test_label_columns_inside_feature_files_are_never_used_as_features(tmp_path):
    """MLRan's feature files carry sample_type, family_label and type_label columns. They must be removed."""
    rng = np.random.RandomState(1)
    n = 120
    ids = [f"s{i}" for i in range(n)]
    y = np.array([1] * 60 + [0] * 60)
    fam = np.array([f"F{i % 3}" for i in range(60)] + [""] * 60)
    feats = pd.DataFrame(rng.randint(0, 2, (n, 5)), columns=["5", "8", "18", "32", "33"])
    X = pd.concat([pd.DataFrame({"sample_id": ids, "sample_type": y, "family_label": 0, "type_label": y}), feats], axis=1)
    X.iloc[:90].to_csv(tmp_path / "MLRan_X_train_RFE.csv", index=False)
    X.iloc[90:].to_csv(tmp_path / "MLRan_X_test_RFE.csv", index=False)
    pd.DataFrame({"sample_id": ids, "sample_type": y, "family_label": 0, "type_label": y}) \
        .to_csv(tmp_path / "MLRan_labels.csv", index=False)
    pd.DataFrame({"sample_id": ids, "sample_type": y, "ransomware_family": np.where(y == 1, fam, "goodware"),
                  "family_label": 0, "type_label": y, "source": "x"}) \
        .to_csv(tmp_path / "mlran_dataset_metadata.csv", index=False)
    cfg = Config(data_dir=str(tmp_path), label_col="sample_type", family_col="ransomware_family")
    Xs, ys, fams, bg = load_dataset(cfg)
    assert Xs.shape == (n, 5)                      # only the 5 real feature columns survive
    assert ys.sum() == 60 and set(fams[ys == 1]) == {"F0", "F1", "F2"}


def test_log1p_option_tames_large_counts(tmp_path):
    _write_fake_mlran(tmp_path)
    df = pd.read_csv(tmp_path / "MLRan_X_train_RFE.csv"); df["f0"] = 15000
    df.to_csv(tmp_path / "MLRan_X_train_RFE.csv", index=False)
    cfg = Config(data_dir=str(tmp_path), label_col="label", family_col="family", log1p_counts=True)
    X, y, fam, bg = load_dataset(cfg)
    assert X.max() < 11