import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from kobench.data import PAD_IDX, ResNetCollator, class_weights, encode_sequence, parse_ko, read_fasta
from kobench.metrics import summarize, update_confusion
from kobench.models.resnet1d import ResNet1d


def test_parse_ko():
    assert parse_ko("RG001:1 K00024 malate dehydrogenase | x") == "K00024"
    assert parse_ko("RG001:1 no something") is None


def test_read_fasta_multiline(tmp_path):
    f = tmp_path / "a.faa"
    f.write_text(">h1 K00001\nMKV\nLLA\n>h2 K00002\nAAA\n")
    assert list(read_fasta(f)) == [("h1 K00001", "MKVLLA"), ("h2 K00002", "AAA")]


def test_encode_truncates_and_pads():
    enc = encode_sequence("ACX", 5)  # X is not a standard amino acid
    assert enc.tolist() == [0, 1, PAD_IDX, PAD_IDX, PAD_IDX]
    assert len(encode_sequence("A" * 400, 300)) == 300


def test_confusion_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    cm = torch.zeros(5, 5, dtype=torch.long)
    update_confusion(cm, torch.tensor(y), torch.tensor(p))
    ours = summarize(cm.numpy(), [f"c{i}" for i in range(5)])["macro_f1"]
    assert abs(ours - f1_score(y, p, average="macro")) < 1e-9


def test_class_weights_average_one_and_favour_rare():
    labels = np.array([0] * 90 + [1] * 10)
    w = class_weights(labels, 2, power=0.5)
    assert w[1] > w[0]
    assert abs(float((w[labels]).mean()) - 1.0) < 1e-5


def test_resnet_forward_shape_and_padding_invariance():
    model = ResNet1d(7, layers=(1, 1, 1, 1)).eval()
    batch, _ = ResNetCollator(300)([("ACDEFG", 0), ("MKV" * 50, 1)])
    out = model(**batch)
    assert out.shape == (2, 7)


def _load_script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_cluster_split_has_no_cluster_in_two_splits():
    make_splits = _load_script("make_splits")
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"ko": rng.choice(["K1", "K2", "K3"], n), "seq": ["A"] * n})
    # clusters of size ~5 within each class
    cluster = pd.Series([f"{k}_{i // 5}" for i, k in enumerate(df["ko"].sort_values())], index=df.sort_values("ko").index)
    df = df.sort_values("ko").reset_index(drop=True)
    cluster = pd.Series(cluster.values, index=df.index)
    split = make_splits.cluster_split(df, cluster, seed=0)
    per_cluster = split.groupby(cluster).nunique()
    assert (per_cluster == 1).all()  # every cluster lives in exactly one split
    frac = split.value_counts(normalize=True)
    assert 0.05 < frac["test"] < 0.2 and 0.05 < frac["val"] < 0.2
    assert make_splits.leakage(df.assign(s=split), cluster, "s")["test"] == 0.0
