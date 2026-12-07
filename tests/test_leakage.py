import numpy as np
import pytest

from leakage_check import group_overlap, group_split, leakage_gap, near_duplicates, random_split
from leakage_check.cli import main


def test_group_overlap_counts_shared_groups_and_rows():
    r = group_overlap(["a", "a", "b", "c"], ["c", "c", "d", "e"])
    assert r.shared_groups == ["c"] and r.leaked_rows == 2 and r.n_test_groups == 3
    assert r.leaked_row_fraction == pytest.approx(0.5) and not r.ok
    assert group_overlap([1, 2], [3]).ok


def test_near_duplicates_finds_planted_copies_only():
    rng = np.random.default_rng(0)
    tr = rng.normal(size=(500, 32))
    te = rng.normal(size=(100, 32))
    te[:7] = tr[[3, 50, 99, 120, 200, 301, 499]] + 0.01 * rng.normal(size=(7, 32))
    r = near_duplicates(tr, te, threshold=0.98, chunk=64)          # small chunk exercises the chunk merge
    assert sorted(r.test_index.tolist()) == list(range(7))
    assert r.train_index.tolist() == [3, 50, 99, 120, 200, 301, 499]


def test_near_duplicates_ignores_shared_offset():
    # images on the same dark background: raw cosine similarity is high for unrelated images
    rng = np.random.default_rng(1)
    tr = 100 + rng.normal(size=(200, 64))
    te = 100 + rng.normal(size=(50, 64))
    assert near_duplicates(tr, te).ok


def test_group_split_keeps_groups_whole():
    g = np.repeat(np.arange(30), 5)
    tr, te = group_split(g, 0.2, seed=3)
    assert group_overlap(g[tr], g[te]).ok and len(np.unique(g[te])) == 6
    tr, te = random_split(len(g), 0.2)
    assert len(te) == 30 and not set(tr) & set(te)


def nn_accuracy(Xtr, ytr, Xte, yte):
    d = ((Xte[:, None] - Xtr[None]) ** 2).sum(-1)
    return float((ytr[d.argmin(1)] == yte).mean())


def test_leakage_gap_detects_memorisable_groups():
    # each group (e.g. a patient) has its own feature signature and its own label, unrelated across groups:
    # a 1-NN model can only "succeed" by recognising the group, which a random split lets it do
    rng = np.random.default_rng(0)
    n_groups, per = 40, 10
    centres = rng.normal(size=(n_groups, 8)) * 3
    labels = rng.integers(0, 2, n_groups)
    groups = np.repeat(np.arange(n_groups), per)
    X = centres[groups] + 0.3 * rng.normal(size=(len(groups), 8))
    y = labels[groups]
    rep = leakage_gap(nn_accuracy, X, y, groups, repeats=3)
    assert rep.random_score > 0.95                 # memorised
    assert rep.group_score < 0.75                  # near chance on unseen groups
    assert rep.gap > 0.25 and "overstate" in str(rep)


def test_cli_exit_codes(tmp_path):
    (tmp_path / "tr.csv").write_text("pid,x\n1,0.1\n2,0.5\n3,0.9\n")
    (tmp_path / "te.csv").write_text("pid,x\n3,0.2\n4,0.3\n")
    (tmp_path / "ok.csv").write_text("pid,x\n7,0.2\n")
    assert main([str(tmp_path / "tr.csv"), str(tmp_path / "te.csv"), "--group", "pid"]) == 1
    assert main([str(tmp_path / "tr.csv"), str(tmp_path / "ok.csv"), "--group", "pid"]) == 0
