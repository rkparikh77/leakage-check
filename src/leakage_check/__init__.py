"""Find train/test leakage and measure how much it inflates your score.

Three checks, numpy only:

- group_overlap:   the same patient / drive / user / session on both sides of a split.
- near_duplicates: test rows that are (almost) copies of training rows, for when there is no group id.
- leakage_gap:     train your model on a group-wise split and on a naive random split and report the
                   difference. That gap is how much a leaky evaluation would have flattered you.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

__all__ = ["OverlapReport", "DuplicateReport", "GapReport", "group_overlap", "near_duplicates",
           "group_split", "random_split", "leakage_gap"]
__version__ = "0.1.0"


@dataclass
class OverlapReport:
    shared_groups: list
    n_test_groups: int
    n_test_rows: int
    leaked_rows: int

    @property
    def leaked_group_fraction(self) -> float:
        return len(self.shared_groups) / max(self.n_test_groups, 1)

    @property
    def leaked_row_fraction(self) -> float:
        return self.leaked_rows / max(self.n_test_rows, 1)

    @property
    def ok(self) -> bool:
        return not self.shared_groups

    def __str__(self) -> str:
        if self.ok:
            return f"No group appears in both train and test ({self.n_test_groups} test groups)."
        ex = ", ".join(map(str, self.shared_groups[:5])) + (" ..." if len(self.shared_groups) > 5 else "")
        return (f"LEAK: {len(self.shared_groups)} of {self.n_test_groups} test groups "
                f"({self.leaked_group_fraction:.0%}) also appear in train, covering {self.leaked_rows} of "
                f"{self.n_test_rows} test rows ({self.leaked_row_fraction:.0%}). Examples: {ex}")


def group_overlap(train_groups: Sequence, test_groups: Sequence) -> OverlapReport:
    """Groups (patients, drives, users...) present on both sides of a split."""
    tr, te = np.asarray(train_groups), np.asarray(test_groups)
    shared = np.intersect1d(np.unique(tr), np.unique(te))
    return OverlapReport(shared_groups=shared.tolist(), n_test_groups=len(np.unique(te)),
                         n_test_rows=len(te), leaked_rows=int(np.isin(te, shared).sum()))


@dataclass
class DuplicateReport:
    test_index: np.ndarray            # test rows that have a near-copy in train
    train_index: np.ndarray           # the closest training row for each of them
    similarity: np.ndarray            # their cosine similarity
    n_test_rows: int
    threshold: float

    @property
    def fraction(self) -> float:
        return len(self.test_index) / max(self.n_test_rows, 1)

    @property
    def ok(self) -> bool:
        return len(self.test_index) == 0

    def __str__(self) -> str:
        if self.ok:
            return f"No test row has a training row with cosine similarity >= {self.threshold}."
        return (f"LEAK: {len(self.test_index)} of {self.n_test_rows} test rows ({self.fraction:.0%}) have a "
                f"near-copy in train (cosine similarity >= {self.threshold}).")


def near_duplicates(X_train, X_test, threshold: float = 0.98, chunk: int = 2048) -> DuplicateReport:
    """Test rows whose nearest training row has cosine similarity >= threshold.

    X can be any array with one row per sample (features, flattened images, embeddings). Rows are
    mean-centred per feature (using train statistics) so that a shared offset, such as a dark image
    background, does not make everything look alike.
    """
    A = np.asarray(X_train, dtype=np.float32).reshape(len(X_train), -1)
    B = np.asarray(X_test, dtype=np.float32).reshape(len(X_test), -1)
    mu = A.mean(0, keepdims=True)
    A, B = A - mu, B - mu
    A /= np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12)
    B /= np.linalg.norm(B, axis=1, keepdims=True).clip(1e-12)
    best_sim = np.full(len(B), -np.inf, np.float32)
    best_idx = np.zeros(len(B), np.int64)
    for i in range(0, len(A), chunk):                # chunk over train so memory stays bounded
        s = B @ A[i:i + chunk].T
        j = s.argmax(1)
        v = s[np.arange(len(B)), j]
        better = v > best_sim
        best_sim[better], best_idx[better] = v[better], j[better] + i
    hit = np.nonzero(best_sim >= threshold)[0]
    return DuplicateReport(hit, best_idx[hit], best_sim[hit], len(B), threshold)


def group_split(groups: Sequence, test_size: float = 0.2, seed: int = 0):
    """Row indices (train, test) with every group entirely on one side."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(test_size * len(uniq))))
    test_groups = rng.choice(uniq, n_test, replace=False)
    te = np.isin(g, test_groups)
    return np.nonzero(~te)[0], np.nonzero(te)[0]


def random_split(n: int, test_size: float = 0.2, seed: int = 0):
    """Row indices (train, test) ignoring groups: the common, leaky default."""
    perm = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(test_size * n)))
    return np.sort(perm[k:]), np.sort(perm[:k])


@dataclass
class GapReport:
    group_scores: list = field(default_factory=list)
    random_scores: list = field(default_factory=list)

    @property
    def group_score(self) -> float:
        return float(np.mean(self.group_scores))

    @property
    def random_score(self) -> float:
        return float(np.mean(self.random_scores))

    @property
    def gap(self) -> float:
        return self.random_score - self.group_score

    def __str__(self) -> str:
        n = len(self.group_scores)
        sd = (f" (+/- {np.std(np.subtract(self.random_scores, self.group_scores)):.4f} over {n} repeats)" if n > 1 else "")
        return (f"Group-wise split: {self.group_score:.4f}. Random split: {self.random_score:.4f}. "
                f"A random split would overstate the score by {self.gap:+.4f}{sd}.")


def leakage_gap(fit_score: Callable, X, y, groups: Sequence, test_size: float = 0.2, repeats: int = 1,
                seed: int = 0) -> GapReport:
    """Score the same model on a group-wise split and on a random split of the same size.

    fit_score(X_train, y_train, X_test, y_test) -> float trains a fresh model and returns its test
    score (higher is better). A positive gap means the random split leaks.
    """
    X, y = np.asarray(X), np.asarray(y)
    rep = GapReport()
    for r in range(repeats):
        tr, te = group_split(groups, test_size, seed + r)
        rep.group_scores.append(float(fit_score(X[tr], y[tr], X[te], y[te])))
        tr, te = random_split(len(X), len(te) / len(X), seed + r)       # same test size as the group split
        rep.random_scores.append(float(fit_score(X[tr], y[tr], X[te], y[te])))
    return rep
