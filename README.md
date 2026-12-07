# leakage-check: Detect Train/Test Data Leakage and Measure How Much It Inflates Your Score

**A tiny, numpy-only Python library and CLI for ML evaluation hygiene: finds groups (patients, users, drives, sessions) and near-duplicate samples shared between train and test, and measures the score inflation a leaky split would cause.**

[![ci](https://github.com/rkparikh77/leakage-check/actions/workflows/ci.yml/badge.svg)](https://github.com/rkparikh77/leakage-check/actions/workflows/ci.yml)

Random train/test splits are the default almost everywhere, and they quietly leak whenever several rows come from the same source: slices of one MRI scan, minutes of one drive, sessions of one user. The model learns to recognise the source instead of solving the task, and the test score goes up for the wrong reason.

## Real example: brain MRI

Tumor-type classification on 3,064 MRI slices from 233 patients (Cheng et al., 2015), with a deliberately simple 1-nearest-neighbour model ([`examples/mri_example.py`](https://github.com/rkparikh77/leakage-check/blob/main/examples/mri_example.py), 16 s on a laptop):

```text
>>> print(leakage_gap(nn_accuracy, X, y, groups=patient_id, repeats=5))
Group-wise split: 0.7177. Random split: 0.9463. A random split would overstate the score by +0.2286 (+/- 0.0389 over 5 repeats).

>>> print(near_duplicates(X_train, X_test, threshold=0.95))     # random split
LEAK: 70 of 537 test rows (13%) have a near-copy in train (cosine similarity >= 0.95).
                                                                # patient-wise split: 1 of 537
```

A random split reports 94.6% accuracy; on patients the model has never seen it gets 71.8%. The same effect, measured with a full U-Net in [brain-tumor-unet](https://github.com/rkparikh77/brain-tumor-unet), inflated tumor-type accuracy from 89.1% to 97.0%.

## Install

```bash
pip install leakage-check          # or: pip install git+https://github.com/rkparikh77/leakage-check
```

## Use

```python
from leakage_check import group_overlap, near_duplicates, leakage_gap

# 1. Is any patient / user / drive on both sides of my split?
print(group_overlap(train_df.patient_id, test_df.patient_id))
# LEAK: 12 of 47 test groups (26%) also appear in train, covering 140 of 560 test rows (25%). Examples: ...

# 2. No group id? Look for near-copies (features, flattened images or embeddings).
print(near_duplicates(X_train, X_test, threshold=0.98))

# 3. How much would a random split have flattered my model?
def fit_score(X_tr, y_tr, X_te, y_te):
    return MyModel().fit(X_tr, y_tr).score(X_te, y_te)          # any model, any metric (higher = better)

print(leakage_gap(fit_score, X, y, groups, repeats=5))
```

Command line (exits with code 1 on a leak, so it can gate CI):

```bash
leakage-check train.csv test.csv --group patient_id --features age,bmi,hr
```

Need a leak-free split? `group_split(groups, test_size=0.2)` keeps every group on one side (or use scikit-learn's `GroupKFold` / `StratifiedGroupKFold`).

## How it works

- `group_overlap`: set intersection of group ids, with the share of test rows affected.
- `near_duplicates`: cosine similarity between every test row and every training row, computed in chunks so memory stays bounded. Features are centred on the training mean first, so a shared offset (a dark image background, a constant column) does not make unrelated rows look identical.
- `leakage_gap`: trains your model on a group-wise split and on a random split with the same test size, averaged over repeats.

## When to use it

Medical imaging (patients), autonomous driving and robotics (drives, episodes), recommender systems (users), time series (sessions, devices), speech (speakers), anything scraped (duplicate documents). Run it before you report a number.

## Development

```bash
pip install -e ".[test]" && pytest -q
```

Issues and pull requests are welcome, especially new checks (temporal leakage, target leakage through features) and real-world examples.

MIT licensed.
