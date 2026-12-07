"""Real-data example: tumor-type classification on brain MRI (Cheng et al. 2015; 3,064 slices, 233 patients).

    python examples/mri_example.py path/to/slices.npz     # arrays: x (N,256,256) images, label (N,), pid (N,)

A deliberately simple model (1-nearest-neighbour on 32x32 thumbnails) so the leak is easy to see:
it can recognise a patient from another slice of the same scan, but not a tumor type in a new patient.
"""
import sys

import numpy as np

from leakage_check import group_split, leakage_gap, near_duplicates

z = np.load(sys.argv[1])
x = z["x"].reshape(-1, 32, 8, 32, 8).mean((2, 4)).reshape(len(z["x"]), -1)     # 256x256 -> 32x32
y, pid = z["label"], z["pid"]


def nn_accuracy(Xtr, ytr, Xte, yte):
    a = Xtr / np.linalg.norm(Xtr, axis=1, keepdims=True)
    b = Xte / np.linalg.norm(Xte, axis=1, keepdims=True)
    return float((ytr[(b @ a.T).argmax(1)] == yte).mean())


print(leakage_gap(nn_accuracy, x, y, pid, test_size=0.2, repeats=5))
tr, te = group_split(pid, 0.2)
rng = np.random.default_rng(0); perm = rng.permutation(len(x)); k = len(te)
print("random split: ", near_duplicates(x[perm[k:]], x[perm[:k]], threshold=0.95))
print("patient split:", near_duplicates(x[tr], x[te], threshold=0.95))
