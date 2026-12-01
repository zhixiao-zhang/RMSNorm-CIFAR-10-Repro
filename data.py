"""CIFAR-10 loading with the WeightNorm-code preprocessing used by the RMSNorm paper.

1. pixels -> (x - 127.5) / 128
2. ZCA whitening fit on the 50k training images (regularization 1e-5 added to
   the eigenvalues), applied to train and test.
No data augmentation (matches TimSalimans/weight_norm train.py).

The whitened tensors are cached to <data_dir>/cifar10_zca.pt so ZCA runs once.
"""

import os
import pickle
import tarfile
import urllib.request

import numpy as np
import torch

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
FOLDER = "cifar-10-batches-py"


def _download(data_dir):
    folder = os.path.join(data_dir, FOLDER)
    if os.path.isdir(folder):
        return folder
    os.makedirs(data_dir, exist_ok=True)
    archive = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if not os.path.exists(archive):
        print(f"Downloading CIFAR-10 to {archive} ...")
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(data_dir, filter="data")
    return folder


def _load_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    x = np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    y = np.asarray(d["labels"], dtype=np.int64)
    return x, y


def load_raw(data_dir):
    folder = _download(data_dir)
    parts = [_load_batch(os.path.join(folder, f"data_batch_{i}")) for i in range(1, 6)]
    xtr = np.concatenate([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    xte, yte = _load_batch(os.path.join(folder, "test_batch"))
    return xtr, ytr, xte, yte


def zca_whiten(xtr, xte, reg=1e-5):
    """Fit ZCA on xtr (N, D) float64 and apply to both sets."""
    mean = xtr.mean(axis=0)
    xc = xtr - mean
    sigma = xc.T @ xc / xc.shape[0]
    s, u = np.linalg.eigh(sigma)
    w = (u * (1.0 / np.sqrt(s + reg))) @ u.T
    return (xc @ w).astype(np.float32), ((xte - mean) @ w).astype(np.float32)


def load_cifar10_zca(data_dir="data"):
    """Returns (xtr, ytr, xte, yte) as CPU tensors; x is float32 (N, 3, 32, 32)."""
    cache = os.path.join(data_dir, "cifar10_zca.pt")
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]

    xtr, ytr, xte, yte = load_raw(data_dir)
    scale = lambda x: (x.reshape(len(x), -1).astype(np.float64) - 127.5) / 128.0
    print("Fitting ZCA whitening on the training set (one-time) ...")
    wtr, wte = zca_whiten(scale(xtr), scale(xte))
    d = {
        "xtr": torch.from_numpy(wtr.reshape(-1, 3, 32, 32)),
        "ytr": torch.from_numpy(ytr),
        "xte": torch.from_numpy(wte.reshape(-1, 3, 32, 32)),
        "yte": torch.from_numpy(yte),
    }
    torch.save(d, cache)
    return d["xtr"], d["ytr"], d["xte"], d["yte"]
