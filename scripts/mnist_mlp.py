"""Sanity check for phaethon.grad: train an MLP on MNIST and report test accuracy.

Usage: uv run python scripts/mnist_mlp.py [--epochs 5] [--seed 0]
Downloads MNIST (~11 MB) into data/mnist/ on first run and writes results/mnist-mlp/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from phaethon.grad import Tensor, nn, optim

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mnist"
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def read_idx(path: Path) -> np.ndarray:
    """Parse a gzipped IDX file (uint8 data), validating its header."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    zero, dtype_code, ndim = raw[0:2], raw[2], raw[3]
    if zero != b"\x00\x00" or dtype_code != 0x08:
        raise ValueError(f"{path.name}: not a uint8 IDX file")
    dims = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim))
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != np.prod(dims):
        raise ValueError(f"{path.name}: expected {dims}, got {data.size} values")
    return data.reshape(dims)


def load_mnist() -> dict[str, np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in FILES.items():
        path = DATA_DIR / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(MIRROR + name, path)
        out[key] = read_idx(path)
    return out


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """Mean cross-entropy. logits: (N, C), labels: (N,) int class ids."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_probs = z - z.exp().sum(axis=1, keepdims=True).log()
    one_hot = np.eye(logits.shape[1], dtype=logits.dtype)[labels]
    return -(log_probs * one_hot).sum(axis=1).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mnist = load_mnist()
    train_x = mnist["train_x"].reshape(-1, 784).astype(np.float32) / 255.0
    test_x = mnist["test_x"].reshape(-1, 784).astype(np.float32) / 255.0
    train_y, test_y = mnist["train_y"].astype(np.int64), mnist["test_y"].astype(np.int64)

    rng = np.random.default_rng(args.seed)
    model = nn.Sequential(
        nn.Linear(784, args.hidden, rng=rng),
        nn.ReLU(),
        nn.Linear(args.hidden, args.hidden, rng=rng),
        nn.ReLU(),
        nn.Linear(args.hidden, 10, rng=rng),
    )
    opt = optim.Adam(model.parameters(), lr=args.lr)

    def accuracy(x: np.ndarray, y: np.ndarray) -> float:
        preds = np.concatenate(
            [model(Tensor(x[i : i + 1000])).data.argmax(axis=1) for i in range(0, len(x), 1000)]
        )
        return float((preds == y).mean())

    start = time.perf_counter()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_x))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            loss = cross_entropy(model(Tensor(train_x[idx])), train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        acc = accuracy(test_x, test_y)
        print(f"epoch {epoch + 1}: loss {total / len(order):.4f}, test acc {acc:.4f}")
    elapsed = time.perf_counter() - start

    metrics = {"test_accuracy": accuracy(test_x, test_y), "train_seconds": round(elapsed, 1)}
    out_dir = ROOT / "results" / "mnist-mlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
