"""E7: time one forward + backward + Adam step of a PPO-sized MLP, phaethon.grad vs torch CPU.

Usage: uv run python benchmarks/engine_vs_torch.py
Writes results/engine-vs-torch/metrics.json and prints a markdown table.
"""

from __future__ import annotations

import os

# OpenBLAS with one thread per core (16 here) is up to 25x slower on the thin
# (30 x 1024) @ (1024 x 256) weight-gradient matmul; 4 threads avoids that.
THREADS = 4
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(THREADS))

import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from phaethon.grad import Tensor, nn, optim  # noqa: E402

torch.set_num_threads(THREADS)

OBS_DIM, ACT_DIM = 30, 2
BATCHES = [64, 256, 1024, 4096]
HIDDEN = [64, 256]
ROOT = Path(__file__).resolve().parents[1]


def median_ms(fn: Callable[[], object], repeats: int = 50) -> float:
    for _ in range(5):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def ours_step(hidden: int, batch: int) -> Callable[[], object]:
    rng = np.random.default_rng(0)
    model = nn.Sequential(
        nn.Linear(OBS_DIM, hidden, rng=rng),
        nn.Tanh(),
        nn.Linear(hidden, hidden, rng=rng),
        nn.Tanh(),
        nn.Linear(hidden, ACT_DIM, rng=rng),
    )
    opt = optim.Adam(model.parameters(), lr=3e-4)
    x = Tensor(rng.standard_normal((batch, OBS_DIM)).astype(np.float32))
    y = Tensor(rng.standard_normal((batch, ACT_DIM)).astype(np.float32))

    def step() -> None:
        loss = nn.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return step


def torch_step(hidden: int, batch: int) -> Callable[[], object]:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, ACT_DIM),
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    x, y = torch.randn(batch, OBS_DIM), torch.randn(batch, ACT_DIM)

    def step() -> None:
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return step


def main() -> None:
    rows = []
    for hidden in HIDDEN:
        for batch in BATCHES:
            ours = median_ms(ours_step(hidden, batch))
            theirs = median_ms(torch_step(hidden, batch))
            rows.append(
                {
                    "hidden": hidden,
                    "batch": batch,
                    "phaethon_ms": round(ours, 3),
                    "torch_ms": round(theirs, 3),
                    "slowdown": round(ours / theirs, 2),
                }
            )

    print("| MLP | batch | phaethon.grad (ms) | torch CPU (ms) | slowdown |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| 2x{r['hidden']} | {r['batch']} | {r['phaethon_ms']:.2f} | "
            f"{r['torch_ms']:.2f} | {r['slowdown']:.1f}x |"
        )

    out = ROOT / "results" / "engine-vs-torch"
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cpu": platform.processor(),
        "threads": THREADS,
        "dtype": "float32",
        "measure": "median of 50 forward+backward+Adam steps",
    }
    with open(out / "metrics.json", "w", newline="\n") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
