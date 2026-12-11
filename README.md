# Phaethon

> *Phaethon lost control of the sun chariot. This agent learns not to.*

An agent that learns to race open-wheel cars at the limit of grip. Everything core is built from scratch on NumPy: a reverse-mode autograd engine, a vectorized vehicle simulator with a Pacejka tire model, and PPO/SAC agents. Lap times are compared against a minimum-curvature racing line with a classical controller on the same physics.

Work in progress.

## Autograd engine

`phaethon.grad` is a reverse-mode autodiff engine on NumPy with a PyTorch-like API: `Tensor`, `nn`, `optim`, `init` and policy distributions. Every op is checked against central differences and against PyTorch with property-based tests; gradients agree to within 1e-9 in float64. A small MLP reaches 97.7% test accuracy on MNIST in about 15 seconds on a laptop CPU.

One forward + backward + Adam step of a PPO-sized MLP (30 → hidden → hidden → 2, float32, 4 threads):

| MLP | batch | phaethon.grad (ms) | torch CPU (ms) | slowdown |
| --- | ---: | ---: | ---: | ---: |
| 2x64 | 64 | 0.20 | 0.36 | 0.5x |
| 2x64 | 256 | 0.50 | 0.43 | 1.1x |
| 2x64 | 1024 | 1.29 | 0.57 | 2.3x |
| 2x64 | 4096 | 6.75 | 1.56 | 4.3x |
| 2x256 | 64 | 1.04 | 0.52 | 2.0x |
| 2x256 | 256 | 1.53 | 0.78 | 2.0x |
| 2x256 | 1024 | 7.13 | 1.76 | 4.0x |
| 2x256 | 4096 | 24.88 | 6.43 | 3.9x |

Reproduce with `uv run python benchmarks/engine_vs_torch.py`. At small batches Python overhead dominates and the engine keeps up with PyTorch. Profiling showed that OpenBLAS with one thread per core was up to 25x slower on the thin weight-gradient matmul, so BLAS is pinned to 4 threads.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Lap viewer

A static web viewer (TypeScript, Vite, Canvas 2D) replays exported laps: speed-coloured
racing line, a ghost car, speed against distance and a G-G diagram. Requires Node 20.

```bash
uv run python scripts/export_telemetry.py   # writes telemetry/
cd viewer && npm install && npm run dev
```

## License

MIT
