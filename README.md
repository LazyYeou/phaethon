# Phaethon

> *Phaethon lost control of the sun chariot. This agent learns not to.*

An agent that learns to race open-wheel cars at the limit of grip. Everything core is built from scratch on NumPy: a reverse-mode autograd engine, a vectorized vehicle simulator with a Pacejka tire model, and PPO/SAC agents. Lap times are compared against a minimum-curvature racing line with a classical controller on the same physics.

Work in progress.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## License

MIT
