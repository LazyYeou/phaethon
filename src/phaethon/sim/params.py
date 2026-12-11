"""Vehicle parameters, loaded from configs/vehicle/<name>.yaml."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "vehicle"
GRAVITY = 9.81  # m/s^2


@dataclass(frozen=True)
class VehicleParams:
    """SI units throughout. Values in the shipped config are approximate, not team data."""

    mass: float  # kg
    lf: float  # m, CoG to front axle
    lr: float  # m, CoG to rear axle
    width: float  # m
    max_steer: float  # rad
    max_steer_rate: float  # rad/s
    max_power: float  # W
    max_drive_accel: float  # m/s^2
    mu: float  # tyre friction coefficient
    cd_a: float  # m^2
    cl_a: float  # m^2
    rho: float  # kg/m^3

    @property
    def wheelbase(self) -> float:
        return self.lf + self.lr


def load_vehicle(name: str, config_dir: Path = CONFIG_DIR) -> VehicleParams:
    raw = yaml.safe_load((config_dir / f"{name}.yaml").read_text())
    expected = {f.name for f in fields(VehicleParams)}
    if set(raw) != expected:
        raise ValueError(
            f"{name}.yaml: missing {expected - set(raw)}, unknown {set(raw) - expected}"
        )
    return VehicleParams(**{k: float(v) for k, v in raw.items()})
