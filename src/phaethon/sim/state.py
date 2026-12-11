"""State of N cars as (N,) float64 arrays."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass
class CarState:
    """x, y: position of the centre of gravity (m); psi: yaw (rad); vx, vy: body-frame
    velocity (m/s); r: yaw rate (rad/s); delta: road-wheel steering angle (rad)."""

    x: F64
    y: F64
    psi: F64
    vx: F64
    vy: F64
    r: F64
    delta: F64

    FIELDS: ClassVar[tuple[str, ...]] = ("x", "y", "psi", "vx", "vy", "r", "delta")

    @classmethod
    def zeros(cls, n: int) -> CarState:
        return cls(*(np.zeros(n) for _ in cls.FIELDS))

    def select(self, idx: NDArray[np.int64] | NDArray[np.bool_]) -> CarState:
        """Copy of the cars at ``idx``."""
        return CarState(*(getattr(self, f)[idx].copy() for f in self.FIELDS))

    def assign(self, idx: NDArray[np.int64] | NDArray[np.bool_], other: CarState) -> None:
        """Overwrite the cars at ``idx`` in place with ``other``."""
        for f in fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)

    @property
    def speed(self) -> F64:
        return np.asarray(np.hypot(self.vx, self.vy))
