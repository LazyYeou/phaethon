"""Gradient-descent optimizers, gradient clipping and LR scheduling."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from phaethon.grad.tensor import Array, Tensor


class Optimizer:
    """Updates ``params`` in place from their ``.grad``; params without grad are skipped."""

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params = list(params)
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """SGD with optional momentum and L2 weight decay (torch.optim.SGD semantics)."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._buf: list[Array | None] = [None] * len(self.params)

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.weight_decay * p.data if self.weight_decay else p.grad
            if self.momentum:
                buf = self._buf[i]
                g = g.copy() if buf is None else self.momentum * buf + g
                self._buf[i] = g
            p.data -= self.lr * g


class Adam(Optimizer):
    """Adam (Kingma & Ba 2015) with bias correction and L2 weight decay (torch.optim.Adam)."""

    decoupled_weight_decay = False

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]
        self._t = [0] * len(self.params)

    def step(self) -> None:
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay:
                if self.decoupled_weight_decay:
                    p.data *= 1.0 - self.lr * self.weight_decay
                else:
                    g = g + self.weight_decay * p.data
            self._t[i] += 1
            t = self._t[i]
            m, v = self._m[i], self._v[i]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * g * g
            m_hat = m / (1.0 - b1**t)
            v_hat = v / (1.0 - b2**t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter 2019, torch.optim.AdamW)."""

    decoupled_weight_decay = True

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay)


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
    """Scale all grads in place so their joint L2 norm is at most ``max_norm``.

    Returns: the joint norm before clipping.
    """
    grads = [p.grad for p in params if p.grad is not None]
    total = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
    coef = max_norm / (total + 1e-6)
    if coef < 1.0:
        for g in grads:
            g *= coef
    return total


class LinearLR:
    """Scale the optimizer's base LR linearly from ``start_factor`` to ``end_factor``
    over ``total_iters`` calls to ``step()``, then hold it (torch.optim.lr_scheduler.LinearLR)."""

    def __init__(
        self,
        optimizer: Optimizer,
        total_iters: int,
        start_factor: float = 1.0,
        end_factor: float = 0.0,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.total_iters = total_iters
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.last_iter = 0
        optimizer.lr = self.base_lr * start_factor

    def step(self) -> None:
        self.last_iter += 1
        frac = min(self.last_iter, self.total_iters) / self.total_iters
        factor = self.start_factor + (self.end_factor - self.start_factor) * frac
        self.optimizer.lr = self.base_lr * factor
