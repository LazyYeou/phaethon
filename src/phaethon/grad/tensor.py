"""Tensor with reverse-mode automatic differentiation on top of NumPy."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array: TypeAlias = NDArray[Any]
# One gradient per parent; None means the parent needs none (skipped by backward).
Grads: TypeAlias = tuple[Array | None, ...]
Operand: TypeAlias = "Tensor | ArrayLike"
Axis: TypeAlias = int | tuple[int, ...] | None

_grad_enabled = True


@contextmanager
def no_grad() -> Iterator[None]:
    """Inside this block ops record no graph (inference, target networks)."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad: Array, shape: tuple[int, ...]) -> Array:
    """Sum ``grad`` back down to ``shape``, undoing NumPy broadcasting.

    grad: (*broadcast_shape,) gradient of a broadcast result.
    Returns: (*shape,) gradient for the operand that had ``shape``.
    """
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return np.asarray(grad)


class Tensor:
    """N-dimensional array that records operations for reverse-mode autodiff.

    data: (*shape,) floating array. Non-float input is cast to float32.
    grad: (*shape,) accumulated gradient, set on leaf tensors by ``backward``.
    """

    # Make ``ndarray <op> Tensor`` dispatch to Tensor's reflected operator.
    __array_ufunc__ = None

    def __init__(self, data: ArrayLike, requires_grad: bool = False) -> None:
        arr = np.asarray(data)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        self.data: Array = arr
        self.grad: Array | None = None
        self.requires_grad = requires_grad
        self._parents: tuple[Tensor, ...] = ()
        self._backward: Callable[[Array], Grads] | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.data.dtype

    def item(self) -> float:
        return float(self.data.item())

    def detach(self) -> Tensor:
        """A tensor sharing this data but cut from the graph."""
        return Tensor(self.data)

    def __repr__(self) -> str:
        suffix = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data!r}{suffix})"

    # ---- graph plumbing -------------------------------------------------

    def _lift(self, other: Operand) -> Tensor:
        """Wrap a constant as a Tensor with this tensor's dtype."""
        if isinstance(other, Tensor):
            return other
        return Tensor(np.asarray(other, dtype=self.data.dtype))

    def _result(
        self,
        data: Array,
        parents: tuple[Tensor, ...],
        backward: Callable[[Array], Grads],
    ) -> Tensor:
        """Create an op output; ``backward`` maps its grad to one grad per parent."""
        requires_grad = _grad_enabled and any(p.requires_grad for p in parents)
        out = Tensor(data, requires_grad=requires_grad)
        if out.requires_grad:
            out._parents = parents
            out._backward = backward
        return out

    def _topo_order(self) -> list[Tensor]:
        """Nodes reachable from ``self``, every node after all of its parents."""
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative DFS: deep graphs must not hit the recursion limit
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents if id(p) not in visited)
        return order

    def backward(self, grad: ArrayLike | None = None) -> None:
        """Backpropagate from this tensor and accumulate into leaf ``.grad``.

        grad: (*self.shape,) upstream gradient. Optional only for single-element tensors.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() on a tensor that does not require grad")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            seed = np.ones_like(self.data)
        else:
            seed = np.asarray(grad, dtype=self.data.dtype)
            if seed.shape != self.shape:
                raise ValueError(f"grad shape {seed.shape} != tensor shape {self.shape}")

        grads: dict[int, Array] = {id(self): seed}
        for node in reversed(self._topo_order()):
            g = grads.pop(id(node), None)
            if g is None:
                continue
            if node._backward is None:
                node.grad = np.array(g) if node.grad is None else node.grad + g
                continue
            for parent, pg in zip(node._parents, node._backward(g), strict=True):
                if parent.requires_grad and pg is not None:
                    key = id(parent)
                    grads[key] = grads[key] + pg if key in grads else pg

    # ---- arithmetic -----------------------------------------------------

    def __add__(self, other: Operand) -> Tensor:
        o = self._lift(other)
        a_shape, b_shape = self.shape, o.shape
        return self._result(
            self.data + o.data,
            (self, o),
            lambda g: (unbroadcast(g, a_shape), unbroadcast(g, b_shape)),
        )

    __radd__ = __add__

    def __neg__(self) -> Tensor:
        return self._result(-self.data, (self,), lambda g: (-g,))

    def __sub__(self, other: Operand) -> Tensor:
        return self + (-self._lift(other))

    def __rsub__(self, other: Operand) -> Tensor:
        return self._lift(other) - self

    def __mul__(self, other: Operand) -> Tensor:
        o = self._lift(other)
        a, b = self.data, o.data
        return self._result(
            a * b,
            (self, o),
            lambda g: (unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)),
        )

    __rmul__ = __mul__

    def __truediv__(self, other: Operand) -> Tensor:
        o = self._lift(other)
        a, b = self.data, o.data
        return self._result(
            a / b,
            (self, o),
            lambda g: (unbroadcast(g / b, a.shape), unbroadcast(-g * a / (b * b), b.shape)),
        )

    def __rtruediv__(self, other: Operand) -> Tensor:
        return self._lift(other) / self

    def __pow__(self, exponent: float) -> Tensor:
        """Elementwise power with a constant scalar exponent."""
        if not isinstance(exponent, int | float):
            raise TypeError("only constant scalar exponents are supported")
        a = self.data
        return self._result(a**exponent, (self,), lambda g: (g * exponent * a ** (exponent - 1),))

    def __matmul__(self, other: Operand) -> Tensor:
        """Matrix product of (..., n, k) @ (..., k, m) -> (..., n, m); batch dims broadcast."""
        o = self._lift(other)
        a, b = self.data, o.data
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("matmul needs operands with ndim >= 2")
        need_a, need_b = self.requires_grad, o.requires_grad  # skip unneeded products
        return self._result(
            a @ b,
            (self, o),
            lambda g: (
                unbroadcast(g @ np.swapaxes(b, -1, -2), a.shape) if need_a else None,
                unbroadcast(np.swapaxes(a, -1, -2) @ g, b.shape) if need_b else None,
            ),
        )

    def __rmatmul__(self, other: Operand) -> Tensor:
        return self._lift(other) @ self

    # ---- shape ----------------------------------------------------------

    def reshape(self, *shape: int) -> Tensor:
        """Reshape to ``shape``; one dimension may be -1."""
        old = self.shape
        return self._result(self.data.reshape(shape), (self,), lambda g: (g.reshape(old),))

    def transpose(self, *axes: int) -> Tensor:
        """Permute axes; reverses them when none are given."""
        perm = axes or tuple(reversed(range(self.ndim)))
        inverse = tuple(int(i) for i in np.argsort(perm))
        return self._result(self.data.transpose(perm), (self,), lambda g: (g.transpose(inverse),))

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __getitem__(self, index: Any) -> Tensor:
        """NumPy indexing: slices, ints, None, Ellipsis, bool masks and integer arrays
        (gather). Gradients of repeated integer indices accumulate."""
        a = self.data

        def backward(g: Array) -> Grads:
            full = np.zeros_like(a)
            np.add.at(full, index, g)
            return (full,)

        return self._result(np.asarray(a[index]), (self,), backward)

    # ---- elementwise ----------------------------------------------------

    def exp(self) -> Tensor:
        out = np.exp(self.data)
        return self._result(out, (self,), lambda g: (g * out,))

    def log(self) -> Tensor:
        a = self.data
        return self._result(np.log(a), (self,), lambda g: (g / a,))

    def sqrt(self) -> Tensor:
        out = np.sqrt(self.data)
        return self._result(out, (self,), lambda g: (g * 0.5 / out,))

    def tanh(self) -> Tensor:
        out = np.tanh(self.data)
        return self._result(out, (self,), lambda g: (g * (1.0 - out * out),))

    def relu(self) -> Tensor:
        mask = self.data > 0
        return self._result(self.data * mask, (self,), lambda g: (g * mask,))

    def sigmoid(self) -> Tensor:
        out = _sigmoid(self.data)
        return self._result(out, (self,), lambda g: (g * out * (1.0 - out),))

    def softplus(self) -> Tensor:
        """log(1 + exp(x)), computed without overflow."""
        a = self.data
        return self._result(np.logaddexp(0.0, a), (self,), lambda g: (g * _sigmoid(a),))

    def clip(self, low: float, high: float) -> Tensor:
        """Clamp to [low, high]; gradient passes only where low < x < high, as in torch.clamp."""
        a = self.data
        mask = (a > low) & (a < high)
        return self._result(np.clip(a, low, high), (self,), lambda g: (g * mask,))

    # ---- reductions -----------------------------------------------------

    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Sum over ``axis`` (all axes if None)."""
        axes = _normalize_axes(axis, self.ndim)
        shape = self.shape

        def backward(g: Array) -> Grads:
            if not keepdims:
                g = np.expand_dims(g, axes)
            return (np.broadcast_to(g, shape),)

        return self._result(np.sum(self.data, axis=axes, keepdims=keepdims), (self,), backward)

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Mean over ``axis`` (all axes if None)."""
        axes = _normalize_axes(axis, self.ndim)
        count = int(np.prod([self.shape[i] for i in axes]))
        return self.sum(axes, keepdims) / count

    def max(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Max over ``axis``. Tied maxima share the gradient equally, as in torch.amax."""
        axes = _normalize_axes(axis, self.ndim)
        out = np.max(self.data, axis=axes, keepdims=True)
        mask = self.data == out
        weight = (mask / mask.sum(axis=axes, keepdims=True)).astype(self.dtype)

        def backward(g: Array) -> Grads:
            if not keepdims:
                g = np.expand_dims(g, axes)
            return (g * weight,)

        data = out if keepdims else np.squeeze(out, axis=axes)
        return self._result(data, (self,), backward)


def _normalize_axes(axis: Axis, ndim: int) -> tuple[int, ...]:
    """Turn an axis argument into a tuple of non-negative axis indices."""
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else axis
    return tuple(a % ndim for a in axes)


def _sigmoid(x: Array) -> Array:
    """1 / (1 + exp(-x)) without overflow for large |x|."""
    return np.asarray(np.exp(-np.logaddexp(0.0, -x)))


def concat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join tensors along an existing axis. Each: same shape except along ``axis``."""
    if not tensors:
        raise ValueError("concat needs at least one tensor")
    sizes = [t.shape[axis] for t in tensors]
    splits = np.cumsum(sizes)[:-1]
    return tensors[0]._result(
        np.concatenate([t.data for t in tensors], axis=axis),
        tuple(tensors),
        lambda g: tuple(np.split(g, splits, axis=axis)),
    )


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join same-shape tensors along a new axis."""
    if not tensors:
        raise ValueError("stack needs at least one tensor")
    out = np.stack([t.data for t in tensors], axis=axis)
    new_axis = axis % out.ndim
    return tensors[0]._result(out, tuple(tensors), lambda g: tuple(np.moveaxis(g, new_axis, 0)))
