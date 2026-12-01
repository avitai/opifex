r"""How a solver's result is differentiated: the adjoint choices of diffrax and optimistix.

An adaptive solver runs a loop whose number of steps depends on the data, so how that loop is
differentiated is a choice, with a cost in memory and in which modes of differentiation work.
Each adjoint names one choice and runs the solver's loop through
:func:`substrax.control_flow.while_loop` with the matching ``kind``:

- :class:`RecursiveCheckpointAdjoint`: ``kind="checkpointed"``, reverse mode, with memory
  bounded by ``checkpoints`` (online treeverse checkpointing).
- :class:`DirectAdjoint`: ``kind="bounded"``, forward and reverse mode, through a tree of scans
  up to ``max_steps``.
- :class:`ForwardMode`: ``kind="lax"``, forward mode.
- :class:`ImplicitAdjoint`: ``kind="lax"``, forward and reverse mode through the solution, by the
  implicit function theorem.

The names, defaults and mapping to a loop are diffrax's (``diffrax/_adjoint.py``, v0.7.2:
``RecursiveCheckpointAdjoint`` 179-312, ``DirectAdjoint`` 332-405, ``ForwardMode`` 874-917) and
optimistix's (``optimistix/_adjoint.py``, v0.1.0: ``RecursiveCheckpointAdjoint`` 30-113,
``ImplicitAdjoint`` 116-133), so a user of either library meets the same choice here. An ODE
solve takes one of the first three; a minimiser or a least-squares solve takes
:class:`ImplicitAdjoint` or :class:`RecursiveCheckpointAdjoint`.
"""

import abc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from substrax import control_flow

from opifex.core.solver.implicit import dense_tangent_solve, TangentSolverFn


LoopKind = Literal["lax", "checkpointed", "bounded"]


class AbstractAdjoint(abc.ABC):
    """A way of differentiating a solver's data-dependent loop.

    Attributes:
        loop_kind: The :func:`substrax.control_flow.while_loop` ``kind`` the loop runs as.
    """

    __slots__ = ()

    loop_kind: ClassVar[LoopKind]

    def loop_checkpoints(self) -> int | None:
        """Return the number of checkpoints the loop keeps, or ``None`` for the loop's default."""
        return None

    def while_loop(
        self,
        cond_fun: Callable[[Any], Any],
        body_fun: Callable[[Any], Any],
        init_val: Any,
        *,
        max_steps: int,
        buffers: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Run ``body_fun`` while ``cond_fun`` holds, at most ``max_steps`` times.

        Args:
            cond_fun: Scalar boolean predicate of the carry.
            body_fun: One step of the loop, carry to carry.
            init_val: The initial carry.
            max_steps: Upper bound on the number of steps.
            buffers: Selector of the carry's write-once buffers, as in
                :func:`substrax.control_flow.while_loop`.

        Returns:
            The final carry.
        """
        return self._run(cond_fun, body_fun, init_val, max_steps, buffers, self.loop_checkpoints())

    def inner_while_loop(
        self,
        cond_fun: Callable[[Any], Any],
        body_fun: Callable[[Any], Any],
        init_val: Any,
        *,
        max_steps: int,
        buffers: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Run a loop nested inside one step of :meth:`while_loop`, such as saving outputs.

        It runs as the same ``kind`` with the loop's default checkpoints: a ``checkpoints``
        count budgets the outer loop's steps alone, as in diffrax's inner loop
        (``diffrax/_adjoint.py:294-296``, v0.7.2).

        Args:
            cond_fun: Scalar boolean predicate of the carry.
            body_fun: One step of the loop, carry to carry.
            init_val: The initial carry.
            max_steps: Upper bound on the number of steps.
            buffers: Selector of the carry's write-once buffers, as in
                :func:`substrax.control_flow.while_loop`.

        Returns:
            The final carry.
        """
        return self._run(cond_fun, body_fun, init_val, max_steps, buffers, None)

    def _run(
        self,
        cond_fun: Callable[[Any], Any],
        body_fun: Callable[[Any], Any],
        init_val: Any,
        max_steps: int,
        buffers: Callable[[Any], Any] | None,
        checkpoints: int | None,
    ) -> Any:
        """Run the loop as this adjoint's ``kind`` with ``checkpoints``."""
        return control_flow.while_loop(
            cond_fun,
            body_fun,
            init_val,
            max_steps=max_steps,
            buffers=buffers,
            kind=self.loop_kind,
            checkpoints=checkpoints,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RecursiveCheckpointAdjoint(AbstractAdjoint):
    """Differentiate the executed loop in reverse mode, keeping ``checkpoints`` carries.

    Reverse-mode memory is bounded by ``checkpoints``, and forward mode is refused. With
    ``checkpoints=None`` the loop derives a number from ``max_steps``.

    Attributes:
        checkpoints: Number of carries kept for the backward pass, or ``None``.
    """

    loop_kind: ClassVar[LoopKind] = "checkpointed"

    checkpoints: int | None = None

    def loop_checkpoints(self) -> int | None:
        """Return ``checkpoints``."""
        return self.checkpoints


@dataclass(frozen=True, slots=True, kw_only=True)
class DirectAdjoint(AbstractAdjoint):
    """Differentiate the executed loop in either mode, through a tree of scans up to ``max_steps``.

    Slower than :class:`RecursiveCheckpointAdjoint` in reverse mode; it is the choice where both
    modes are needed through one solve, such as a Hessian-vector product.
    """

    loop_kind: ClassVar[LoopKind] = "bounded"


@dataclass(frozen=True, slots=True, kw_only=True)
class ForwardMode(AbstractAdjoint):
    """Differentiate the executed loop in forward mode only, as :func:`jax.jvp` does."""

    loop_kind: ClassVar[LoopKind] = "lax"


@dataclass(frozen=True, slots=True, kw_only=True)
class ImplicitAdjoint(AbstractAdjoint):
    """Differentiate the solution by the implicit function theorem, never through the loop.

    The loop runs as :func:`jax.lax.while_loop`; the derivative of the solution solves one
    linear system with ``linear_solver`` at the solution.

    Attributes:
        linear_solver: Solver ``(lin_op, rhs) -> v`` for that linear system.
    """

    loop_kind: ClassVar[LoopKind] = "lax"

    linear_solver: TangentSolverFn = dense_tangent_solve


__all__ = [
    "AbstractAdjoint",
    "DirectAdjoint",
    "ForwardMode",
    "ImplicitAdjoint",
    "LoopKind",
    "RecursiveCheckpointAdjoint",
]
