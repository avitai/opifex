"""The adjoint choice: each name runs the loop that differentiates the way the name says.

The loop under test is ``x_{k+1} = a * x_k`` for ``n`` steps, a data-dependent count, so
``x_n = a**n * x0`` and ``dx_n/da = n * a**(n - 1) * x0``. With ``a = 1.5``, ``x0 = 2`` and
``n = 4`` every intermediate (1.5, 2.25, 3.375, 5.0625, 6.75, 10.125, 20.25, 27) is a dyadic
rational of fewer than 24 significant bits, so float32 forms each product exactly and the
expected values are compared with equality, not a tolerance.
"""

import jax
import jax.numpy as jnp
import pytest
from substrax import control_flow

from opifex.core.solver import (
    AbstractAdjoint,
    dense_tangent_solve,
    DirectAdjoint,
    ForwardMode,
    ImplicitAdjoint,
    RecursiveCheckpointAdjoint,
)


A = 1.5
X0 = 2.0
STEPS = 4


def _power(adjoint: AbstractAdjoint, a: jax.Array, steps: int = STEPS) -> jax.Array:
    """Return ``a**steps * X0`` by a loop whose stop is decided on the traced counter."""

    def cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
        return carry[1] < steps

    def body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return carry[0] * a, carry[1] + 1

    final, _ = adjoint.while_loop(cond, body, (jnp.float32(X0), jnp.int32(0)), max_steps=8)
    return final


ALL = [RecursiveCheckpointAdjoint(), RecursiveCheckpointAdjoint(checkpoints=2), DirectAdjoint(),
       ForwardMode(), ImplicitAdjoint()]  # fmt: skip
REVERSE = [RecursiveCheckpointAdjoint(), RecursiveCheckpointAdjoint(checkpoints=2), DirectAdjoint()]
FORWARD = [DirectAdjoint(), ForwardMode()]


class TestEachNameIsItsLoop:
    """The mapping is diffrax's and optimistix's, one loop kind per name."""

    @pytest.mark.parametrize(
        ("adjoint", "kind", "checkpoints"),
        [
            (RecursiveCheckpointAdjoint(), "checkpointed", None),
            (RecursiveCheckpointAdjoint(checkpoints=3), "checkpointed", 3),
            (DirectAdjoint(), "bounded", None),
            (ForwardMode(), "lax", None),
            (ImplicitAdjoint(), "lax", None),
        ],
    )
    def test_kind_and_checkpoints(
        self, adjoint: AbstractAdjoint, kind: str, checkpoints: int | None
    ) -> None:
        assert adjoint.loop_kind == kind
        assert adjoint.loop_checkpoints() == checkpoints

    @pytest.mark.parametrize(
        ("method", "expected"), [("while_loop", 2), ("inner_while_loop", None)]
    )
    def test_checkpoints_budget_the_outer_loop_alone(
        self, monkeypatch: pytest.MonkeyPatch, method: str, expected: int | None
    ) -> None:
        """As diffrax's inner loop (``diffrax/_adjoint.py:294-296``): same kind, default checkpoints."""
        seen: dict[str, object] = {}

        def record(*args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return args[2]

        monkeypatch.setattr(control_flow, "while_loop", record)
        adjoint = RecursiveCheckpointAdjoint(checkpoints=2)
        getattr(adjoint, method)(lambda c: c < 3, lambda c: c + 1, 0, max_steps=8)
        assert seen["kind"] == "checkpointed"
        assert seen["checkpoints"] == expected

    def test_the_implicit_adjoint_solves_densely_by_default(self) -> None:
        assert ImplicitAdjoint().linear_solver is dense_tangent_solve


class TestTheLoopRunsAndDifferentiates:
    """Every adjoint computes the same value; each differentiates in the modes it names."""

    @pytest.mark.parametrize("adjoint", ALL)
    def test_value_under_jit(self, adjoint: AbstractAdjoint) -> None:
        value = jax.jit(lambda a: _power(adjoint, a))(jnp.float32(A))
        assert float(value) == X0 * A**STEPS

    @pytest.mark.parametrize("adjoint", REVERSE)
    def test_reverse_mode_matches_the_closed_form(self, adjoint: AbstractAdjoint) -> None:
        grad = jax.jit(jax.grad(lambda a: _power(adjoint, a)))(jnp.float32(A))
        assert float(grad) == STEPS * A ** (STEPS - 1) * X0

    @pytest.mark.parametrize("adjoint", FORWARD)
    def test_forward_mode_matches_the_closed_form(self, adjoint: AbstractAdjoint) -> None:
        _, tangent = jax.jvp(lambda a: _power(adjoint, a), (jnp.float32(A),), (jnp.float32(1.0),))
        assert float(tangent) == STEPS * A ** (STEPS - 1) * X0

    @pytest.mark.parametrize("adjoint", REVERSE)
    def test_vmap_runs_each_lane_its_own_number_of_steps(self, adjoint: AbstractAdjoint) -> None:
        steps = jnp.array([1, 4], dtype=jnp.int32)

        def lane(n: jax.Array) -> jax.Array:
            def cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
                return carry[1] < n

            def body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                return carry[0] * A, carry[1] + 1

            final, _ = adjoint.while_loop(cond, body, (jnp.float32(X0), jnp.int32(0)), max_steps=8)
            return final

        values = jax.jit(jax.vmap(lane))(steps)
        assert [float(v) for v in values] == [X0 * A, X0 * A**4]

    def test_the_checkpointed_loop_refuses_forward_mode(self) -> None:
        with pytest.raises(TypeError, match="custom_vjp"):
            jax.jvp(
                lambda a: _power(RecursiveCheckpointAdjoint(), a),
                (jnp.float32(A),),
                (jnp.float32(1.0),),
            )

    def test_the_forward_loop_refuses_reverse_mode(self) -> None:
        with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
            jax.grad(lambda a: _power(ForwardMode(), a))(jnp.float32(A))


class TestTheChoiceIsStaticConfiguration:
    """An adjoint sits in a solver's static fields, so it hashes and is never traced."""

    @pytest.mark.parametrize(
        ("adjoint", "twin"),
        [
            (RecursiveCheckpointAdjoint(), RecursiveCheckpointAdjoint()),
            (RecursiveCheckpointAdjoint(checkpoints=2), RecursiveCheckpointAdjoint(checkpoints=2)),
            (DirectAdjoint(), DirectAdjoint()),
            (ForwardMode(), ForwardMode()),
            (ImplicitAdjoint(), ImplicitAdjoint()),
        ],
    )
    def test_equal_choices_hash_equal(
        self, adjoint: AbstractAdjoint, twin: AbstractAdjoint
    ) -> None:
        assert twin == adjoint
        assert hash(twin) == hash(adjoint)

    def test_different_checkpoints_are_different_choices(self) -> None:
        assert RecursiveCheckpointAdjoint(checkpoints=2) != RecursiveCheckpointAdjoint(
            checkpoints=3
        )

    def test_a_static_argument_compiles_once_per_choice(self) -> None:
        traces: list[str] = []

        def power(a: jax.Array, adjoint: AbstractAdjoint) -> jax.Array:
            traces.append(adjoint.loop_kind)
            return _power(adjoint, a)

        run = jax.jit(power, static_argnums=1)
        run(jnp.float32(A), RecursiveCheckpointAdjoint())
        run(jnp.float32(A), RecursiveCheckpointAdjoint())
        run(jnp.float32(A), DirectAdjoint())
        assert traces == ["checkpointed", "bounded"]

    def test_the_choice_cannot_be_changed(self) -> None:
        adjoint = RecursiveCheckpointAdjoint(checkpoints=2)
        with pytest.raises(AttributeError):
            adjoint.checkpoints = 3  # type: ignore[misc]
