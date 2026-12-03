"""The values a traced program creates, for tests that bound what a computation materialises."""

from __future__ import annotations


def intermediate_shapes(jaxpr: object) -> list[tuple[str, tuple[int, ...]]]:
    """The primitive and shape of every value an equation creates, in a jaxpr and its sub-jaxprs.

    Sub-jaxprs are those of control flow, ``jax.checkpoint``, custom-derivative rules and nested
    ``jit``: any equation parameter that is, or holds, a jaxpr.
    """
    found: list[tuple[str, tuple[int, ...]]] = []

    def walk(inner: object) -> None:
        for equation in getattr(inner, "eqns", ()):
            for variable in equation.outvars:
                found.append((str(equation.primitive), tuple(getattr(variable.aval, "shape", ()))))
            for parameter in equation.params.values():
                items = parameter if isinstance(parameter, (tuple, list)) else (parameter,)
                for item in items:
                    if hasattr(item, "jaxpr"):
                        walk(item.jaxpr)
                    elif hasattr(item, "eqns"):
                        walk(item)

    walk(jaxpr)
    return found
