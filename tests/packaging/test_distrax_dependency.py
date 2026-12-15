"""The base install declares every package the variational layers import.

``opifex.neural.bayesian`` imports ``distrax`` at module level, so ``distrax`` is a base
requirement. Neither ``distrax`` nor TensorFlow Probability's JAX substrate needs ``tf-keras``
or TensorFlow at run time, so no extra of this package asks for ``tf-keras``.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

_BLOCKED_IMPORT_PROGRAM = """
import importlib.abc
import sys


class TensorFlowBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.partition(".")[0] in {"tf_keras", "tensorflow", "keras"}:
            raise ModuleNotFoundError(name, name=name)
        return None


sys.meta_path.insert(0, TensorFlowBlocker())
from flax import nnx

from opifex.neural.bayesian import MeanFieldGaussian

posterior = MeanFieldGaussian(num_params=3, rngs=nnx.Rngs(0))
print(float(posterior.log_prob(posterior.sample(2, rngs=nnx.Rngs(1))).sum()))
assert "distrax" in sys.modules
assert "tensorflow" not in sys.modules
"""


def _project() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def _named(requirements: list[str], name: str) -> list[Requirement]:
    return [parsed for parsed in map(Requirement, requirements) if parsed.name == name]


def test_distrax_is_a_base_requirement_that_supports_the_required_jax() -> None:
    """distrax 0.1.8 calls ``jax.core.valid_jaxtype``, which the required jax has removed."""
    (distrax,) = _named(_project()["dependencies"], "distrax")

    assert distrax.marker is None
    assert Version("0.1.9") in distrax.specifier
    assert Version("0.1.8") not in distrax.specifier


def test_no_extra_declares_distrax_or_tf_keras() -> None:
    """The base requirement is the only declaration, and nothing imports tf-keras."""
    extras = _project()["optional-dependencies"]

    offenders = {
        extra: [str(found) for name in ("distrax", "tf-keras") for found in _named(listed, name)]
        for extra, listed in extras.items()
    }

    assert {extra: found for extra, found in offenders.items() if found} == {}


def test_variational_layers_run_without_tensorflow() -> None:
    """Importing the package and scoring a sample loads distrax and never TensorFlow."""
    completed = subprocess.run(
        [sys.executable, "-c", _BLOCKED_IMPORT_PROGRAM],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
