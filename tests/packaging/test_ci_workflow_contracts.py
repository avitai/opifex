"""Contracts over the CI workflows.

Every job that collects the suite writes the generated fixture first; every workflow a push
triggers cancels the run it supersedes; the pull-request gate runs on ubuntu alone, and the
macOS unit lane lives in the nightly workflow under a runner cap, so one opifex push never
holds the organisation's macOS runners against the other repositories. A merge whose pull request
already passed over the same tree does not repeat the test and quality jobs: they consult
substrax's already-tested action, pinned by commit, which compares only on a push.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
ACTIONS = REPO_ROOT / ".github" / "actions"
PULL_REQUEST_GATE = "ci.yml"
NIGHTLY = "tests-extended.yml"
UPSTREAM_COMPAT = "upstream-compat.yml"
MACOS_RUNNER = "macos-15"
MACOS_RUNNER_CAP = 3
GATE_JOB = "already_tested"
GATE_CONDITION = f"needs.{GATE_JOB}.outputs.skip != 'true'"
GATE_ACTION = re.compile(r"^avitai/substrax/\.github/actions/already-tested@[0-9a-f]{40}$")
GATED_WORKFLOWS = ("ci.yml", "quality-checks.yml")
# A report job runs after its producer whatever that producer's result; it still stands down
# with the rest when the merge repeats the pull request.
GATED_CONDITIONS = (GATE_CONDITION, f"always() && {GATE_CONDITION}")


def _documents() -> dict[str, dict[str, Any]]:
    """Every workflow document, keyed by file name."""
    return {
        workflow.name: yaml.safe_load(workflow.read_text(encoding="utf-8"))
        for workflow in sorted(WORKFLOWS.glob("*.yml"))
    }


def _triggers(document: dict[str, Any]) -> dict[str, Any]:
    """The ``on`` mapping; PyYAML reads the bare key ``on`` as the boolean ``True``."""
    keys: dict[Any, Any] = document
    return keys.get("on") or keys.get(True) or {}


def _jobs() -> dict[str, dict[str, Any]]:
    """Every job of every workflow, keyed by ``<workflow file>:<job id>``."""
    jobs: dict[str, dict[str, Any]] = {}
    for name, document in _documents().items():
        for job_id, job in document.get("jobs", {}).items():
            jobs[f"{name}:{job_id}"] = job
    return jobs


def _runners(job: dict[str, Any]) -> list[str]:
    """The runner labels a job can land on: ``runs-on`` plus any matrix ``os`` values."""
    labels = [str(job.get("runs-on", ""))]
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    os_values = matrix.get("os", [])
    labels.extend(
        str(value) for value in (os_values if isinstance(os_values, list) else [os_values])
    )
    return labels


def _pytest_runs(job: dict[str, Any]) -> list[str]:
    return [run for run in _run_lines(job) if "pytest" in run]


def _run_lines(job: dict[str, Any]) -> list[str]:
    return [str(step.get("run", "")) for step in job.get("steps", [])]


def test_every_workflow_a_push_triggers_cancels_the_run_it_supersedes() -> None:
    """Two pushes in a row leave one run: the group is keyed on the ref, in-progress cancelled."""
    pushed = {name: doc for name, doc in _documents().items() if "push" in _triggers(doc)}
    assert pushed, "no workflow runs on push"
    for name, document in pushed.items():
        concurrency = document.get("concurrency")
        assert isinstance(concurrency, dict), f"{name} declares no concurrency group"
        assert "github.ref" in str(concurrency.get("group")), (
            f"{name}'s group is not keyed on the ref"
        )
        assert concurrency.get("cancel-in-progress") is True, f"{name} keeps superseded runs"


def test_the_pull_request_gate_runs_on_ubuntu_alone() -> None:
    """No job of the push and pull-request gate lands on a macOS runner."""
    gate = {name: job for name, job in _jobs().items() if name.startswith(f"{PULL_REQUEST_GATE}:")}
    assert gate, f"{PULL_REQUEST_GATE} declares no jobs"
    for name, job in gate.items():
        assert not any("macos" in label for label in _runners(job)), f"{name} lands on macOS"


def test_the_nightly_workflow_holds_the_macos_unit_lane_under_a_runner_cap() -> None:
    """The unit suite runs on macOS nightly, sharded, holding at most a few runners at once."""
    nightly = {name: job for name, job in _jobs().items() if name.startswith(f"{NIGHTLY}:")}
    macos = [job for job in nightly.values() if MACOS_RUNNER in _runners(job)]
    assert len(macos) == 1, f"{NIGHTLY} holds {len(macos)} macOS jobs, not one"
    (job,) = macos
    strategy = job.get("strategy") or {}
    assert strategy.get("max-parallel", 10**9) <= MACOS_RUNNER_CAP, (
        "the macOS lane has no runner cap"
    )
    assert "group" in (strategy.get("matrix") or {}), "the macOS lane is not sharded"
    runs = _pytest_runs(job)
    assert runs and all("not slow" in run for run in runs), (
        "the macOS lane does not run the unit suite"
    )


def _setup_uv_steps() -> list[tuple[str, dict[str, Any]]]:
    """Every ``astral-sh/setup-uv@*`` step across workflows and actions, keyed by location."""
    documents = [*sorted(WORKFLOWS.glob("*.yml")), *sorted(ACTIONS.glob("*/action.yml"))]
    steps: list[tuple[str, dict[str, Any]]] = []
    for path in documents:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        owners = {**document.get("jobs", {}), "runs": document.get("runs") or {}}
        for owner, body in owners.items():
            for step in body.get("steps", []):
                if str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                    steps.append((f"{path.relative_to(REPO_ROOT)}:{owner}", step))
    return steps


def test_every_uv_cache_is_pruned_before_it_is_saved() -> None:
    """A saved uv cache holds only what uv built, not every wheel it downloaded.

    setup-uv prunes only when asked (``prune-cache`` defaults to false from v9); unpruned, the
    caches of the heavy extras grow to gigabytes each and evict the repository's other caches.
    """
    steps = _setup_uv_steps()
    assert steps, "no setup-uv step found; the contract is reading the wrong files"
    unpruned = [
        location
        for location, step in steps
        if (step.get("with") or {}).get("enable-cache") is not False
        and (step.get("with") or {}).get("prune-cache") is not True
    ]
    assert unpruned == [], f"setup-uv steps saving an unpruned cache: {unpruned}"


def _workflow_jobs(name: str) -> dict[str, dict[str, Any]]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]


def _compare_step(name: str) -> dict[str, Any]:
    steps = _workflow_jobs(name)[GATE_JOB]["steps"]
    return next(step for step in steps if step.get("id") == "compare")


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_the_gate_compares_only_on_a_push(name: str) -> None:
    """A manual run re-measures on purpose; only a merge repeats a pull request."""
    gate = _workflow_jobs(name)[GATE_JOB]
    steps = [step for step in gate["steps"] if "already-tested" in str(step.get("uses", ""))]

    assert [step.get("if") for step in steps] == ["github.event_name == 'push'"]
    assert steps[0]["id"] in gate["outputs"]["skip"]


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_the_gate_is_the_shared_action_pinned_to_a_commit(name: str) -> None:
    """The compare is substrax's already-tested action, pinned by a full commit SHA.

    The action finds the pull request a push merged (squash or rebase) and skips only when that
    pull request tested this tree and every one of its checks succeeded; its rules are tested in
    substrax. A full commit SHA pins exactly the code that runs.
    """
    compare = _compare_step(name)

    assert GATE_ACTION.match(compare.get("uses", "")), compare.get("uses")
    assert "run" not in compare, "the gate runs the shared action, not an inline script"


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_every_job_that_repeats_the_pull_request_consults_the_gate(name: str) -> None:
    jobs = _workflow_jobs(name)
    ungated = sorted(
        job_id
        for job_id, job in jobs.items()
        if job_id != GATE_JOB
        and (job.get("if") not in GATED_CONDITIONS or GATE_JOB not in job.get("needs", []))
    )

    assert ungated == [], f"{name}: these repeat the pull request without the gate: {ungated}"


@pytest.mark.parametrize("name", GATED_WORKFLOWS)
def test_an_unanswered_gate_leaves_the_work_running(name: str) -> None:
    """An empty output (no compare, or a lookup that failed) reads as "test it"."""
    for job_id, job in _workflow_jobs(name).items():
        if job_id == GATE_JOB:
            continue
        text = yaml.safe_dump(job)
        assert "outputs.skip == " not in text, f"{job_id} tests the gate for equality"
        assert "outputs.skip != 'false'" not in text, f"{job_id} runs only on an explicit false"


SPLITS = re.compile(r"--splits[= ](\d+)")
SHARED_SEED = "--randomly-seed=${{ github.run_id }}"


def _sharded_runs() -> list[tuple[str, dict[str, Any], str, int]]:
    """Every pytest run that takes one group of a pytest-split collection: job, run, shards."""
    return [
        (name, job, run, int(splits.group(1)))
        for name, job in _jobs().items()
        for run in _pytest_runs(job)
        if (splits := SPLITS.search(run))
    ]


def test_the_workflows_shard_the_suite() -> None:
    """The control: the sharded runs below are found, in all workflows that shard."""
    assert sorted({name.split(":")[0] for name, _, _, _ in _sharded_runs()}) == [
        PULL_REQUEST_GATE,
        NIGHTLY,
        UPSTREAM_COMPAT,
    ]


@pytest.mark.parametrize(
    ("name", "job", "run", "splits"),
    _sharded_runs(),
    ids=[name for name, _, _, _ in _sharded_runs()],
)
def test_every_shard_of_a_run_takes_its_group_of_one_collection_in_one_order(
    name: str, job: dict[str, Any], run: str, splits: int
) -> None:
    """Each test runs in exactly one shard: one group per shard, one order for every shard.

    pytest-split sorts the collection by test name, and tests with the same name keep the order
    pytest-randomly gave them, so shards that each pick their own seed can each run one of them
    and leave another unrun. Every shard of a run takes the run's id as its seed.
    """
    assert job["strategy"]["matrix"]["group"] == list(range(1, splits + 1)), name
    assert "--group ${{ matrix.group }}" in run, name
    assert SHARED_SEED in run, name


PER_TEST_TIMEOUT = re.compile(r"--timeout[= ](\d+)")
MINIMUM_CI_TEST_TIMEOUT_SECONDS = 1800


def test_every_ci_pytest_run_overrides_the_default_per_test_timeout() -> None:
    """Every CI pytest invocation raises pyproject.toml's 300 s default to at least 1800 s."""
    pytest_jobs = {name: runs for name, job in _jobs().items() if (runs := _pytest_runs(job))}
    assert pytest_jobs, "no workflow runs pytest"
    missing_or_low: list[str] = []
    for name, runs in pytest_jobs.items():
        for run in runs:
            match = PER_TEST_TIMEOUT.search(run)
            if match is None or int(match.group(1)) < MINIMUM_CI_TEST_TIMEOUT_SECONDS:
                missing_or_low.append(name)
    assert missing_or_low == [], (
        f"CI pytest invocations missing --timeout>={MINIMUM_CI_TEST_TIMEOUT_SECONDS}: "
        f"{missing_or_low}"
    )


def test_extended_tests_syncs_benchmark_group_while_pr_gate_does_not() -> None:
    """``extended-tests`` selects ``benchmark`` marker tests and must sync ``--group benchmark``."""
    ext_job = _workflow_jobs(NIGHTLY)["extended-tests"]
    ext_syncs = [line for line in _run_lines(ext_job) if "uv sync" in line]
    assert ext_syncs and all("--group benchmark" in line for line in ext_syncs)

    pr_jobs = _workflow_jobs(PULL_REQUEST_GATE)
    for job_id, job in pr_jobs.items():
        for line in _run_lines(job):
            if "uv sync" in line:
                assert "--group benchmark" not in line, (
                    f"{PULL_REQUEST_GATE}:{job_id} syncs benchmark"
                )


def test_build_verification_locks_wheel_install_to_uv_lock_constraints() -> None:
    """PR build verification constrains wheel installs to uv.lock via -c, never --refresh."""
    job = _workflow_jobs("build-verification.yml")["build"]
    smoke = [run for run in _run_lines(job) if "dist/*.whl" in run]
    assert len(smoke) == 1, "build-verification.yml has no clean-environment wheel install step"
    step = smoke[0]
    assert "uv export" in step and "--frozen" in step, (
        "wheel verification must export locked constraints from uv.lock"
    )
    assert "uv pip install -c " in step, (
        "wheel verification must pass locked constraints via -c so missing metadata still fails"
    )
    assert "--refresh" not in step, (
        "PR build verification must not resolve unpinned PyPI releases; use upstream-compat.yml"
    )


def test_upstream_compat_is_scheduled_only_and_bypasses_cooldown() -> None:
    """The upstream canary never gates PRs/pushes and bypasses [tool.uv] exclude-newer."""
    document = _documents()[UPSTREAM_COMPAT]
    triggers = set(_triggers(document))
    assert triggers == {"schedule", "workflow_dispatch"}, triggers

    jobs = _workflow_jobs(UPSTREAM_COMPAT)
    assert {"fresh-pypi-install", "latest-jax-stack"} <= set(jobs)
    for job_id in ("fresh-pypi-install", "latest-jax-stack"):
        joined = "\n".join(_run_lines(jobs[job_id]))
        assert "--exclude-newer false" in joined, (
            f"{UPSTREAM_COMPAT}:{job_id} must pass --exclude-newer false"
        )


EXACT_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
FORBIDDEN_UV_VERSION = "0.14.0"
PUBLISH_WORKFLOW = WORKFLOWS / "publish.yml"
PUBLISH_ARTIFACT = "python-package-distributions"
PUBLISHERS = ("publish-testpypi", "publish-pypi")
PUBLISH_BUILDS = re.compile(
    r"\bpython -m build\b|\buv build\b|\bactions/setup-python@|\bactions/upload-artifact@"
)


def _load_publish_workflow() -> dict[str, Any]:
    """Load publish.yml with BaseLoader so ``on:`` stays a string."""
    return yaml.load(PUBLISH_WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506  # BaseLoader keeps `on:` a string


def _needs_set(job: dict[str, Any]) -> set[str]:
    raw_needs = job["needs"]
    return {raw_needs} if isinstance(raw_needs, str) else set(raw_needs)


def _builds(step: dict[str, Any]) -> bool:
    """Whether a step builds distributions; a comment line runs nothing."""
    commands = [
        line for line in str(step.get("run", "")).splitlines() if not line.lstrip().startswith("#")
    ]
    return bool(PUBLISH_BUILDS.search(" ".join([str(step.get("uses", "")), *commands])))


def test_every_setup_uv_step_pins_version() -> None:
    """Every setup-uv step pins an exact X.Y.Z version satisfying required-version and != 0.14.0."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = SpecifierSet(pyproject["tool"]["uv"]["required-version"])

    steps = _setup_uv_steps()
    assert steps, "no setup-uv step found; the contract is reading the wrong files"
    problems: list[str] = []
    for location, step in steps:
        pinned = (step.get("with") or {}).get("version")
        if pinned is None:
            problems.append(f"{location}: missing version pin")
            continue
        version_str = str(pinned)
        if not EXACT_SEMVER.fullmatch(version_str):
            problems.append(f"{location}: non-exact version {version_str!r}")
        elif version_str == FORBIDDEN_UV_VERSION:
            problems.append(f"{location}: pinned to forbidden uv {FORBIDDEN_UV_VERSION}")
        elif Version(version_str) not in required:
            problems.append(f"{location}: {version_str} outside {required}")

    assert problems == [], f"setup-uv version pin issues: {problems}"


@pytest.mark.parametrize(
    ("step", "builds"),
    [
        ({"run": "uv build\ntwine check dist/*"}, True),
        ({"run": "python -m build --sdist"}, True),
        ({"uses": "actions/upload-artifact@v7"}, True),
        ({"run": "  # python -m build comment\nls dist"}, False),
    ],
)
def test_a_build_step_is_told_from_a_comment_naming_one(
    step: dict[str, Any], *, builds: bool
) -> None:
    assert _builds(step) is builds


def test_the_publishing_workflow_builds_nothing_itself() -> None:
    """A release ships the distributions the shared gate built, not a second build of its own."""
    jobs = _load_publish_workflow()["jobs"]
    building = [
        f"{name}: {step.get('uses', step.get('run', ''))}"
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if _builds(step)
    ]

    assert building == []


@pytest.mark.parametrize("job", PUBLISHERS)
def test_each_index_receives_the_distributions_ci_built(job: str) -> None:
    """Each publish job downloads the checked distributions artifact from the shared gate."""
    spec = _load_publish_workflow()["jobs"][job]
    download = next(
        step
        for step in spec["steps"]
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )

    assert "verify-fresh-install" in _needs_set(spec)
    assert download["with"]["name"] == PUBLISH_ARTIFACT
    assert download["with"]["path"] == "dist/"


def test_every_release_checks_the_distributions_against_its_tag() -> None:
    """A release or PyPI run checks the version against the tag using substrax's shared action."""
    jobs = _load_publish_workflow()["jobs"]
    gate_sha = str(jobs["verify-fresh-install"]["uses"]).rsplit("@", maxsplit=1)[1]
    check = jobs["check-release"]
    steps = check["steps"]
    download = next(
        step for step in steps if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )
    verify = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("avitai/substrax/.github/actions/check-release@")
    )

    assert _needs_set(check) == {"verify-fresh-install"}
    assert check["if"] == (
        "github.event_name == 'release' || github.event.inputs.target == 'pypi' || "
        "github.event.inputs.target == 'github-release'"
    )
    assert download["with"] == {"name": PUBLISH_ARTIFACT, "path": "dist/"}
    assert verify["uses"] == f"avitai/substrax/.github/actions/check-release@{gate_sha}"
    assert verify["with"] == {
        "target": "${{ github.event.inputs.target }}",
        "version-tag": "${{ github.event.inputs.version_tag }}",
    }
    assert "run" not in verify


def test_publish_workflow_verifies_unlocked_fresh_wheel_install() -> None:
    """Publish must call substrax's shared python-gates build gate before upload."""
    jobs = _load_publish_workflow()["jobs"]
    verify = jobs["verify-fresh-install"]

    uses = str(verify.get("uses", ""))
    assert re.fullmatch(
        r"avitai/substrax/\.github/workflows/python-gates\.yml@[0-9a-f]{40}",
        uses,
    ), f"verify-fresh-install must call python-gates.yml pinned by full commit SHA, got {uses!r}"
    assert "steps" not in verify
    params = verify.get("with") or {}
    assert params.get("package") == "opifex"
    assert params.get("only-build") == "true"
    modules = str(params.get("import-modules", "")).split()
    assert "opifex" in modules
    assert "flax.nnx" in modules

    for downstream in ("check-release", "publish-testpypi", "publish-pypi"):
        assert "verify-fresh-install" in _needs_set(jobs[downstream]), downstream


def test_publish_pypi_waits_for_manual_release_creation() -> None:
    """PyPI publishing waits for the gate, tag check, and manual release creation."""
    publish_job = _load_publish_workflow()["jobs"]["publish-pypi"]
    condition = publish_job["if"]

    assert publish_job["needs"] == [
        "verify-fresh-install",
        "check-release",
        "create-github-release",
    ]
    assert "needs.build.result" not in condition
    assert "needs.verify-fresh-install.result == 'success'" in condition
    assert "needs.check-release.result == 'success'" in condition
    assert "needs.create-github-release.result == 'success'" in condition
    assert "needs.create-github-release.result == 'skipped'" in condition
