"""Execution, provenance and replay.

A run is a directory, not a side effect: configuration, specification, log,
results and a manifest that hashes all of them. A specification with several model
seeds is executed once per seed. ``replay`` verifies every hash of a manifest, then
re-executes it and compares the full metric table of every seed, which is the only
operational definition of "reproducible" used in this project.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapter import compile_spec, write_config
from .defaults import is_deterministic
from .spec import ExperimentSpec


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass
class RunOutcome:
    run_id: str
    run_dir: Path
    exit_code: int
    wall_seconds: float
    metrics: Dict[str, float]
    manifest: Dict[str, Any]
    log_path: Path

    @property
    def ok(self) -> bool:
        return (self.exit_code == 0 and bool(self.metrics)
                and self.manifest["seeds"] == self.manifest["seeds_planned"])


def parse_results_tsv(path: Path) -> Dict[str, float]:
    """Read a WarpRec ``Overall_Results`` table.

    The backend emits two shapes: a wide table for one model
    (``Cutoff | nDCG | Recall | ...``) and a long table for several models
    (``Model | Top@k | nDCG | ...``). Both are normalised to
    ``"<model>/<metric>@<cutoff>"`` and ``"<metric>@<cutoff>"`` respectively.
    """

    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return {}
    header = [cell.strip() for cell in lines[0].split("\t")]
    long_format = header[:1] == ["Model"]
    metrics: Dict[str, float] = {}
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.split("\t")]
        if len(cells) != len(header):
            continue
        if long_format:
            model, cutoff = cells[0], cells[1].replace("Top@", "")
            for name, value in zip(header[2:], cells[2:]):
                try:
                    metrics[f"{model}/{name}@{cutoff}"] = float(value)
                except ValueError:
                    continue
        else:
            cutoff = cells[0].replace("Top@", "")
            for name, value in zip(header[1:], cells[1:]):
                try:
                    metrics[f"{name}@{cutoff}"] = float(value)
                except ValueError:
                    continue
    return metrics


def _latest_results(root: Path) -> Optional[Path]:
    candidates = sorted(root.rglob("Overall_Results_*.tsv"), key=lambda item: item.stat().st_mtime)
    return candidates[-1] if candidates else None


def ensure_backend_ready(env_root: Path, timeout: int = 60) -> Dict[str, Any]:
    """Start a local Ray head node if none is running (the backend needs one)."""

    status = {"ray_started": False, "detail": ""}
    ray_bin = env_root / "bin" / "ray"
    if not ray_bin.exists():
        status["detail"] = "ray executable not found in the harness environment"
        return status
    probe = subprocess.run([str(ray_bin), "status"], capture_output=True, text=True, timeout=timeout)
    if probe.returncode == 0:
        status["detail"] = "ray cluster already running"
        return status
    start = subprocess.run(
        [str(ray_bin), "start", "--head", "--include-dashboard=false", "--disable-usage-stats"],
        capture_output=True, text=True, timeout=timeout,
    )
    output = (start.stdout or "") + (start.stderr or "")
    status["ray_started"] = start.returncode == 0
    status["detail"] = " | ".join(line.strip() for line in output.strip().splitlines()[-3:] if line.strip())
    if not status["ray_started"]:
        # A previous cluster started from another shell makes "ray start" fail
        # while the cluster is in fact reachable; the backend would then work.
        second_probe = subprocess.run([str(ray_bin), "status"], capture_output=True, text=True, timeout=timeout)
        status["ray_started"] = second_probe.returncode == 0
        status["detail"] += f" | second probe exit={second_probe.returncode}"
    return status


def plan_seeds(spec: ExperimentSpec) -> List[Dict[str, Any]]:
    """Which models run under which model seed.

    Stochastic models run once per declared seed. A deterministic model gives the same
    table under every seed, so it runs once, under the first one.
    """

    plan: List[Dict[str, Any]] = []
    for position, seed in enumerate(spec.seeds):
        models = [model for model in spec.models if position == 0 or not is_deterministic(model.name)]
        if models:
            plan.append({"seed": seed, "models": models})
    return plan


def aggregate(per_seed: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
    """Mean, standard deviation and number of seeds of every metric."""

    values: Dict[str, List[float]] = {}
    for metrics in per_seed.values():
        for key, value in metrics.items():
            values.setdefault(key, []).append(value)
    return {
        key: {"mean": statistics.fmean(items), "sd": statistics.stdev(items) if len(items) > 1 else None,
              "n_seeds": len(items)}
        for key, items in sorted(values.items())
    }


def portable_config_sha256(config: Dict[str, Any], project_root: Path, run_dir: Path) -> str:
    """Hash of a compiled configuration with machine- and run-specific paths removed."""

    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    for path, label in ((str(run_dir), "<run>"), (str(run_dir.relative_to(project_root)), "<run>"),
                        (str(project_root), "<project>")):
        text = text.replace(path, label)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compile_for_seed(spec: ExperimentSpec, step: Dict[str, Any], run_dir: Path, project_root: Path, backend: str):
    out_dir = run_dir / f"seed-{step['seed']}" / "out"
    return compile_spec(
        spec.model_copy(update={"models": step["models"]}), str(out_dir.relative_to(project_root)),
        backend=backend, project_root=project_root, seed=step["seed"],
    )


def execute(
    spec: ExperimentSpec,
    project_root: Path,
    env_root: Path,
    run_id: Optional[str] = None,
    backend: str = "polars",
    timeout_grace: int = 120,
) -> RunOutcome:
    """Compile, run and record one specification: one backend run per model seed.

    The manifest lists only what was executed. The wall-clock budget covers all seeds.
    """

    run_id = run_id or f"{spec.id}-{_utc_stamp()}"
    run_dir = project_root / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    plan = plan_seeds(spec)
    compiled = []
    for step in plan:
        compilation = _compile_for_seed(spec, step, run_dir, project_root, backend)
        if not compilation.ok:
            raise ValueError(f"compilation failed: {compilation.validation_error}")
        compiled.append(compilation)

    run_dir.mkdir(parents=True)
    spec_path = run_dir / "spec.json"
    spec_path.write_text(json.dumps(spec.to_canonical_dict(), indent=2, sort_keys=True), encoding="utf-8")
    ensure_backend_ready(env_root)
    env = dict(os.environ)
    env["PATH"] = f"{env_root / 'bin'}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{project_root / 'vendor' / 'warprec'}:{env.get('PYTHONPATH', '')}"

    started = time.time()
    records: List[Dict[str, Any]] = []
    per_seed: Dict[str, Dict[str, float]] = {}
    exit_code = 0
    for step, compilation in zip(plan, compiled):
        remaining = spec.budget.max_wall_seconds + timeout_grace - (time.time() - started)
        if remaining <= 0:
            exit_code = 124
            break
        seed_dir = run_dir / f"seed-{step['seed']}"
        seed_dir.mkdir()
        config_path = write_config(compilation.config, seed_dir)
        log_path = seed_dir / "execution.log"
        argv = [str(env_root / "bin" / "warprec"), "-c", str(config_path.relative_to(project_root)), "-p", "train"]
        seed_started = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("# " + " ".join(argv) + "\n")
            log.flush()
            try:
                code = subprocess.run(
                    argv, cwd=str(project_root), env=env, stdout=log, stderr=subprocess.STDOUT, timeout=remaining,
                ).returncode
            except subprocess.TimeoutExpired:
                code = 124
                log.write("\n# harness: budget exhausted, process terminated\n")
        results_path = _latest_results(seed_dir / "out")
        metrics = parse_results_tsv(results_path) if results_path else {}
        if results_path:
            shutil.copy2(results_path, seed_dir / "results.tsv")
        if metrics:
            per_seed[str(step["seed"])] = metrics
        records.append({
            "seed": step["seed"],
            "models": [model.name for model in step["models"]],
            "argv": argv,
            "exit_code": code,
            "wall_seconds": round(time.time() - seed_started, 2),
            "config": str(config_path.relative_to(run_dir)),
            "config_sha256": sha256_file(config_path),
            "config_portable_sha256": portable_config_sha256(compilation.config, project_root, run_dir),
            "log": str(log_path.relative_to(run_dir)),
            "log_sha256": sha256_file(log_path),
            "results": str((seed_dir / "results.tsv").relative_to(run_dir)) if results_path else None,
            "results_sha256": sha256_file(seed_dir / "results.tsv") if results_path else None,
            "metrics": metrics,
        })
        if code != 0:
            exit_code = code
            break
    wall_seconds = time.time() - started

    summary = aggregate(per_seed)
    metrics = {key: value["mean"] for key, value in summary.items()}
    dataset_path = project_root / spec.dataset.path
    manifest: Dict[str, Any] = {
        "schema_version": "2.0",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_digest": spec.digest(),
        "spec_file": spec_path.name,
        "config_sha256": records[0]["config_sha256"] if records else None,
        "dataset": {
            "name": spec.dataset.name,
            "path": spec.dataset.path,
            "license": spec.dataset.license,
            "sha256": sha256_file(dataset_path) if dataset_path.exists() else None,
        },
        "seeds": [record["seed"] for record in records if record["exit_code"] == 0],
        "seeds_declared": list(spec.seeds),
        "seeds_planned": [step["seed"] for step in plan],
        "split_seed": spec.split.seed,
        "evaluation_seed": spec.evaluation.seed,
        "budget": spec.budget.model_dump(),
        "backend": _backend_identity(),
        "backend_frame": backend,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "exit_code": exit_code,
        "wall_seconds": round(wall_seconds, 2),
        "runs": records,
        "results_sha256": records[0]["results_sha256"] if records else None,
        "metrics": metrics,
        "metrics_summary": summary,
        "backend_validated": all(item.backend_validated for item in compiled),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return RunOutcome(run_id=run_id, run_dir=run_dir, exit_code=exit_code, wall_seconds=wall_seconds,
                      metrics=metrics, manifest=manifest, log_path=run_dir)


def _backend_identity() -> Dict[str, str]:
    identity = {"name": "warprec", "version": "unknown"}
    try:
        from importlib.metadata import version

        identity["version"] = version("warprec")
    except Exception:
        pass
    return identity


def verify_manifest(manifest_path: Path, project_root: Path) -> Dict[str, Any]:
    """Check the hashes, seeds, backend version and metrics of a manifest without running anything.

    Not checked: interpreter version, platform, times and dates, which describe the recording machine.
    """

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_dir = manifest_path.parent
    if manifest.get("schema_version") != "2.0":
        return {"ok": False, "spec": None, "failed": [{"check": "schema_version", "expected": "2.0",
                                                      "actual": manifest.get("schema_version")}]}
    failed: List[Dict[str, Any]] = []

    def check(name: str, expected: Any, actual: Any) -> None:
        if expected != actual:
            failed.append({"check": name, "expected": expected, "actual": actual})

    spec = ExperimentSpec.model_validate(json.loads((run_dir / manifest["spec_file"]).read_text(encoding="utf-8")))
    check("spec_digest", manifest["spec_digest"], spec.digest())
    dataset_path = project_root / spec.dataset.path
    check("dataset.sha256", manifest["dataset"]["sha256"], sha256_file(dataset_path) if dataset_path.exists() else None)
    check("backend", manifest["backend"], _backend_identity())
    check("split_seed", manifest["split_seed"], spec.split.seed)
    check("evaluation_seed", manifest["evaluation_seed"], spec.evaluation.seed)

    plan = plan_seeds(spec)
    records = manifest["runs"]
    check("seeds", manifest["seeds"], [record["seed"] for record in records if record["exit_code"] == 0])
    check("seeds executed", [step["seed"] for step in plan], manifest["seeds"])
    steps = {step["seed"]: step for step in plan}
    per_seed: Dict[str, Dict[str, float]] = {}
    for record in records:
        label = f"seed {record['seed']}"
        config_path = run_dir / record["config"]
        check(f"{label}: config file", record["config_sha256"],
              sha256_file(config_path) if config_path.exists() else None)
        log_path = run_dir / record["log"]
        check(f"{label}: log file", record["log_sha256"], sha256_file(log_path) if log_path.exists() else None)
        if record["seed"] in steps:
            compilation = _compile_for_seed(spec, steps[record["seed"]], run_dir, project_root, manifest["backend_frame"])
            check(f"{label}: recompiled config", record["config_portable_sha256"],
                  portable_config_sha256(compilation.config, project_root, run_dir) if compilation.ok else None)
        results_path = run_dir / record["results"] if record["results"] else None
        found = results_path is not None and results_path.exists()
        check(f"{label}: results file", record["results_sha256"], sha256_file(results_path) if found else None)
        if found:
            parsed = parse_results_tsv(results_path)
            check(f"{label}: metrics", record["metrics"], parsed)
            per_seed[str(record["seed"])] = parsed
    summary = aggregate(per_seed)
    check("metrics_summary", manifest["metrics_summary"], summary)
    check("metrics", manifest["metrics"], {key: value["mean"] for key, value in summary.items()})
    return {"ok": not failed, "spec": spec, "failed": failed}


def replay(manifest_path: Path, project_root: Path, env_root: Path) -> Dict[str, Any]:
    """Verify a manifest, re-execute it and compare every metric of every seed.

    ``identical`` requires that every recorded hash, seed and backend version still holds,
    that the same set of metrics is produced under the same seeds, and that no value moved.
    """

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = verify_manifest(manifest_path, project_root)
    base = {"n_shared_metrics": 0, "max_abs_delta": None, "deltas": {}, "replay_run": None,
            "failed_checks": verified["failed"], "original": manifest.get("metrics", {}), "replay": {}}
    if not verified["ok"]:
        return {**base, "status": "manifest-mismatch"}

    replay_id, attempt = f"{manifest['run_id']}-replay", 1
    while (project_root / "runs" / replay_id).exists():
        attempt += 1
        replay_id = f"{manifest['run_id']}-replay{attempt}"
    outcome = execute(verified["spec"], project_root, env_root, run_id=replay_id, backend=manifest["backend_frame"])

    def flat(payload: Dict[str, Any]) -> Dict[str, float]:
        return {f"seed {record['seed']}: {key}": value
                for record in payload["runs"] for key, value in record["metrics"].items()}

    original, repeated = flat(manifest), flat(outcome.manifest)
    missing = sorted(set(original) ^ set(repeated))
    shared = sorted(set(original) & set(repeated))
    deltas = {key: round(repeated[key] - original[key], 12) for key in shared}
    moved = [key for key, value in deltas.items() if abs(value) > 1e-9]
    if not original or not repeated:
        status = "no-metrics"
    else:
        status = "identical" if not missing and not moved and outcome.manifest["seeds"] == manifest["seeds"] else "mismatch"
    return {**base, "status": status, "n_shared_metrics": len(shared),
            "max_abs_delta": max((abs(value) for value in deltas.values()), default=None),
            "deltas": deltas, "metrics_only_on_one_side": missing,
            "replay_run": outcome.run_id, "replay": outcome.metrics}


def list_manifests(project_root: Path) -> List[Path]:
    return sorted((project_root / "runs").glob("*/manifest.json"))
