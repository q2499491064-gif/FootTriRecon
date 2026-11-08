"""Fail-closed orchestration for frozen Phase 5 real A4 validation.

This module is validation infrastructure.  It may call existing Phase 0-5
public APIs and CLIs, inspect their results, persist evidence, and stop.  It
must not tune, substitute, correct, retry, or approve a human gate.
"""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


from dataclasses import dataclass, field
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PHASE5_BASE_COMMIT = "f9ee56e6e21c3c8bc505c4939b6db7e9a18942ce"
PROTECTED_CORE_PATHS = (
    "calibration",
    "scale",
    "reconstruction",
    "third_party/FOCUS",
    "third_party/FIND",
)
AUTOMATED_STAGES = tuple(f"S{index}" for index in range(13))
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
REAL_CAPTURE_ATTESTATION = {
    "input_type": "REAL_PHONE_A4",
    "same_real_foot": True,
    "same_physical_a4_sheet": True,
    "original_phone_files": True,
    "synthetic_or_foot3d": False,
    "image_editing_after_capture": False,
    "view_count": 3,
}


class HardFailure(RuntimeError):
    """One terminal validation failure; callers must not continue the run."""

    def __init__(self, stage: str, code: str, evidence: Mapping[str, Any] | None = None):
        super().__init__(f"{stage}: {code}")
        self.stage = stage
        self.code = code
        self.evidence = dict(evidence or {})


class NotRun(HardFailure):
    """A real run was not started because genuine inputs are unavailable."""


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token}")


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key}")
        result[key] = value
    return result


def read_strict_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_strict_json(path: Path, value: Mapping[str, Any]) -> Path:
    destination = Path(path)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False, newline="\n"
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    temporary.replace(destination)
    return destination


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> tuple[str, int, int]:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    for file_path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.relative_to(root).as_posix()):
        relative = file_path.relative_to(root).as_posix()
        size = file_path.stat().st_size
        file_digest = sha256_file(file_path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
        count += 1
        total_bytes += size
    return digest.hexdigest(), count, total_bytes


def _asset_digest(path: Path) -> tuple[str, str, int, int]:
    candidate = Path(path)
    if candidate.is_file():
        return sha256_file(candidate), "file", 1, candidate.stat().st_size
    if candidate.is_dir():
        digest, count, total_bytes = sha256_tree(candidate)
        return digest, "directory_tree", count, total_bytes
    raise FileNotFoundError(candidate)


def audit_runtime_assets(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for raw in records:
        name = str(raw["name"])
        source = Path(os.path.abspath(Path(raw["source"])))
        validation = Path(os.path.abspath(Path(raw["validation"])))
        try:
            source_hash, source_kind, source_count, source_bytes = _asset_digest(source)
            validation_hash, validation_kind, validation_count, validation_bytes = _asset_digest(validation)
        except FileNotFoundError as error:
            raise HardFailure(
                "S0", "RUNTIME_ASSET_MISSING", {"name": name, "missing_path": str(error.filename or error)}
            ) from error
        record = {
            "name": name,
            "source_path": str(source),
            "validation_path": str(validation),
            "kind": source_kind,
            "source_sha256": source_hash,
            "validation_sha256": validation_hash,
            "source_file_count": source_count,
            "validation_file_count": validation_count,
            "source_bytes": source_bytes,
            "validation_bytes": validation_bytes,
            "status": "PASS",
        }
        if (
            source_kind != validation_kind
            or source_hash != validation_hash
            or source_count != validation_count
            or source_bytes != validation_bytes
        ):
            record["status"] = "FAIL"
            raise HardFailure("S0", "RUNTIME_ASSET_HASH_MISMATCH", record)
        evidence.append(record)
    return evidence


def resolve_runtime_asset_records(
    config: Mapping[str, Any], source_workspace: Path, validation_workspace: Path
) -> list[dict[str, Any]]:
    source_root = Path(source_workspace).resolve()
    validation_root = Path(validation_workspace).resolve()
    records: list[dict[str, Any]] = []
    for item in config.get("runtime_assets", []):
        relative = Path(str(item["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise HardFailure("S0", "RUNTIME_ASSET_PATH_ESCAPE", {"relative_path": str(relative)})
        records.append(
            {
                "name": str(item["name"]),
                "source": source_root / relative,
                "validation": validation_root / relative,
            }
        )
    return records


@dataclass(frozen=True)
class FrozenConfig:
    source_path: Path
    frozen_path: Path
    sha256: str

    def verify(self) -> None:
        observed: dict[str, str | None] = {}
        for name, path in (("source", self.source_path), ("frozen", self.frozen_path)):
            observed[name] = sha256_file(path) if path.is_file() else None
        if observed["source"] != self.sha256 or observed["frozen"] != self.sha256:
            raise HardFailure(
                "S0",
                "FROZEN_CONFIG_CHANGED",
                {"expected_sha256": self.sha256, "observed": observed},
            )


def freeze_config(config_path: Path, run_dir: Path) -> FrozenConfig:
    source = Path(config_path).resolve()
    read_strict_json(source)
    digest = sha256_file(source)
    frozen = Path(run_dir).resolve() / "frozen_config.json"
    if frozen.exists():
        raise HardFailure("S0", "FROZEN_CONFIG_ALREADY_EXISTS", {"path": str(frozen)})
    shutil.copyfile(source, frozen)
    guard = FrozenConfig(source, frozen, digest)
    guard.verify()
    return guard


def load_validation_config(path: Path) -> dict[str, Any]:
    try:
        config = read_strict_json(path)
        required = {
            "schema_version",
            "phase5_base_commit",
            "input_type",
            "stage_order",
            "retry_policy",
            "a4_detector",
            "rectification",
            "camera_recovery",
            "focus_preprocessing",
            "metric_scale_source",
            "human_gate_initial",
            "main_python",
            "focus",
            "runtime_assets",
        }
        if set(config) != required:
            raise ValueError("top-level fields differ from the frozen contract")
        exact = {
            "schema_version": "real-a4-smoke-config-1",
            "phase5_base_commit": PHASE5_BASE_COMMIT,
            "input_type": "REAL_PHONE_A4",
            "stage_order": list(AUTOMATED_STAGES),
            "retry_policy": "NONE",
            "a4_detector": "PUBLIC_API_DEFAULTS",
            "rectification": "PUBLIC_API_DEFAULTS",
            "camera_recovery": "PUBLIC_API_DEFAULTS",
            "focus_preprocessing": "OFFICIAL_UNMODIFIED",
            "metric_scale_source": "A4_METRIC_CAMERA",
            "human_gate_initial": "PENDING",
        }
        for key, expected in exact.items():
            if config.get(key) != expected:
                raise ValueError(f"{key} must equal {expected!r}")
        focus = config["focus"]
        if not isinstance(focus, dict) or set(focus) != {
            "batch_size",
            "expected_side",
            "find",
            "find_checkpoint",
            "find_revision",
            "find_root",
            "focus_python",
            "focus_revision",
            "focus_root",
            "max_abs_coordinate",
            "timeout_seconds",
            "toc_checkpoint",
        }:
            raise ValueError("focus runtime fields differ from the frozen contract")
        if (
            type(focus["batch_size"]) is not int
            or focus["batch_size"] != 1
            or type(focus["timeout_seconds"]) is not int
            or focus["timeout_seconds"] != 3600
            or focus["expected_side"] is not None
            or type(focus["max_abs_coordinate"]) is not float
            or focus["max_abs_coordinate"] != 10.0
        ):
            raise ValueError("FOCUS execution must use the frozen one-pass contract")
        expected_find = {
            "device": "cuda",
            "fitting_iterations": 1,
            "latent_learning_rate": 0.002,
            "registration_learning_rate": 0.001,
            "sample_count": 4,
            "seed": 20260907,
        }
        if (
            not isinstance(focus["find"], dict)
            or set(focus["find"]) != set(expected_find)
            or any(
                type(focus["find"].get(key)) is not type(expected)
                or focus["find"].get(key) != expected
                for key, expected in expected_find.items()
            )
        ):
            raise ValueError("FIND settings must match the frozen Phase 3 integration contract")
        if not isinstance(config["runtime_assets"], list) or not config["runtime_assets"]:
            raise ValueError("runtime_assets must be a non-empty list")
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise HardFailure("S0", "INVALID_FROZEN_VALIDATION_CONFIG", {"message": str(error)}) from error
    return config


def create_run_directory(output_root: Path, run_id: str) -> Path:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise HardFailure("S0", "INVALID_RUN_ID", {"run_id": run_id})
    root = Path(output_root).resolve()
    run_dir = root / run_id
    if run_dir.exists():
        raise HardFailure("S0", "RUN_ID_ALREADY_EXISTS", {"run_id": run_id, "path": str(run_dir)})
    root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    return run_dir


def _git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments], cwd=repo, check=check, capture_output=True, text=True
    )


def audit_core_integrity(repo: Path, baseline_commit: str = PHASE5_BASE_COMMIT) -> dict[str, Any]:
    root = Path(repo).resolve()
    _git(root, "cat-file", "-e", f"{baseline_commit}^{{commit}}")
    committed = _git(
        root, "diff", "--name-only", baseline_commit, "--", *PROTECTED_CORE_PATHS
    ).stdout.splitlines()
    working = _git(
        root, "status", "--porcelain", "--untracked-files=all", "--", *PROTECTED_CORE_PATHS
    ).stdout.splitlines()
    working_paths = [line[3:].strip().replace("\\", "/") for line in working if len(line) >= 4]
    changed_paths = sorted(set(path.strip().replace("\\", "/") for path in committed + working_paths if path.strip()))
    changed = bool(changed_paths)
    return {
        "phase5_base_commit": baseline_commit,
        "core_implementation_changed": changed,
        "validation_invalidated": changed,
        "changed_paths": changed_paths,
        "protected_paths": list(PROTECTED_CORE_PATHS),
    }


def audit_workspace_isolation(repo: Path, source_workspace: Path) -> dict[str, Any]:
    root = Path(repo).resolve()
    source = Path(source_workspace).resolve()
    branch = _git(root, "branch", "--show-current").stdout.strip()

    def git_path(argument: str) -> Path:
        raw = Path(_git(root, "rev-parse", argument).stdout.strip())
        return (raw if raw.is_absolute() else root / raw).resolve()

    git_dir = git_path("--git-dir")
    common_dir = git_path("--git-common-dir")
    evidence = {
        "status": "PASS",
        "source_workspace": str(source),
        "validation_workspace": str(root),
        "workspaces_distinct": source != root,
        "validation_branch": branch,
        "validation_branch_named": branch.startswith("validation/"),
        "git_dir": str(git_dir),
        "git_common_dir": str(common_dir),
        "is_linked_worktree": os.path.normcase(str(git_dir)) != os.path.normcase(str(common_dir)),
    }
    if not (
        evidence["workspaces_distinct"]
        and evidence["validation_branch_named"]
        and evidence["is_linked_worktree"]
    ):
        evidence["status"] = "FAIL"
    return evidence


@dataclass
class RunContext:
    run_dir: Path
    config_guard: FrozenConfig
    values: dict[str, Any] = field(default_factory=dict)


StageHandler = Callable[[RunContext], Mapping[str, Any]]


def _failure_category(stage: str, code: str) -> str:
    if code in {"INVALID_EXPOSURE", "LOW_RESOLUTION", "VIEW_MISMATCH", "VIEW_UNCERTAIN", "A4_OCCLUDED", "A4_NOT_FOUND"}:
        return "DATA_QUALITY"
    if code.startswith("COLMAP_"):
        return "COLMAP"
    if code in {"FOCUS_PREDICTION_FAILED", "FOCUS_PREDICTION_INCOMPLETE", "FOCUS_INPUT_IDENTITY_MISMATCH", "PREDICTION_CAMERA_IMAGE_MISMATCH"}:
        return "FOCUS_INPUT"
    if code in {"UNSUPPORTED_CAMERA_MODEL", "CAMERA_MODEL_UNSUPPORTED", "REAL_PHONE_OUTSIDE_SUPPORTED_CAMERA_CONTRACT", "HIGH_REPROJECTION_ERROR"}:
        return "CAMERA_CONTRACT"
    if stage in {"S9", "S10", "S11"}:
        return "METRIC_PIPELINE"
    return "UNKNOWN"


def _failure_report(context: RunContext, failure: HardFailure) -> None:
    run_dir = context.run_dir
    manifest = context.values.get("source_manifest")
    input_hashes = {}
    if isinstance(manifest, Mapping) and isinstance(manifest.get("images"), Mapping):
        input_hashes = {
            str(view): item.get("frozen_sha256")
            for view, item in manifest["images"].items()
            if isinstance(item, Mapping)
        }
    logs = sorted(str(path) for path in run_dir.rglob("*.log") if path.is_file())
    screenshots = sorted(str(path) for path in run_dir.rglob("*.png") if path.is_file())
    evidence = json.dumps(failure.evidence, indent=2, sort_keys=True, allow_nan=False)
    (run_dir / "FAILURE_REPORT.md").write_text(
        "# Real A4 Smoke Failure Report\n\n"
        f"- run_id: `{context.values.get('run_id', run_dir.name)}`\n"
        f"- phase5_base_commit: `{context.values.get('baseline_commit', PHASE5_BASE_COMMIT)}`\n"
        f"- failure_stage: `{failure.stage}`\n"
        f"- failure_code: `{failure.code}`\n"
        "- reproducible: `UNKNOWN`\n"
        f"- category: `{_failure_category(failure.stage, failure.code)}`\n"
        "- STOP_AND_REQUEST_OWNER_DECISION = true\n\n"
        "## Frozen input hashes\n\n"
        f"```json\n{json.dumps(input_hashes, indent=2, sort_keys=True)}\n```\n\n"
        "## Logs\n\n"
        f"```json\n{json.dumps(logs, indent=2)}\n```\n\n"
        "## Screenshots\n\n"
        f"```json\n{json.dumps(screenshots, indent=2)}\n```\n\n"
        "## Evidence\n\n"
        f"```json\n{evidence}\n```\n",
        encoding="utf-8",
    )


def execute_stages(
    context: RunContext, stages: Sequence[tuple[str, StageHandler]]
) -> dict[str, Any]:
    names = [name for name, _ in stages]
    state: dict[str, Any] = {
        "status": "RUNNING",
        "real_a4_e2e_smoke": "NOT_RUN",
        "human_gate": "PENDING",
        "failure_stage": None,
        "failure_code": None,
        "stages": {name: "NOT_RUN" for name in names},
        "results": {},
    }
    write_strict_json(context.run_dir / "stage_status.json", state)
    for name, handler in stages:
        try:
            context.config_guard.verify()
            state["stages"][name] = "RUNNING"
            write_strict_json(context.run_dir / "stage_status.json", state)
            result = dict(handler(context))
            context.config_guard.verify()
            if result.get("status") not in {"PASS", "SUCCESS"}:
                error = result.get("error")
                code = error.get("code") if isinstance(error, Mapping) else None
                raise HardFailure(name, str(code or "STAGE_FAILED"), result)
            state["stages"][name] = "PASS"
            state["results"][name] = result
            write_strict_json(context.run_dir / "stage_status.json", state)
        except NotRun as failure:
            state["status"] = "NOT_RUN"
            state["real_a4_e2e_smoke"] = "NOT_RUN"
            state["failure_stage"] = failure.stage
            state["failure_code"] = failure.code
            state["stages"][name] = "NOT_RUN"
            state["failure_evidence"] = failure.evidence
            write_strict_json(context.run_dir / "stage_status.json", state)
            return state
        except HardFailure as failure:
            state["status"] = "FAIL"
            state["real_a4_e2e_smoke"] = "FAIL"
            state["failure_stage"] = failure.stage if failure.code == "FROZEN_CONFIG_CHANGED" else name
            state["failure_code"] = failure.code
            state["stages"][name] = "FAIL"
            state["failure_evidence"] = failure.evidence
            write_strict_json(context.run_dir / "stage_status.json", state)
            _failure_report(context, failure)
            return state
        except Exception as error:
            failure = HardFailure(name, "UNEXPECTED_VALIDATION_ERROR", {"type": type(error).__name__, "message": str(error)})
            state["status"] = "FAIL"
            state["real_a4_e2e_smoke"] = "FAIL"
            state["failure_stage"] = name
            state["failure_code"] = failure.code
            state["stages"][name] = "FAIL"
            state["failure_evidence"] = failure.evidence
            write_strict_json(context.run_dir / "stage_status.json", state)
            _failure_report(context, failure)
            return state
    state["status"] = "PENDING_HUMAN_REVIEW"
    state["real_a4_e2e_smoke"] = "PASS"
    state["human_gate"] = "PENDING"
    write_strict_json(context.run_dir / "stage_status.json", state)
    return state


def write_human_templates(human_dir: Path, *, run_id: str) -> dict[str, Any]:
    folder = Path(human_dir)
    folder.mkdir(parents=True, exist_ok=True)
    measurements = {
        "manual_foot_length_mm": None,
        "manual_max_width_mm": None,
        "measurement_method": "manual_sanity_reference",
        "used_for_calibration": False,
    }
    write_strict_json(folder / "human_measurements_template.json", measurements)
    summary = {"run_id": run_id, "human_gate": "PENDING"}
    write_strict_json(folder / "human_acceptance_summary.json", summary)
    return summary


def _finite_positive(value: Any, name: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HardFailure("S14", "INVALID_MANUAL_MEASUREMENT", {"field": name})
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise HardFailure("S14", "INVALID_MANUAL_MEASUREMENT", {"field": name})
    return number


def write_posthoc_comparison(run_dir: Path, measurements_path: Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    output_path = root / "human_acceptance" / "human_comparison.json"
    if output_path.exists():
        raise HardFailure("S14", "POSTHOC_ALREADY_RECORDED", {"path": str(output_path)})
    summary = read_strict_json(root / "human_acceptance" / "human_acceptance_summary.json")
    if not _automated_pipeline_passed(root) or summary.get("full_pipeline_status") != "PASS":
        raise HardFailure("S14", "AUTOMATED_PIPELINE_NOT_PASS", {})
    measurements = read_strict_json(measurements_path)
    if measurements.get("measurement_method") != "manual_sanity_reference" or measurements.get("used_for_calibration") is not False:
        raise HardFailure("S14", "MANUAL_MEASUREMENT_CALIBRATION_FORBIDDEN", {})
    manual_length = _finite_positive(measurements.get("manual_foot_length_mm"), "manual_foot_length_mm")
    manual_width = _finite_positive(measurements.get("manual_max_width_mm"), "manual_max_width_mm", optional=True)
    axis = summary.get("diagnostic_longitudinal_axis")
    if axis not in {"x", "y", "z"}:
        raise HardFailure("S14", "DIAGNOSTIC_AXIS_MISSING", {"axis": axis})
    model_length = _finite_positive(summary.get(f"bbox_{axis}_mm"), f"bbox_{axis}_mm")
    remaining_axes = [item for item in ("x", "y", "z") if item != axis]
    width_axis = max(remaining_axes, key=lambda item: float(summary.get(f"bbox_{item}_mm", 0.0)))
    model_width = _finite_positive(summary.get(f"bbox_{width_axis}_mm"), f"bbox_{width_axis}_mm")

    def difference(manual: float, model: float) -> dict[str, float]:
        absolute = abs(model - manual)
        return {
            "manual_mm": manual,
            "model_diagnostic_extent_mm": model,
            "absolute_difference_mm": absolute,
            "relative_difference_percent": absolute / manual * 100.0,
        }

    comparison: dict[str, Any] = {
        "comparison_type": "PHASE5_ENGINEERING_SANITY_ONLY",
        "formal_measurement_accuracy_claim": False,
        "used_for_calibration": False,
        "length": difference(manual_length, model_length),
        "width": None if manual_width is None else difference(manual_width, model_width),
    }
    write_strict_json(output_path, comparison)
    return comparison


def _automated_pipeline_passed(run_dir: Path) -> bool:
    try:
        state = read_strict_json(Path(run_dir) / "stage_status.json")
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    stages = state.get("stages")
    return (
        state.get("status") == "PENDING_HUMAN_REVIEW"
        and state.get("real_a4_e2e_smoke") == "PASS"
        and isinstance(stages, Mapping)
        and set(stages) == set(AUTOMATED_STAGES)
        and all(stages.get(name) == "PASS" for name in AUTOMATED_STAGES)
    )


def finalize_human_gate(run_dir: Path, review_path: Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    summary_path = root / "human_acceptance" / "human_acceptance_summary.json"
    summary = read_strict_json(summary_path)
    review = read_strict_json(review_path)
    required = [f"H{index}" for index in range(1, 8)]
    if summary.get("human_gate") != "PENDING" or (root / "human_acceptance" / "human_review.json").exists():
        raise HardFailure("S15", "HUMAN_GATE_ALREADY_FINALIZED", {})
    if summary.get("full_pipeline_status") != "PASS" or not _automated_pipeline_passed(root):
        return {**summary, "human_gate": "PENDING"}
    if not (root / "human_acceptance" / "human_comparison.json").is_file():
        return {**summary, "human_gate": "PENDING"}
    if review.get("owner_confirmed") is not True or any(type(review.get(key)) is not bool for key in required):
        return {**summary, "human_gate": "PENDING"}
    summary["human_gate"] = "PASS" if all(review[key] for key in required) else "FAIL"
    summary["human_reviewer_decision"] = {key: review[key] for key in required}
    summary["owner_confirmed"] = True
    write_strict_json(summary_path, summary)
    write_strict_json(root / "human_acceptance" / "human_review.json", review)
    state = read_strict_json(root / "stage_status.json")
    state["human_gate"] = summary["human_gate"]
    state["status"] = "COMPLETE" if summary["human_gate"] == "PASS" else "HUMAN_REVIEW_FAIL"
    write_strict_json(root / "stage_status.json", state)
    return summary


def freeze_raw_input(subject_dir: Path, run_dir: Path) -> dict[str, Any]:
    source = Path(subject_dir).resolve()
    destination = Path(run_dir).resolve() / "raw_input" / source.name
    if destination.exists():
        raise HardFailure("S2", "RAW_INPUT_ALREADY_FROZEN", {"path": str(destination)})
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise HardFailure("S2", "MISSING_METADATA", {"path": str(metadata_path)})
    scale_path = source / "scale.json"
    if not scale_path.is_file():
        raise HardFailure("S2", "MISSING_SCALE_FILE", {"path": str(scale_path)})
    metadata = read_strict_json(metadata_path)
    read_strict_json(scale_path)
    destination_images = destination / "images"
    destination_images.mkdir(parents=True)
    shutil.copyfile(metadata_path, destination / "metadata.json")
    shutil.copyfile(scale_path, destination / "scale.json")
    records: dict[str, Any] = {}
    for view in ("top", "medial", "lateral"):
        original = source / "images" / f"{view}.jpg"
        if not original.is_file():
            raise HardFailure("S2", "REAL_CAPTURE_NOT_AVAILABLE", {"missing": original.name})
        frozen = destination_images / original.name
        shutil.copyfile(original, frozen)
        source_hash = sha256_file(original)
        frozen_hash = sha256_file(frozen)
        if source_hash != frozen_hash:
            raise HardFailure(
                "S2", "RAW_INPUT_HASH_MISMATCH", {"view": view, "source": source_hash, "frozen": frozen_hash}
            )
        with Image.open(original) as image:
            width, height = image.size
            orientation = image.getexif().get(274)
            phone_make = image.getexif().get(271)
            phone_model = image.getexif().get(272)
        records[view] = {
            "original_filename": original.name,
            "view_type": view,
            "source_path": str(original),
            "frozen_path": str(frozen),
            "width": width,
            "height": height,
            "file_size": original.stat().st_size,
            "source_sha256": source_hash,
            "frozen_sha256": frozen_hash,
            "exif_orientation": orientation,
            "phone_make": phone_make,
            "phone_model": phone_model,
        }
    manifest = {
        "schema_version": "real-a4-source-manifest-1",
        "input_type": "REAL_PHONE_A4",
        "subject_id": metadata.get("subject_id", source.name),
        "source_subject_dir": str(source),
        "frozen_subject_dir": str(destination),
        "metadata_source_sha256": sha256_file(metadata_path),
        "metadata_frozen_sha256": sha256_file(destination / "metadata.json"),
        "scale_source_sha256": sha256_file(scale_path),
        "scale_frozen_sha256": sha256_file(destination / "scale.json"),
        "images": records,
    }
    if (
        manifest["metadata_source_sha256"] != manifest["metadata_frozen_sha256"]
        or manifest["scale_source_sha256"] != manifest["scale_frozen_sha256"]
    ):
        raise HardFailure("S2", "RAW_INPUT_HASH_MISMATCH", {"manifest": manifest})
    write_strict_json(Path(run_dir) / "source_manifest.json", manifest)
    write_strict_json(destination / "source_manifest.json", manifest)
    return manifest


def audit_prediction_camera_identity(
    cameras: Mapping[str, Any], predictions: Mapping[str, Any]
) -> dict[str, Any]:
    camera_views = cameras.get("views")
    prediction_views = predictions.get("views")
    required = {"top", "medial", "lateral"}
    if not isinstance(camera_views, Mapping) or not isinstance(prediction_views, Mapping) or set(camera_views) != required or set(prediction_views) != required:
        raise HardFailure("S7", "PREDICTION_CAMERA_IMAGE_MISMATCH", {"reason": "view sets differ"})
    evidence: dict[str, Any] = {}
    for view in sorted(required):
        camera = camera_views[view]
        prediction = prediction_views[view]
        camera_size = [camera.get("width"), camera.get("height")]
        prediction_size = prediction.get("rgb_size_wh")
        identity_ok = prediction.get("source_view") == view
        size_ok = prediction_size == camera_size
        evidence[view] = {
            "camera_size_wh": camera_size,
            "prediction_rgb_size_wh": prediction_size,
            "source_view": prediction.get("source_view"),
            "status": "PASS" if identity_ok and size_ok else "FAIL",
        }
        if not identity_ok or not size_ok:
            raise HardFailure("S7", "PREDICTION_CAMERA_IMAGE_MISMATCH", evidence)
    return {"status": "PASS", "views": evidence}


def audit_focus_runtime_identity(fresh_prediction: Path, runtime_prediction: Path) -> dict[str, Any]:
    source = Path(fresh_prediction).resolve()
    runtime = Path(runtime_prediction).resolve()
    try:
        source_hash, source_count, source_bytes = sha256_tree(source)
        runtime_hash, runtime_count, runtime_bytes = sha256_tree(runtime)
    except FileNotFoundError as error:
        raise HardFailure(
            "S8", "FOCUS_INPUT_IDENTITY_MISMATCH", {"missing_path": str(error.filename or error)}
        ) from error
    evidence = {
        "status": "PASS",
        "fresh_same_run": True,
        "source_path": str(source),
        "runtime_path": str(runtime),
        "source_sha256": source_hash,
        "runtime_sha256": runtime_hash,
        "source_file_count": source_count,
        "runtime_file_count": runtime_count,
        "source_bytes": source_bytes,
        "runtime_bytes": runtime_bytes,
    }
    if (
        source_hash != runtime_hash
        or source_count != runtime_count
        or source_bytes != runtime_bytes
    ):
        evidence["status"] = "FAIL"
        raise HardFailure("S8", "FOCUS_INPUT_IDENTITY_MISMATCH", evidence)
    return evidence


def _core_failure(stage: str, error: Exception, default: str) -> HardFailure:
    message = str(error)
    candidate = message.partition(":")[0].strip()
    code = candidate if re.fullmatch(r"[A-Z][A-Z0-9_]+", candidate) else default
    return HardFailure(stage, code, {"type": type(error).__name__, "message": message})


def _draw_detection_overlay(image_path: Path, detection: Mapping[str, Any], output: Path) -> None:
    with Image.open(image_path) as source:
        canvas = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    corners = detection.get("corners")
    if isinstance(corners, list) and len(corners) == 4:
        points = [tuple(float(value) for value in point) for point in corners]
        draw.line(points + [points[0]], fill=(255, 0, 0), width=max(3, min(canvas.size) // 300))
        for index, point in enumerate(points):
            radius = max(5, min(canvas.size) // 180)
            draw.ellipse((point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius), fill=(0, 255, 0))
            draw.text((point[0] + radius, point[1] + radius), str(index), fill=(255, 0, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def _draw_reprojection_overlay(image_path: Path, camera: Mapping[str, Any], output: Path) -> None:
    import cv2
    import numpy as np

    from calibration.a4_pose import A4_WORLD_MM

    with Image.open(image_path) as source:
        canvas = ImageOps.exif_transpose(source).convert("RGB")
    intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
    distortion = np.asarray(camera["distortion"], dtype=np.float64)
    rotation = np.asarray(camera["pose"]["R"], dtype=np.float64)
    translation = np.asarray(camera["pose"]["T"], dtype=np.float64)
    projected = cv2.projectPoints(
        A4_WORLD_MM,
        cv2.Rodrigues(rotation)[0],
        translation,
        intrinsics,
        distortion if distortion.size else None,
    )[0].reshape(-1, 2)
    draw = ImageDraw.Draw(canvas)
    detected = camera["detection"]["corners"]
    for points, color in ((detected, (0, 255, 0)), (projected.tolist(), (255, 0, 0))):
        line = [tuple(float(value) for value in point) for point in points]
        draw.line(line + [line[0]], fill=color, width=max(3, min(canvas.size) // 300))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def stage_s0_preflight(context: RunContext) -> dict[str, Any]:
    return collect_preflight(
        repo=Path(context.values["repo_root"]),
        source_workspace=Path(context.values["source_workspace"]),
        config_path=context.config_guard.source_path,
        output_path=context.run_dir / "preflight.json",
        run_regression=True,
    )


def stage_s1_capture(context: RunContext) -> dict[str, Any]:
    subject = Path(context.values["subject_dir"]).resolve()
    required = [subject / "images" / f"{view}.jpg" for view in ("top", "medial", "lateral")]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise NotRun("S1", "REAL_CAPTURE_NOT_AVAILABLE", {"subject_dir": str(subject), "missing": missing})
    if not (subject / "metadata.json").is_file():
        raise NotRun("S1", "REAL_CAPTURE_METADATA_NOT_AVAILABLE", {"subject_dir": str(subject)})
    try:
        metadata = read_strict_json(subject / "metadata.json")
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise HardFailure("S1", "INVALID_CAPTURE_METADATA", {"message": str(error)}) from error
    attestation = metadata.get("real_capture_attestation")
    if attestation != REAL_CAPTURE_ATTESTATION:
        raise HardFailure(
            "S1",
            "NON_REAL_INPUT_FORBIDDEN",
            {"required_attestation": REAL_CAPTURE_ATTESTATION, "observed": attestation},
        )
    return {
        "status": "PASS",
        "input_type": "REAL_PHONE_A4",
        "real_capture_attestation": attestation,
        "images": [str(path) for path in required],
    }


def stage_s2_freeze(context: RunContext) -> dict[str, Any]:
    manifest = freeze_raw_input(Path(context.values["subject_dir"]), context.run_dir)
    context.values["source_manifest"] = manifest
    context.values["frozen_subject_dir"] = Path(manifest["frozen_subject_dir"])
    return {"status": "PASS", "manifest": str(context.run_dir / "source_manifest.json")}


def stage_s3_validate(context: RunContext) -> dict[str, Any]:
    from calibration.a4foot_validator import write_dataset_validation

    subject = Path(context.values["frozen_subject_dir"])
    report = write_dataset_validation(subject, context.run_dir / "dataset_validation.json")
    if report.get("status") != "VALID":
        error = report.get("error") or {}
        raise HardFailure("S3", str(error.get("code", "INPUT_VALIDATION_FAILED")), report)
    context.values["dataset_validation"] = report
    return {"status": "PASS", "validation": report}


def stage_s4_detect(context: RunContext) -> dict[str, Any]:
    from calibration.a4_detector import write_a4_detection

    subject = Path(context.values["frozen_subject_dir"])
    human = context.run_dir / "human_acceptance"
    detections: dict[str, Any] = {}
    numbered = {"top": "01", "medial": "02", "lateral": "03"}
    for view in ("top", "medial", "lateral"):
        image_path = subject / "images" / f"{view}.jpg"
        report = write_a4_detection(image_path, context.run_dir / "a4_detection" / f"{view}.json")
        detections[view] = report
        _draw_detection_overlay(image_path, report, human / f"{numbered[view]}_{view}_a4_detection.png")
        if report.get("status") != "SUCCESS":
            error = report.get("error") or {}
            raise HardFailure("S4", str(error.get("code", "A4_NOT_FOUND")), {"view": view, "detection": report})
    context.values["detections"] = detections
    return {"status": "PASS", "views": {view: item["status"] for view, item in detections.items()}, "human_review": "PENDING"}


def stage_s5_metric_plane(context: RunContext) -> dict[str, Any]:
    from calibration.a4_detector import rectify_a4
    from scale.pixel_to_mm import write_scale

    subject = Path(context.values["frozen_subject_dir"])
    reports: dict[str, Any] = {}
    for view in ("top", "medial", "lateral"):
        image_path = subject / "images" / f"{view}.jpg"
        detection = context.values["detections"][view]
        rectified, metadata = rectify_a4(image_path, detection["corners"])
        if metadata.get("status") != "SUCCESS":
            error = metadata.get("error") or {}
            raise HardFailure("S5", str(error.get("code", "INVALID_PERSPECTIVE")), {"view": view, "rectification": metadata})
        rectified_path = context.run_dir / f"rectified_{view}.png"
        Image.fromarray(rectified).save(rectified_path)
        write_strict_json(context.run_dir / "metric_plane" / f"{view}_rectification.json", metadata)
        scale = write_scale(tuple(metadata["size_wh"]), detection, context.run_dir / "metric_plane" / f"{view}_scale.json")
        if scale.get("status") != "SUCCESS":
            error = scale.get("error") or {}
            raise HardFailure("S5", str(error.get("code", "ANISOTROPIC_SCALE")), {"view": view, "scale": scale})
        reports[view] = {"rectification": metadata, "scale": scale, "rectified_path": str(rectified_path)}
    aggregate = {"status": "SUCCESS", "scale_scope": "RECTIFIED_A4_PLANE_ONLY", "views": reports}
    write_strict_json(context.run_dir / "scale.json", aggregate)
    context.values["metric_planes"] = reports
    return {"status": "PASS", "scale_scope": "RECTIFIED_A4_PLANE_ONLY"}


def stage_s6_camera(context: RunContext) -> dict[str, Any]:
    from calibration.camera_a4_pipeline import recover_metric_cameras
    from calibration.focus_camera_adapter import adapt_metric_cameras

    subject = Path(context.values["frozen_subject_dir"])
    camera_path = context.run_dir / "camera_metric.json"
    metric = recover_metric_cameras(
        subject,
        camera_path,
        detections=context.values["detections"],
        workspace=context.run_dir / "colmap",
    )
    if metric.get("status") != "SUCCESS":
        error = metric.get("error") or {}
        raise HardFailure("S6", str(error.get("code", "CAMERA_RECOVERY_FAILED")), metric)
    try:
        adapted = adapt_metric_cameras(metric, metric.get("colmap"))
    except Exception as error:
        raise _core_failure("S6", error, "REAL_PHONE_OUTSIDE_SUPPORTED_CAMERA_CONTRACT") from error
    write_strict_json(context.run_dir / "focus_metric_camera.json", adapted)
    subject_images = subject / "images"
    human = context.run_dir / "human_acceptance"
    numbered = {"top": "08", "medial": "09", "lateral": "10"}
    for view in ("top", "medial", "lateral"):
        _draw_reprojection_overlay(subject_images / f"{view}.jpg", metric["views"][view], human / f"{numbered[view]}_camera_reprojection_{view}.png")
    context.values["camera_metric"] = metric
    context.values["adapted_cameras"] = adapted
    rms = {view: metric["views"][view]["pose"].get("reprojection_rms_px") for view in metric["views"]}
    return {"status": "PASS", "camera_source": "A4_METRIC_CAMERA", "reprojection_rms_px": rms, "confidence": metric["confidence"]}


def _sanitized_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        environment.pop(variable, None)
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def stage_s7_focus_prediction(context: RunContext) -> dict[str, Any]:
    from calibration.focus_camera_adapter import write_focus_cameras

    config = context.values["config"]
    focus = config["focus"]
    repo = Path(context.values["repo_root"])
    subject = Path(context.values["frozen_subject_dir"])
    input_root = context.run_dir / "focus_input"
    rgb = input_root / "rgb"
    rgb.mkdir(parents=True)
    source_manifest = context.values["source_manifest"]
    for view in ("top", "medial", "lateral"):
        source = subject / "images" / f"{view}.jpg"
        if sha256_file(source) != source_manifest["images"][view]["frozen_sha256"]:
            raise HardFailure("S7", "SOURCE_HASH_MISMATCH", {"view": view})
        shutil.copyfile(source, rgb / source.name)
    write_focus_cameras(context.values["adapted_cameras"], input_root)

    output_root = context.run_dir / "focus_prediction"
    predictor = repo / "experiments" / "focus_demo" / "run_official_predictor.py"
    command = [
        str(Path(focus["focus_python"])),
        "-I",
        str(predictor),
        "--focus-root",
        str((repo / focus["focus_root"]).resolve()),
        "--input-dir",
        str(rgb),
        "--checkpoint",
        str((repo / focus["toc_checkpoint"]).resolve()),
        "--output-root",
        str(output_root),
        "--batch-size",
        str(focus["batch_size"]),
    ]
    (context.run_dir / "focus_prediction_command.txt").write_text(subprocess.list2cmdline(command) + "\n", encoding="utf-8")
    completed = subprocess.run(
        command,
        cwd=(repo / focus["focus_root"]).resolve(),
        env=_sanitized_environment(),
        capture_output=True,
        text=True,
        timeout=focus["timeout_seconds"],
        check=False,
    )
    (context.run_dir / "focus_prediction.log").write_text(
        f"exit_code={completed.returncode}\n--- STDOUT ---\n{completed.stdout}\n--- STDERR ---\n{completed.stderr}",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise HardFailure("S7", "FOCUS_PREDICTION_FAILED", {"exit_code": completed.returncode, "log": str(context.run_dir / "focus_prediction.log")})
    prediction_root = output_root / "prediction"
    prediction_views: dict[str, Any] = {}
    for view in ("top", "medial", "lateral"):
        view_dir = prediction_root / view
        rgb_path = view_dir / "rgb.png"
        if not rgb_path.is_file():
            raise HardFailure("S7", "FOCUS_PREDICTION_INCOMPLETE", {"view": view, "missing": "rgb.png"})
        with Image.open(rgb_path) as image:
            size = list(image.size)
        files = {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in sorted(view_dir.iterdir()) if path.is_file()}
        prediction_views[view] = {
            "source_view": view,
            "source_sha256": source_manifest["images"][view]["frozen_sha256"],
            "rgb_size_wh": size,
            "files": files,
        }
    prediction_manifest = {"status": "SUCCESS", "fresh_same_run": True, "views": prediction_views}
    audit = audit_prediction_camera_identity(context.values["adapted_cameras"], prediction_manifest)
    write_focus_cameras(context.values["adapted_cameras"], prediction_root)
    write_strict_json(context.run_dir / "focus_prediction_manifest.json", prediction_manifest)
    context.values["prediction_root"] = prediction_root
    context.values["focus_input"] = input_root
    return {"status": "PASS", "fresh_prediction": True, "camera_image_audit": audit}


def stage_s8_focus_find(context: RunContext) -> dict[str, Any]:
    from reconstruction.focus_find import FocusFindPipeline

    focus = context.values["config"]["focus"]
    repo = Path(context.values["repo_root"])
    output = context.run_dir / "focus_find"
    pipeline_config = {
        "output_dir": str(output),
        "focus_python": focus["focus_python"],
        "focus_root": str((repo / focus["focus_root"]).resolve()),
        "focus_prediction_dir": str(context.values["prediction_root"]),
        "focus_toc_checkpoint": None,
        "timeout_seconds": focus["timeout_seconds"],
        "toc_batch_size": focus["batch_size"],
        "expected_side": focus["expected_side"],
        "max_abs_coordinate": focus["max_abs_coordinate"],
        "find": {
            "find_root": str((repo / focus["find_root"]).resolve()),
            "checkpoint_path": str((repo / focus["find_checkpoint"]).resolve()),
            "output_dir": str(output / "find"),
            **focus["find"],
        },
    }
    try:
        result = FocusFindPipeline(pipeline_config).reconstruct(context.values["focus_input"])
    except Exception as error:
        raise _core_failure("S8", error, "FOCUS_FIND_FAILED") from error
    artifact_manifest = output / "focus_runtime" / "artifact_manifest.json"
    if not artifact_manifest.is_file():
        raise HardFailure("S8", "FOCUS_FIND_ARTIFACT_MISSING", {"path": str(artifact_manifest)})
    artifact = read_strict_json(artifact_manifest)
    identity = audit_focus_runtime_identity(
        Path(context.values["prediction_root"]), Path(artifact["prediction_dir"])
    )
    write_strict_json(context.run_dir / "focus_input_identity.json", identity)
    context.values["focus_find_result"] = result
    context.values["artifact_manifest"] = artifact_manifest
    return {
        "status": "PASS",
        "fresh_prediction_manifest": str(context.run_dir / "focus_prediction_manifest.json"),
        "artifact_manifest": str(artifact_manifest),
        "mesh_path": str(result["mesh_path"]),
        "footedness": result["metadata"]["footedness"],
        "input_identity": identity,
    }


def stage_s9_metric_reconstruction(context: RunContext) -> dict[str, Any]:
    from reconstruction.metric_reconstruction.pipeline import reconstruct_metric

    artifact_path = Path(context.values["artifact_manifest"])
    manifest = read_strict_json(artifact_path)
    focus = context.values["config"]["focus"]
    repo = Path(context.values["repo_root"])
    provenance = {
        "source_frame": "a4_anchor_top",
        "source_unit": "m",
        "scale_source": "A4_METRIC_CAMERA",
        "artifact_sha256": sha256_file(artifact_path),
        "camera_sha256": sha256_file(Path(manifest["camera_path"])),
        "mesh_sha256": sha256_file(Path(manifest["official_mesh_path"])),
        "focus_revision": focus["focus_revision"],
        "find_revision": focus["find_revision"],
        "checkpoint_sha256": sha256_file((repo / focus["find_checkpoint"]).resolve()),
        "experiment_label": "REAL_PHONE_A4",
        "input_hashes": {view: item["frozen_sha256"] for view, item in context.values["source_manifest"]["images"].items()},
    }
    try:
        result = reconstruct_metric(
            artifact_path,
            context.values["camera_metric"],
            provenance,
            reference_cameras=context.values["camera_metric"].get("colmap"),
        )
    except Exception as error:
        raise _core_failure("S9", error, "METRIC_RECONSTRUCTION_FAILED") from error
    context.values["metric_result"] = result
    return {"status": "PASS", "scale_source": "A4_METRIC_CAMERA", "acceptance": result["acceptance"]}


def stage_s10_export(context: RunContext) -> dict[str, Any]:
    from reconstruction.metric_reconstruction.exporter import export_metric_result
    from reconstruction.metric_reconstruction.validator import validate_exported_run

    export_dir = context.run_dir / "metric_export"
    try:
        export_metric_result(context.values["metric_result"], export_dir)
        acceptance = validate_exported_run(export_dir)
    except Exception as error:
        raise _core_failure("S10", error, "EXPORT_FAILED") from error
    names = (
        "scaled_model.obj",
        "scaled_model.obj.metadata.json",
        "scaled_model.stl",
        "scaled_model.stl.metadata.json",
        "scaled_model.glb",
        "metric_transform.json",
        "metric_mesh_metadata.json",
        "camera_metric.json",
        "acceptance.json",
        "source_manifest.json",
    )
    artifacts: dict[str, Any] = {}
    for name in names:
        source = export_dir / name
        destination = context.run_dir / name
        shutil.copyfile(source, destination)
        artifacts[name] = {"sha256": sha256_file(destination), "bytes": destination.stat().st_size}
    context.values["export_dir"] = export_dir
    return {"status": "PASS", "artifacts": artifacts, "independent_acceptance": acceptance}


def stage_s11_viewer(context: RunContext) -> dict[str, Any]:
    from scripts.visualize_mesh import visualize_mesh
    from visualization.converters.mesh_loader import load_mesh

    glb = context.run_dir / "scaled_model.glb"
    try:
        paths = visualize_mesh(glb, 1024, 768)
        mesh = load_mesh(glb)
    except Exception as error:
        raise _core_failure("S11", error, "VIEWER_FAILED") from error
    human = context.run_dir / "human_acceptance"
    human.mkdir(parents=True, exist_ok=True)
    numbered = {"front": "04", "side": "05", "top": "06", "perspective": "07"}
    for view, source in paths.items():
        shutil.copyfile(source, human / f"{numbered[view]}_model_{view}.png")
    extent_m = mesh.get_axis_aligned_bounding_box().get_extent()
    bounds = {axis: float(extent_m[index]) * 1000.0 for index, axis in enumerate(("x", "y", "z"))}
    context.values["bbox_mm"] = bounds
    return {"status": "PASS", "extent_label": "DIAGNOSTIC_BOUNDING_EXTENT", "bbox_mm": bounds, "viewer_model": str(glb)}


def stage_s12_human_package(context: RunContext) -> dict[str, Any]:
    postflight = collect_postvalidation_integrity(context)
    context.values["postflight"] = postflight
    human = context.run_dir / "human_acceptance"
    glb = context.run_dir / "scaled_model.glb"
    shutil.copyfile(glb, human / "scaled_model.glb")
    write_human_templates(human, run_id=str(context.values["run_id"]))
    source_manifest = context.values["source_manifest"]
    bbox = context.values["bbox_mm"]
    longitudinal_axis = max(bbox, key=bbox.get)
    camera = context.values["camera_metric"]
    metric = context.values["metric_result"]
    summary = {
        "run_id": context.values["run_id"],
        "input_type": "REAL_PHONE_A4",
        "phase5_base_commit": context.values.get("baseline_commit", PHASE5_BASE_COMMIT),
        "validation_commit": _git(Path(context.values["repo_root"]), "rev-parse", "HEAD").stdout.strip(),
        "core_phase5_changed": postflight["core_integrity"]["core_implementation_changed"],
        "phone_model": sorted({item.get("phone_model") for item in source_manifest["images"].values() if item.get("phone_model")}),
        "input_hashes": {view: item["frozen_sha256"] for view, item in source_manifest["images"].items()},
        "model_unit": "mm",
        "glb_unit": "m",
        "scale_source": "A4_METRIC_CAMERA",
        "camera_source": camera.get("provenance"),
        "bbox_x_mm": bbox["x"],
        "bbox_y_mm": bbox["y"],
        "bbox_z_mm": bbox["z"],
        "diagnostic_longitudinal_axis": longitudinal_axis,
        "a4_detection_status": {view: item["status"] for view, item in context.values["detections"].items()},
        "camera_reprojection_rms_px": {view: item["pose"].get("reprojection_rms_px") for view, item in camera["views"].items()},
        "metric_transform_residual": metric["acceptance"].get("projection_max_error_px"),
        "reflection_detected": False,
        "topology_status": metric["acceptance"]["geometry"],
        "projection_validation": metric["acceptance"],
        "full_pipeline_status": "PASS",
        "formal_anatomical_measurements": "NOT_IMPLEMENTED_PHASE5",
        "accuracy_claim": "NOT_ESTABLISHED",
        "human_gate": "PENDING",
    }
    human_checks = (
        "H1 A4 corner detections match the four physical sheet corners",
        "H2 the 3D foot mesh is complete",
        "H3 the mesh is not visibly mirrored",
        "H4 the mesh is not vertically flipped",
        "H5 there is no severe breakage or deformation",
        "H6 the diagnostic scale is plausible for a human foot",
        "H7 the GLB can be rotated and inspected in the viewer",
    )
    (human / "HUMAN_ACCEPTANCE.md").write_text(
        "# Phase 5 Real A4 Human Acceptance\n\n"
        "Human review is required. Do not infer PASS from automated output.\n\n"
        + "\n".join(f"- [ ] {item}" for item in human_checks)
        + "\n\nPHASE5_HUMAN_REAL_A4_GATE = PENDING\n",
        encoding="utf-8",
    )
    required = [
        "01_top_a4_detection.png",
        "02_medial_a4_detection.png",
        "03_lateral_a4_detection.png",
        "04_model_front.png",
        "05_model_side.png",
        "06_model_top.png",
        "07_model_perspective.png",
        "08_camera_reprojection_top.png",
        "09_camera_reprojection_medial.png",
        "10_camera_reprojection_lateral.png",
        "scaled_model.glb",
        "human_acceptance_summary.json",
        "HUMAN_ACCEPTANCE.md",
        "human_measurements_template.json",
    ]
    missing = [name for name in required if not (human / name).is_file()]
    if missing:
        raise HardFailure("S12", "HUMAN_ACCEPTANCE_PACKAGE_INCOMPLETE", {"missing": missing})
    write_strict_json(human / "human_acceptance_summary.json", summary)
    return {
        "status": "PASS",
        "human_gate": "PENDING",
        "package": str(human),
        "bbox_mm": bbox,
        "postflight": str(context.run_dir / "postflight.json"),
    }


def build_default_stages() -> list[tuple[str, StageHandler]]:
    return [
        ("S0", stage_s0_preflight),
        ("S1", stage_s1_capture),
        ("S2", stage_s2_freeze),
        ("S3", stage_s3_validate),
        ("S4", stage_s4_detect),
        ("S5", stage_s5_metric_plane),
        ("S6", stage_s6_camera),
        ("S7", stage_s7_focus_prediction),
        ("S8", stage_s8_focus_find),
        ("S9", stage_s9_metric_reconstruction),
        ("S10", stage_s10_export),
        ("S11", stage_s11_viewer),
        ("S12", stage_s12_human_package),
    ]


def _command_evidence(command: Sequence[str], cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    return {
        "command": subprocess.list2cmdline(list(command)),
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "status": "PASS" if completed.returncode == 0 else "FAIL",
    }


def collect_preflight(
    *,
    repo: Path,
    source_workspace: Path,
    config_path: Path,
    output_path: Path,
    run_regression: bool,
) -> dict[str, Any]:
    root = Path(repo).resolve()
    source_root = Path(source_workspace).resolve()
    config = load_validation_config(config_path)
    integrity = audit_core_integrity(root, config["phase5_base_commit"])
    isolation = audit_workspace_isolation(root, source_root)
    resources: list[dict[str, Any]] = []
    runtime_failure_codes: list[str] = []
    for record in resolve_runtime_asset_records(config, source_root, root):
        try:
            resources.extend(audit_runtime_assets([record]))
        except HardFailure as failure:
            runtime_failure_codes.append(failure.code)
            resources.append(
                {
                    "name": record["name"],
                    "source_path": str(record["source"]),
                    "validation_path": str(record["validation"]),
                    "status": "FAIL",
                    "failure_code": failure.code,
                    **failure.evidence,
                }
            )
    branch = _command_evidence(["git", "branch", "--show-current"], root)
    status_short = _command_evidence(["git", "status", "--short"], root)
    log_10 = _command_evidence(["git", "log", "-10", "--oneline", "--decorate"], root)
    head = _command_evidence(["git", "rev-parse", "HEAD"], root)
    diff_check = _command_evidence(["git", "diff", "--check"], root)
    protected_diff = _command_evidence(
        ["git", "diff", "--", "third_party/FOCUS", "third_party/FIND"], root
    )
    ancestry = _command_evidence(
        ["git", "merge-base", "--is-ancestor", config["phase5_base_commit"], "HEAD"], root
    )
    core_baseline_diffs = {
        path: _command_evidence(
            ["git", "diff", config["phase5_base_commit"], "--", path], root
        )
        for path in PROTECTED_CORE_PATHS
    }
    if run_regression:
        regression = _command_evidence([config["main_python"], "-m", "pytest", "-q"], root)
        compileall = _command_evidence(
            [
                config["main_python"],
                "-m",
                "compileall",
                "-q",
                "-x",
                r"(^|.*[\\/])third_party([\\/].*|$)",
                ".",
            ],
            root,
        )
    else:
        regression = {"status": "NOT_RUN", "reason": "diagnostic collection only"}
        compileall = {"status": "NOT_RUN", "reason": "diagnostic collection only"}
    dependencies = {
        "main_python": {"path": config["main_python"], "available": Path(config["main_python"]).is_file()},
        "focus_python": {"path": config["focus"]["focus_python"], "available": Path(config["focus"]["focus_python"]).is_file()},
        "colmap": {"path": shutil.which("colmap"), "available": shutil.which("colmap") is not None},
    }
    baseline_checks_pass = (
        not integrity["core_implementation_changed"]
        and isolation["status"] == "PASS"
        and diff_check["status"] == "PASS"
        and not protected_diff["stdout"]
        and ancestry["status"] == "PASS"
        and all(item["status"] == "PASS" and not item["stdout"] for item in core_baseline_diffs.values())
        and all(item["status"] == "PASS" for item in (branch, status_short, log_10, head))
        and (not run_regression or regression["status"] == compileall["status"] == "PASS")
    )
    checks_pass = (
        baseline_checks_pass
        and not runtime_failure_codes
        and all(item["status"] == "PASS" for item in resources)
        and all(item["available"] for item in dependencies.values())
    )
    result = {
        "schema_version": "real-a4-preflight-1",
        "status": "PASS" if checks_pass else "FAIL",
        "phase5_baseline_integrity": "PASS" if baseline_checks_pass else "FAIL",
        "phase5_base_commit": config["phase5_base_commit"],
        "validation_branch": _git(root, "branch", "--show-current").stdout.strip(),
        "validation_commit": _git(root, "rev-parse", "HEAD").stdout.strip(),
        "config_path": str(Path(config_path).resolve()),
        "config_sha256": sha256_file(Path(config_path)),
        "python_path": config["main_python"],
        "focus_environment": config["focus"]["focus_python"],
        "runtime_assets": resources,
        "dependencies": dependencies,
        "core_integrity": integrity,
        "workspace_isolation": isolation,
        "git_diff_check": diff_check,
        "git_branch": branch,
        "git_status_short": status_short,
        "git_log_10": log_10,
        "git_head": head,
        "protected_tree_diff": protected_diff,
        "core_diff_from_phase5_baseline": core_baseline_diffs,
        "baseline_is_ancestor": ancestry,
        "full_regression": regression,
        "compileall": compileall,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_a4_e2e_smoke": "NOT_RUN",
        "human_gate": "PENDING",
    }
    write_strict_json(output_path, result)
    if not checks_pass:
        if integrity["core_implementation_changed"]:
            code = "CORE_IMPLEMENTATION_CHANGED"
        elif isolation["status"] != "PASS":
            code = "VALIDATION_WORKTREE_REQUIRED"
        elif runtime_failure_codes:
            code = runtime_failure_codes[0]
        elif not dependencies["colmap"]["available"]:
            code = "COLMAP_NOT_AVAILABLE"
        else:
            code = "PHASE5_BASELINE_INTEGRITY_FAILED"
        raise HardFailure("S0", code, {"preflight": str(Path(output_path).resolve())})
    return result


def collect_postvalidation_integrity(context: RunContext) -> dict[str, Any]:
    output_path = context.run_dir / "postflight.json"
    result = collect_preflight(
        repo=Path(context.values["repo_root"]),
        source_workspace=Path(context.values["source_workspace"]),
        config_path=context.config_guard.source_path,
        output_path=output_path,
        run_regression=True,
    )
    result["schema_version"] = "real-a4-postflight-1"
    result["real_a4_e2e_smoke"] = "PENDING_HUMAN_PACKAGE"
    write_strict_json(output_path, result)
    return result


def run_validation(
    *,
    repo: Path,
    source_workspace: Path,
    config_path: Path,
    subject_dir: Path,
    output_root: Path,
    run_id: str,
) -> dict[str, Any]:
    root = Path(repo).resolve()
    config = load_validation_config(config_path)
    run_dir = create_run_directory(output_root, run_id)
    guard = freeze_config(config_path, run_dir)
    context = RunContext(
        run_dir=run_dir,
        config_guard=guard,
        values={
            "repo_root": root,
            "source_workspace": Path(source_workspace).resolve(),
            "subject_dir": Path(subject_dir).resolve(),
            "baseline_commit": config["phase5_base_commit"],
            "runtime_assets": resolve_runtime_asset_records(config, source_workspace, root),
            "config": config,
            "run_id": run_id,
        },
    )
    return execute_stages(context, build_default_stages())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def repository_arguments(command: argparse.ArgumentParser) -> None:
        command.add_argument("--repo", required=True, type=Path)
        command.add_argument("--source-workspace", required=True, type=Path)
        command.add_argument("--config", required=True, type=Path)

    preflight = subparsers.add_parser("preflight", help="Freeze S0 evidence without starting a real run")
    repository_arguments(preflight)
    preflight.add_argument("--output", required=True, type=Path)

    run = subparsers.add_parser("run", help="Run S0-S12 once on genuine phone captures")
    repository_arguments(run)
    run.add_argument("--subject-dir", required=True, type=Path)
    run.add_argument("--output-root", type=Path)
    run.add_argument("--run-id", required=True)

    compare = subparsers.add_parser("compare", help="Write S14 post-hoc sanity comparison")
    compare.add_argument("--run-dir", required=True, type=Path)
    compare.add_argument("--measurements", required=True, type=Path)

    finalize = subparsers.add_parser("finalize", help="Apply an explicit owner H1-H7 decision")
    finalize.add_argument("--run-dir", required=True, type=Path)
    finalize.add_argument("--review", required=True, type=Path)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "preflight":
            result = collect_preflight(
                repo=args.repo,
                source_workspace=args.source_workspace,
                config_path=args.config,
                output_path=args.output,
                run_regression=True,
            )
        elif args.command == "run":
            output_root = args.output_root or args.repo / "outputs" / "a4_metric_reconstruction"
            result = run_validation(
                repo=args.repo,
                source_workspace=args.source_workspace,
                config_path=args.config,
                subject_dir=args.subject_dir,
                output_root=output_root,
                run_id=args.run_id,
            )
        elif args.command == "compare":
            result = write_posthoc_comparison(args.run_dir, args.measurements)
        else:
            result = finalize_human_gate(args.run_dir, args.review)
    except HardFailure as failure:
        result = {
            "status": "FAIL",
            "failure_stage": failure.stage,
            "failure_code": failure.code,
            "evidence": failure.evidence,
            "real_a4_e2e_smoke": "NOT_RUN" if args.command == "preflight" else "FAIL",
            "human_gate": "PENDING",
        }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result.get("status") not in {"FAIL", "NOT_RUN"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
