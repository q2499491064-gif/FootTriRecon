"""Validated configuration for the isolated FOCUS-to-FIND pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from pathlib import Path
import sys
from typing import Any, Mapping

import yaml

from reconstruction.find.config import FINDConfig, load_config as load_find_config


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FocusFindConfig:
    """Runtime paths and safety limits for one FOCUS-FIND reconstruction."""

    output_dir: Path
    focus_python: Path = Path(sys.executable)
    focus_root: Path = _PROJECT_ROOT / "third_party" / "FOCUS" / "FOCUS-runtime"
    focus_runtime_script: Path = Path(__file__).with_name("focus_runtime.py")
    find: FINDConfig | Mapping[str, Any] | None = None
    focus_prediction_dir: Path | None = None
    focus_toc_checkpoint: Path | None = None
    timeout_seconds: int = 3600
    toc_batch_size: int = 1
    optimization_seed: int | None = None
    num_samples_per_view: int | None = None
    expected_side: str | None = "L"
    max_abs_coordinate: float = 10.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FocusFindConfig":
        allowed = {
            "output_dir",
            "focus_python",
            "focus_root",
            "focus_runtime_script",
            "find",
            "focus_prediction_dir",
            "focus_toc_checkpoint",
            "timeout_seconds",
            "toc_batch_size",
            "optimization_seed",
            "num_samples_per_view",
            "expected_side",
            "max_abs_coordinate",
        }
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(
                "Unknown FOCUS-FIND configuration setting(s): "
                + ", ".join(sorted(unknown))
            )
        path_keys = {
            "output_dir",
            "focus_python",
            "focus_root",
            "focus_runtime_script",
            "focus_prediction_dir",
            "focus_toc_checkpoint",
        }
        normalized = {
            key: (None if value is None else Path(value)) if key in path_keys else value
            for key, value in values.items()
        }
        return cls(**normalized)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FocusFindConfig":
        config_path = Path(path)
        if not config_path.is_file():
            raise ValueError(f"FOCUS-FIND configuration file does not exist: {config_path}")
        values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(values, Mapping):
            raise ValueError("FOCUS-FIND configuration must contain a mapping")
        return cls.from_mapping(values)

    def validate(self) -> "FocusFindConfig":
        output_dir = Path(self.output_dir).resolve()
        focus_python = Path(self.focus_python).resolve()
        focus_root = Path(self.focus_root).resolve()
        runtime_script = Path(self.focus_runtime_script).resolve()
        prediction_dir = (
            None if self.focus_prediction_dir is None else Path(self.focus_prediction_dir).resolve()
        )
        toc_checkpoint = (
            None if self.focus_toc_checkpoint is None else Path(self.focus_toc_checkpoint).resolve()
        )

        if not focus_python.is_file():
            raise ValueError(f"FOCUS Python executable does not exist: {focus_python}")
        if not (focus_root / "FOCUS" / "optim" / "optim.py").is_file():
            raise ValueError(f"FOCUS root is invalid: {focus_root}")
        if not runtime_script.is_file():
            raise ValueError(f"FOCUS runtime script does not exist: {runtime_script}")
        if prediction_dir is not None and not prediction_dir.is_dir():
            raise ValueError(f"FOCUS prediction directory does not exist: {prediction_dir}")
        if toc_checkpoint is not None and not toc_checkpoint.is_file():
            raise ValueError(f"FOCUS TOC checkpoint does not exist: {toc_checkpoint}")
        if self.timeout_seconds <= 0:
            raise ValueError("FOCUS timeout_seconds must be greater than zero")
        if self.toc_batch_size <= 0:
            raise ValueError("FOCUS toc_batch_size must be greater than zero")
        if (self.optimization_seed is not None and
                (type(self.optimization_seed) is not int or self.optimization_seed < 0)):
            raise ValueError("FOCUS optimization_seed must be a non-negative integer or null")
        if (self.num_samples_per_view is not None and
                (type(self.num_samples_per_view) is not int or self.num_samples_per_view <= 0)):
            raise ValueError("FOCUS num_samples_per_view must be a positive integer or null")
        if self.expected_side not in {None, "L", "R"}:
            raise ValueError("FOCUS expected_side must be L, R, or null")
        if (
            isinstance(self.max_abs_coordinate, bool)
            or not isinstance(self.max_abs_coordinate, Real)
            or not math.isfinite(float(self.max_abs_coordinate))
            or self.max_abs_coordinate <= 0
        ):
            raise ValueError("FOCUS max_abs_coordinate must be a finite positive number")
        if self.find is None:
            raise ValueError("FOCUS-FIND configuration requires a nested find mapping")

        find_config = load_find_config(self.find)
        output_dir.mkdir(parents=True, exist_ok=True)
        return replace(
            self,
            output_dir=output_dir,
            focus_python=focus_python,
            focus_root=focus_root,
            focus_runtime_script=runtime_script,
            focus_prediction_dir=prediction_dir,
            focus_toc_checkpoint=toc_checkpoint,
            find=find_config,
        )


def load_config(
    config: Mapping[str, Any] | str | Path | FocusFindConfig,
) -> FocusFindConfig:
    if isinstance(config, FocusFindConfig):
        normalized = config
    elif isinstance(config, Mapping):
        normalized = FocusFindConfig.from_mapping(config)
    elif isinstance(config, (str, Path)):
        normalized = FocusFindConfig.from_yaml(config)
    else:
        raise TypeError(
            "FOCUS-FIND configuration must be a mapping, YAML path, or FocusFindConfig"
        )
    return normalized.validate()
