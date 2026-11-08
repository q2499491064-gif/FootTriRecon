"""Configuration loading and validation for the project-owned FIND adapter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FIND_ROOT = _PROJECT_ROOT / "third_party" / "FIND" / "FIND-main"
_DEFAULT_CHECKPOINT = _PROJECT_ROOT / "third_party" / "FOCUS" / "FOCUS-runtime" / "data" / "find" / "model.pth"


@dataclass(frozen=True)
class FINDConfig:
    """Validated runtime settings for fitting a single mesh with FIND."""

    find_root: Path = _DEFAULT_FIND_ROOT
    checkpoint_path: Path = _DEFAULT_CHECKPOINT
    output_dir: Path = _PROJECT_ROOT / "outputs" / "find_wrapper"
    device: str = "cuda"
    fitting_iterations: int = 150
    sample_count: int = 2048
    latent_learning_rate: float = 2e-3
    registration_learning_rate: float = 1e-3
    seed: int = 20260905

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FINDConfig":
        """Build configuration from a mapping while rejecting misspelled settings."""
        allowed = {
            "find_root",
            "checkpoint_path",
            "output_dir",
            "device",
            "fitting_iterations",
            "sample_count",
            "latent_learning_rate",
            "registration_learning_rate",
            "seed",
        }
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(f"Unknown FIND configuration setting(s): {', '.join(sorted(unknown))}")
        path_values = {key: Path(value) for key, value in values.items() if key in {"find_root", "checkpoint_path", "output_dir"}}
        return cls(**{**values, **path_values})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FINDConfig":
        """Load a FIND configuration mapping from a YAML file."""
        config_path = Path(path)
        if not config_path.is_file():
            raise ValueError(f"FIND configuration file does not exist: {config_path}")
        with config_path.open("r", encoding="utf-8") as config_file:
            values = yaml.safe_load(config_file)
        if not isinstance(values, Mapping):
            raise ValueError(f"FIND configuration must contain a mapping: {config_path}")
        return cls.from_mapping(values)

    def validate(self) -> "FINDConfig":
        """Validate file-system and numeric inputs before a fitting run starts."""
        find_root = Path(self.find_root)
        checkpoint_path = Path(self.checkpoint_path)
        output_dir = Path(self.output_dir)
        if not (find_root / "src" / "model" / "model.py").is_file():
            raise ValueError(f"FIND root is invalid; expected src/model/model.py under: {find_root}")
        if not checkpoint_path.is_file():
            raise ValueError(f"FIND checkpoint does not exist: {checkpoint_path}")
        if self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError(f"FIND device must be 'cpu' or a CUDA device, got: {self.device}")
        if self.fitting_iterations <= 0:
            raise ValueError("FIND fitting_iterations must be greater than zero")
        if self.sample_count <= 0:
            raise ValueError("FIND sample_count must be greater than zero")
        if self.latent_learning_rate <= 0 or self.registration_learning_rate <= 0:
            raise ValueError("FIND learning rates must be greater than zero")
        output_dir.mkdir(parents=True, exist_ok=True)
        if not output_dir.is_dir():
            raise ValueError(f"FIND output directory is not usable: {output_dir}")
        return replace(self, find_root=find_root, checkpoint_path=checkpoint_path, output_dir=output_dir)


def load_config(config: Mapping[str, Any] | str | Path | FINDConfig) -> FINDConfig:
    """Normalize each supported public configuration form to a validated config."""
    if isinstance(config, FINDConfig):
        normalized = config
    elif isinstance(config, Mapping):
        normalized = FINDConfig.from_mapping(config)
    elif isinstance(config, (str, Path)):
        normalized = FINDConfig.from_yaml(config)
    else:
        raise TypeError("FIND configuration must be a mapping, YAML path, or FINDConfig")
    return normalized.validate()
