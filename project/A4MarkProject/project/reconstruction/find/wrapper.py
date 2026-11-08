"""Project-owned orchestration for frozen-checkpoint FIND fitting."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from .config import FINDConfig, load_config
from .postprocess import validate_and_export_result
from .preprocess import preprocess_obj


class FINDRunner(Protocol):
    """Dependency-injection boundary for the expensive FIND fitting routine."""

    def __call__(self, mesh_path: Path, config: FINDConfig, logger: logging.Logger) -> Mapping[str, Any]: ...


class FINDWrapper:
    """Fit one OBJ to frozen FIND weights and return the stable project result."""

    def __init__(self, runner: FINDRunner | None = None) -> None:
        self._runner = runner or _run_frozen_find
        self.config: FINDConfig | None = None
        self._logger = logging.getLogger(__name__ + ".FINDWrapper")

    def initialize(self, config: Mapping[str, Any] | str | Path | FINDConfig) -> None:
        """Load and validate settings without loading the checkpoint until ``fit``."""
        self.config = load_config(config)
        self._logger.info(
            "Initialized FIND wrapper (device=%s, iterations=%s, samples=%s)",
            self.config.device,
            self.config.fitting_iterations,
            self.config.sample_count,
        )

    def fit(self, mesh_path: str | Path) -> dict[str, Any]:
        """Validate, center, fit, validate the result, and export a fitted OBJ."""
        if self.config is None:
            raise RuntimeError("FINDWrapper.initialize(config) must be called before fit(mesh_path)")
        try:
            processed = preprocess_obj(mesh_path, self.config.output_dir)
        except ValueError:
            self._logger.exception("Rejected FIND input mesh: %s", mesh_path)
            raise
        try:
            raw_result = self._runner(processed.path, self.config, self._logger)
        except Exception as error:
            self._logger.exception("FIND fitting failed for %s", processed.path)
            raise RuntimeError(f"FIND fitting failed for {processed.path}: {error}") from error
        output_path = self.config.output_dir / f"{Path(mesh_path).stem}_fitted.obj"
        try:
            result = validate_and_export_result(raw_result, output_path)
        except ValueError:
            self._logger.exception("FIND runner returned an invalid result for %s", processed.path)
            raise
        self._logger.info("FIND fitting completed: %s", result["output_mesh_path"])
        return result

    def decode_parameters(
        self,
        shape_parameters: Any,
        pose_parameters: Any,
        registration_parameters: Any,
        output_name: str = "reconstruction.obj",
    ) -> dict[str, Any]:
        """Decode FOCUS-O's optimized FIND parameters without refitting them."""
        if self.config is None:
            raise RuntimeError(
                "FINDWrapper.initialize(config) must be called before decode_parameters(...)"
            )
        if Path(output_name).name != output_name or Path(output_name).suffix.lower() != ".obj":
            raise ValueError("FIND decoded output_name must be a plain OBJ filename")
        try:
            raw_result = _decode_frozen_find(
                shape_parameters,
                pose_parameters,
                registration_parameters,
                self.config,
            )
        except Exception as error:
            self._logger.exception("FIND parameter decoding failed")
            raise RuntimeError(f"FIND parameter decoding failed: {error}") from error
        output_path = self.config.output_dir / output_name
        result = validate_and_export_result(raw_result, output_path)
        self._logger.info("FIND parameter decoding completed: %s", result["output_mesh_path"])
        return result


def _run_frozen_find(mesh_path: Path, config: FINDConfig, logger: logging.Logger) -> dict[str, np.ndarray]:
    """Load frozen author weights lazily and optimize new shape, pose, and registration latents."""
    import torch
    from pytorch3d.loss import chamfer_distance
    from pytorch3d.ops import sample_points_from_meshes
    from pytorch3d.structures import Meshes
    from pytorch3d.transforms import euler_angles_to_matrix

    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {config.device}")
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint or "params" not in checkpoint:
        raise RuntimeError(f"Unsupported FIND checkpoint: {config.checkpoint_path}")
    field = _FrozenFindField(checkpoint["params"], checkpoint["state_dict"], device)
    field.requires_grad_(False)
    field.eval()
    torch.manual_seed(config.seed)

    target_vertices, target_faces = _load_centered_obj(mesh_path)
    target_mesh = Meshes(
        verts=[torch.as_tensor(target_vertices, dtype=torch.float32, device=device)],
        faces=[torch.as_tensor(target_faces, dtype=torch.int64, device=device)],
    )
    shape = torch.zeros((1, 100), dtype=torch.float32, device=device, requires_grad=True)
    pose = torch.zeros((1, 100), dtype=torch.float32, device=device, requires_grad=True)
    registration = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]], dtype=torch.float32, device=device, requires_grad=True
    )
    optimizer = torch.optim.Adam(
        [
            {"params": [shape, pose], "lr": config.latent_learning_rate},
            {"params": [registration], "lr": config.registration_learning_rate},
        ]
    )
    for iteration in range(config.fitting_iterations):
        optimizer.zero_grad(set_to_none=True)
        predicted_vertices = field.vertices(shape, pose, registration)
        predicted_mesh = Meshes(verts=predicted_vertices, faces=field.faces)
        predicted_points = sample_points_from_meshes(predicted_mesh, config.sample_count)
        target_points = sample_points_from_meshes(target_mesh, config.sample_count)
        loss, _ = chamfer_distance(predicted_points, target_points)
        loss = loss + 1e-7 * (shape.square().mean() + pose.square().mean())
        loss.backward()
        optimizer.step()
        if iteration == 0 or iteration == config.fitting_iterations - 1:
            logger.info("FIND fitting iteration %d/%d: chamfer=%0.8f", iteration + 1, config.fitting_iterations, loss.item())
    with torch.no_grad():
        vertices = field.vertices(shape, pose, registration)[0].detach().cpu().numpy()
        faces = field.faces[0].detach().cpu().numpy()
    return {"vertices": vertices, "faces": faces, "shape_parameters": shape[0].detach().cpu().numpy()}


def _decode_frozen_find(
    shape_parameters: Any,
    pose_parameters: Any,
    registration_parameters: Any,
    config: FINDConfig,
) -> dict[str, np.ndarray]:
    """Apply the frozen FIND field to parameters optimized by official FOCUS-O."""
    import torch

    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {config.device}")
    shape = np.asarray(shape_parameters, dtype=np.float32)
    pose = np.asarray(pose_parameters, dtype=np.float32)
    registration = np.asarray(registration_parameters, dtype=np.float32)
    if shape.shape != (100,) or not np.isfinite(shape).all():
        raise ValueError("FIND shape parameters must be finite with shape [100]")
    if pose.shape != (100,) or not np.isfinite(pose).all():
        raise ValueError("FIND pose parameters must be finite with shape [100]")
    if registration.shape != (9,) or not np.isfinite(registration).all():
        raise ValueError("FIND registration parameters must be finite with shape [9]")

    device = torch.device(config.device)
    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint or "params" not in checkpoint:
        raise RuntimeError(f"Unsupported FIND checkpoint: {config.checkpoint_path}")
    field = _FrozenFindField(checkpoint["params"], checkpoint["state_dict"], device)
    field.requires_grad_(False)
    field.eval()
    with torch.no_grad():
        vertices = field.vertices(
            torch.as_tensor(shape, device=device).unsqueeze(0),
            torch.as_tensor(pose, device=device).unsqueeze(0),
            torch.as_tensor(registration, device=device).unsqueeze(0),
        )[0].cpu().numpy()
        faces = field.faces[0].cpu().numpy()
    return {"vertices": vertices, "faces": faces, "shape_parameters": shape}


class _FrozenFindField:
    """Minimal inference-only reconstruction of FIND's checkpointed displacement field."""

    def __init__(self, params: Mapping[str, Any], state_dict: Mapping[str, Any], device: Any) -> None:
        import torch

        self._torch = torch
        width = int(params["width"])
        self._device = device
        self.template_vertices = state_dict["template_verts"].to(device=device, dtype=torch.float32)
        self.faces = state_dict["template_faces"].to(device=device, dtype=torch.int64)
        torch.manual_seed(1)
        basis = torch.randn((3, width), device="cpu") * float(params["sigma"])
        self._basis = torch.stack(sorted(basis, key=lambda vector: torch.linalg.vector_norm(vector))).to(device)
        self._base = self._layers("base", state_dict, device)
        self._disp = self._layers("mlp_disp", state_dict, device)

    def _layers(self, prefix: str, state_dict: Mapping[str, Any], device: Any) -> list[tuple[Any, Any]]:
        layers: list[tuple[Any, Any]] = []
        index = 0
        while f"{prefix}.{index}.weight" in state_dict:
            layers.append(
                (
                    state_dict[f"{prefix}.{index}.weight"].to(device=device, dtype=self._torch.float32),
                    state_dict[f"{prefix}.{index}.bias"].to(device=device, dtype=self._torch.float32),
                )
            )
            index += 2
        if not layers:
            raise RuntimeError(f"FIND checkpoint is missing {prefix} layers")
        return layers

    def requires_grad_(self, required: bool) -> "_FrozenFindField":
        for tensor in [self.template_vertices, self.faces, self._basis]:
            if tensor.is_floating_point() or tensor.is_complex():
                tensor.requires_grad_(required)
        for weight, bias in [*self._base, *self._disp]:
            weight.requires_grad_(required)
            bias.requires_grad_(required)
        return self

    def eval(self) -> "_FrozenFindField":
        return self

    def vertices(self, shape: Any, pose: Any, registration: Any) -> Any:
        torch = self._torch
        template = self.template_vertices.expand(shape.shape[0], -1, -1)
        encoded = torch.cat(
            [template, torch.sin(2 * np.pi * (template @ self._basis)), torch.cos(2 * np.pi * (template @ self._basis))], dim=-1
        )
        x = encoded
        for weight, bias in self._base:
            x = torch.relu(torch.nn.functional.linear(x, weight, bias))
        shape_input = shape.unsqueeze(1).expand(-1, x.shape[1], -1)
        pose_input = pose.unsqueeze(1).expand(-1, x.shape[1], -1)
        x = torch.cat([x, shape_input, pose_input], dim=-1)
        for index, (weight, bias) in enumerate(self._disp):
            x = torch.nn.functional.linear(x, weight, bias)
            if index < len(self._disp) - 1:
                x = torch.relu(x)
        displaced = template + 0.1 * torch.tanh(x)
        scale = registration[:, None, 6:9]
        rotation = _euler_angles_to_matrix_xyz(registration[:, 3:6], torch)
        return torch.bmm(displaced * scale, rotation) + registration[:, None, :3]


def _euler_angles_to_matrix_xyz(euler_angles: Any, torch: Any) -> Any:
    """Pure-Torch equivalent of PyTorch3D's XYZ Euler conversion.

    Parameter decoding does not need any compiled PyTorch3D operators. Keeping
    this exact matrix construction local prevents the optional source checkout
    from becoming an implicit runtime import while preserving FIND's transform.
    """

    if euler_angles.ndim == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("FIND Euler angles must have shape [..., 3]")
    matrices = []
    for axis, angle in zip("XYZ", torch.unbind(euler_angles, -1)):
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        one = torch.ones_like(angle)
        zero = torch.zeros_like(angle)
        if axis == "X":
            flat = (one, zero, zero, zero, cosine, -sine, zero, sine, cosine)
        elif axis == "Y":
            flat = (cosine, zero, sine, zero, one, zero, -sine, zero, cosine)
        else:
            flat = (cosine, -sine, zero, sine, cosine, zero, zero, zero, one)
        matrices.append(torch.stack(flat, -1).reshape(angle.shape + (3, 3)))
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])


def _load_centered_obj(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for raw_line in mesh_path.read_text(encoding="utf-8").splitlines():
        fields = raw_line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(value) for value in fields[1:]])
        elif fields[0] == "f":
            faces.append([int(value.split("/", 1)[0]) - 1 for value in fields[1:]])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int64)
