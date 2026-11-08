"""Isolated COLMAP sparse reconstruction and strict text-model boundary."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

from .contracts import error


class _ModelError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ColmapAdapter:
    """Run COLMAP with per-image cameras, then parse bundle-adjusted estimates.

    ``runner`` has the ``subprocess.run`` signature. Injecting it replaces only
    process execution and executable discovery; all staging, model parsing,
    validation and log persistence remain real. Each call uses a fresh child
    workspace retained for diagnostics, so failed reruns cannot reuse cameras.
    COLMAP's arbitrary world pose is provenance, never a metric result.
    """

    def __init__(self, executable: str = "colmap", runner: Callable | None = None, timeout_seconds: float = 600):
        self.executable = str(executable)
        self.runner = runner
        self.timeout_seconds = timeout_seconds

    def reconstruct(self, image_paths: Sequence[Path], workspace: Path) -> dict:
        result = {
            "schema_version": "colmap-camera-1", "status": "FAILURE", "confidence": 0.0,
            "error": None, "provenance": "colmap", "unit": "arbitrary",
            "image_frame": "exif_transposed", "workspace": None, "commands": [],
            "images": {}, "registered_views": 0, "sparse_point_count": None,
            "models": [], "timeout_seconds": None,
        }
        if (isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            result["error"] = error("INVALID_CONFIG", "COLMAP timeout must be finite and positive.")
            return result
        result["timeout_seconds"] = float(self.timeout_seconds)
        executable = self.executable if self.runner is not None else shutil.which(self.executable)
        if executable is None:
            result["error"] = error("COLMAP_NOT_AVAILABLE", "Install COLMAP and add it to PATH, or configure the COLMAP executable path.", executable=self.executable)
            return result
        paths = [Path(path).resolve() for path in image_paths]
        names = [path.name for path in paths]
        if len(paths) < 3 or len(set(name.casefold() for name in names)) != len(paths) or any(not path.is_file() for path in paths):
            result["error"] = error("COLMAP_INVALID_INPUT", "At least three existing images with unique filenames are required.")
            return result
        try:
            Path(workspace).mkdir(parents=True, exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix="colmap-", dir=Path(workspace).resolve()))
            result["workspace"] = str(run_dir)
            image_dir, sparse_dir = run_dir / "images", run_dir / "sparse"
            image_dir.mkdir()
            sparse_dir.mkdir()
            sizes = {}
            for path in paths:
                with Image.open(path) as image:
                    orientation = image.getexif().get(274, 1)
                    if orientation not in range(1, 9):
                        raise ValueError(f"Invalid EXIF orientation in {path.name}.")
                    normalized = ImageOps.exif_transpose(image)
                    sizes[path.name] = list(normalized.size)
                    if orientation == 1:
                        shutil.copy2(path, image_dir / path.name)
                    else:
                        normalized.save(image_dir / path.name, exif=normalized.getexif(), quality=95)
            database = str(run_dir / "database.db")
            commands = [
                [executable, "feature_extractor", "--database_path", database, "--image_path", str(image_dir), "--ImageReader.single_camera_per_image", "1"],
                [executable, "exhaustive_matcher", "--database_path", database],
                [executable, "mapper", "--database_path", database, "--image_path", str(image_dir), "--output_path", str(sparse_dir)],
            ]
            for command in commands:
                if not self._run(command, run_dir, result):
                    return result
            models = sorted(path for path in sparse_dir.iterdir() if path.is_dir())
            if not models:
                result["error"] = error("COLMAP_INSUFFICIENT_VIEWS", "COLMAP produced no sparse reconstruction; capture more overlapping texture.")
                return result
            for index, model in enumerate(models):
                adjusted, text_dir = run_dir / f"adjusted-{index}", run_dir / f"text-{index}"
                adjusted.mkdir()
                text_dir.mkdir()
                for command in [
                    [executable, "bundle_adjuster", "--input_path", str(model), "--output_path", str(adjusted)],
                    [executable, "model_converter", "--input_path", str(adjusted), "--output_path", str(text_dir), "--output_type", "TXT"],
                ]:
                    if not self._run(command, run_dir, result):
                        return result
                try:
                    images, point_count = _read_model(text_dir)
                    requested_registered = set(names).intersection(images)
                    result["registered_views"] = max(result["registered_views"], len(requested_registered))
                    result["models"].append({"path": str(text_dir), "registered_images": sorted(images), "sparse_point_count": point_count})
                    if not set(names).issubset(images) or len(requested_registered) < 3:
                        continue
                    if point_count < 1:
                        raise _ModelError("COLMAP_INVALID_MODEL", "Sparse reconstruction has no 3D points.")
                    if any(images[name]["image_size_wh"] != sizes[name] for name in names):
                        raise _ModelError("COLMAP_INVALID_MODEL", "Optimized camera dimensions do not match the normalized source images.")
                    result.update({
                        "status": "SUCCESS", "confidence": 0.8, "error": None,
                        "images": {name: images[name] for name in names},
                        "registered_views": len(requested_registered), "sparse_point_count": point_count,
                    })
                    return result
                except _ModelError as exc:
                    result["error"] = error(exc.code, str(exc), model_path=str(text_dir))
                    return result
            result["error"] = error("COLMAP_INSUFFICIENT_VIEWS", "All requested images must register in the same sparse model; capture more overlapping texture.", required_images=names, registered_views=result["registered_views"])
        except (OSError, ValueError, TypeError) as exc:
            result["error"] = error("COLMAP_INVALID_INPUT", "COLMAP workspace or source images could not be prepared.", reason=str(exc))
        return result

    def _run(self, command: list[str], run_dir: Path, result: dict) -> bool:
        entry = {"command": command, "returncode": None, "stdout": "", "stderr": "", "log_path": str(run_dir / f"{len(result['commands']):02d}-{command[1]}.log")}
        result["commands"].append(entry)
        try:
            completed = (self.runner or subprocess.run)(command, cwd=str(run_dir), capture_output=True, text=True, check=False, timeout=self.timeout_seconds)
            entry.update(returncode=completed.returncode, stdout=completed.stdout or "", stderr=completed.stderr or "")
            if completed.returncode != 0:
                result["error"] = error("COLMAP_COMMAND_FAILED", "COLMAP command failed; inspect preserved logs.", command=command[1], returncode=completed.returncode)
        except FileNotFoundError as exc:
            entry["stderr"] = str(exc)
            result["error"] = error("COLMAP_NOT_AVAILABLE", "Install COLMAP or configure a valid executable path.", reason=str(exc))
        except subprocess.TimeoutExpired as exc:
            entry["stdout"] = _text(exc.stdout)
            entry["stderr"] = _text(exc.stderr)
            result["error"] = error("COLMAP_COMMAND_FAILED", "COLMAP command exceeded its configured timeout.", command=command[1], timeout_seconds=self.timeout_seconds)
        except OSError as exc:
            entry["stderr"] = str(exc)
            result["error"] = error("COLMAP_COMMAND_FAILED", "COLMAP could not be launched.", reason=str(exc))
        Path(entry["log_path"]).write_text(entry["stdout"] + "\n" + entry["stderr"], encoding="utf-8")
        return result["error"] is None


def _text(value) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def _camera(tokens: list[str]) -> tuple[int, dict]:
    camera_id, model = int(tokens[0]), tokens[1]
    lengths = {"SIMPLE_PINHOLE": 3, "PINHOLE": 4, "SIMPLE_RADIAL": 4, "RADIAL": 5, "OPENCV": 8}
    if model not in lengths:
        raise _ModelError("UNSUPPORTED_CAMERA_MODEL", f"Camera model {model} cannot be passed to the OpenCV pinhole pose solver.")
    width, height = int(tokens[2]), int(tokens[3])
    params = np.asarray([float(value) for value in tokens[4:]], dtype=np.float64)
    if len(params) != lengths[model] or not np.isfinite(params).all() or min(width, height, camera_id) <= 0:
        raise ValueError("Invalid camera dimensions, id or parameter array.")
    if model in ("PINHOLE", "OPENCV"):
        fx, fy, cx, cy = params[:4]
    else:
        fx, cx, cy = params[:3]
        fy = fx
    if min(fx, fy) <= 0:
        raise ValueError("Camera focal lengths must be positive.")
    distortion = []
    if model == "SIMPLE_RADIAL":
        distortion = [float(params[3]), 0.0, 0.0, 0.0]
    elif model == "RADIAL":
        distortion = [float(params[3]), float(params[4]), 0.0, 0.0]
    elif model == "OPENCV":
        distortion = params[4:].tolist()
    return camera_id, {
        "camera_id": camera_id, "camera_model": model, "image_size_wh": [width, height],
        "intrinsics": [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]],
        "intrinsics_unit": "px", "distortion": distortion, "distortion_model": "opencv",
    }


def _read_model(model: Path) -> tuple[dict, int]:
    try:
        cameras = {}
        for line in (model / "cameras.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            camera_id, camera = _camera(line.split())
            if camera_id in cameras:
                raise ValueError("Duplicate camera id.")
            cameras[camera_id] = camera
        # Keep empty lines: an empty second line is a valid POINTS2D record.
        lines = [line.strip() for line in (model / "images.txt").read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
        images, identifiers = {}, set()
        position = 0
        while position < len(lines):
            if not lines[position]:
                position += 1
                continue
            tokens = lines[position].split(maxsplit=9)
            if len(tokens) != 10 or position + 1 >= len(lines):
                raise ValueError("Each image requires a pose line and POINTS2D line.")
            image_id, camera_id, name = int(tokens[0]), int(tokens[8]), tokens[9]
            quaternion = np.asarray([float(value) for value in tokens[1:5]])
            translation = np.asarray([float(value) for value in tokens[5:8]])
            if (image_id <= 0 or image_id in identifiers or name in images or camera_id not in cameras
                    or not np.isfinite(quaternion).all() or not np.isfinite(translation).all()
                    or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-4)):
                raise ValueError("Invalid image id, camera reference or pose.")
            quaternion /= np.linalg.norm(quaternion)
            w, x, y, z = quaternion
            rotation = np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])
            observations = lines[position + 1].split()
            if len(observations) % 3:
                raise ValueError("Malformed POINTS2D record.")
            for offset in range(0, len(observations), 3):
                if not all(math.isfinite(float(value)) for value in observations[offset:offset + 2]):
                    raise ValueError("Nonfinite POINTS2D coordinates.")
                int(observations[offset + 2])
            center = -rotation.T @ translation
            if not np.isfinite(center).all():
                raise ValueError("Nonfinite camera center.")
            images[name] = {
                **cameras[camera_id], "image_id": image_id, "status": "SUCCESS",
                "confidence": 0.8, "error": None, "provenance": "colmap", "unit": "arbitrary",
                "image_frame": "exif_transposed", "R": rotation.tolist(), "T": translation.tolist(),
                "camera_center": center.tolist(), "quaternion_wxyz": quaternion.tolist(),
                "coordinate_convention": "X_camera = R @ X_colmap + T",
            }
            identifiers.add(image_id)
            position += 2
        point_count = 0
        for line in (model / "points3D.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                fields = line.split()
                if len(fields) < 8 or (len(fields) - 8) % 2 or not all(math.isfinite(float(value)) for value in fields):
                    raise ValueError("Malformed sparse point record.")
                point_count += 1
        return images, point_count
    except _ModelError:
        raise
    except (OSError, UnicodeError, ValueError, IndexError, OverflowError) as exc:
        raise _ModelError("COLMAP_INVALID_MODEL", f"Cannot parse COLMAP text model: {exc}") from exc
