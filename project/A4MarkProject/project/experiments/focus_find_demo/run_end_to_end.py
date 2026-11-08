"""Run and package the Phase 7 raw-RGB FOCUS-FIND baseline."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
from typing import Callable, Mapping, Sequence, TypeVar
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image, ImageDraw
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reconstruction.focus_find import FocusFindPipeline


EXPECTED_SAMPLE_ID = "0037"
EXPECTED_VIEW_NAMES = (
    *(f"IMG_{number}.jpeg" for number in range(6342, 6350)),
    *(f"IMG_{number}.jpeg" for number in range(6351, 6367)),
)
EXPECTED_IMAGE_SIZE = (480, 640)
OFFICIAL_TOC_CHECKPOINT_SHA256 = (
    "46a63dd19340be7421e02b00d50f288cbe4a4c965cfea3d756a4dac2210b2ccb"
)
PREDICTION_REQUIRED_FILES = (
    "rgb.png",
    "mask.png",
    "toc.png",
    "toc_unc.png",
    "normal.png",
    "norm_unc.png",
    "extra_preds.json",
    "colmap.json",
)
T = TypeVar("T")


class _Tee(io.TextIOBase):
    def __init__(self, primary: object, capture: io.StringIO) -> None:
        self.primary = primary
        self.capture = capture

    def write(self, text: str) -> int:
        self.capture.write(text)
        return self.primary.write(text)  # type: ignore[attr-defined, no-any-return]

    def flush(self) -> None:
        self.capture.flush()
        self.primary.flush()  # type: ignore[attr-defined]


def capture_process(action: Callable[[], T]) -> tuple[T, str, str]:
    """Tee one action's real outer stdout/stderr while retaining console output."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, stdout)), contextlib.redirect_stderr(
        _Tee(sys.stderr, stderr)
    ):
        result = action()
    return result, stdout.getvalue(), stderr.getvalue()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    try:
        display = str(resolved.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        display = str(resolved)
    return {"path": display, "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def freeze_multiview_input(source_sample: Path, frozen_input: Path) -> dict[str, object]:
    """Copy calibrated RGB inputs exactly and write their immutable manifest."""
    source_sample = source_sample.resolve()
    frozen_input = frozen_input.resolve()
    rgb_source = source_sample / "rgb"
    camera_source = source_sample / "colmap.json"
    keypoints_source = source_sample / "keypoints.json"
    if source_sample.name != EXPECTED_SAMPLE_ID:
        raise ValueError(f"Phase 7 baseline requires sample {EXPECTED_SAMPLE_ID}")
    if not rgb_source.is_dir() or not camera_source.is_file() or not keypoints_source.is_file():
        raise ValueError("Foot3D sample must contain rgb/, colmap.json, and keypoints.json")
    rgb_files = sorted(
        path for path in rgb_source.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if tuple(path.name for path in rgb_files) != EXPECTED_VIEW_NAMES:
        raise ValueError("Phase 7 baseline requires exactly 24 named RGB views")
    if frozen_input.exists() and any(frozen_input.iterdir()):
        raise ValueError(f"Frozen Phase 7 input must be empty: {frozen_input}")

    image_metadata: dict[str, tuple[int, int, str]] = {}
    for source in rgb_files:
        with Image.open(source) as image:
            width, height = image.size
            mode = image.mode
        if mode != "RGB":
            raise ValueError(f"Phase 7 input must decode as RGB: {source}")
        if (width, height) != EXPECTED_IMAGE_SIZE:
            raise ValueError(f"Phase 7 input must be 480x640: {source}")
        image_metadata[source.name] = (width, height, mode)

    camera = json.loads(camera_source.read_text(encoding="utf-8"))
    calibrated_names = sorted(Path(str(item["pth"])).name for item in camera.get("images", []))
    if calibrated_names != [path.name for path in rgb_files]:
        raise ValueError("Foot3D camera entries do not match the frozen RGB views")

    rgb_target = frozen_input / "rgb"
    rgb_target.mkdir(parents=True, exist_ok=True)
    rgb_records: list[dict[str, object]] = []
    for source in rgb_files:
        target = rgb_target / source.name
        shutil.copy2(source, target)
        if source.read_bytes() != target.read_bytes():
            raise RuntimeError(f"Frozen RGB copy differs from source: {source}")
        width, height, mode = image_metadata[source.name]
        rgb_records.append(
            {
                "name": source.name,
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
                "width": width,
                "height": height,
                "mode": mode,
            }
        )

    camera_target = frozen_input / "colmap.json"
    keypoints_target = frozen_input / "keypoints.json"
    shutil.copy2(camera_source, camera_target)
    shutil.copy2(keypoints_source, keypoints_target)
    manifest = {
        "schema_version": 1,
        "dataset": "Foot3D Multiview",
        "sample_id": source_sample.name,
        "source_sample": str(source_sample),
        "view_count": len(rgb_records),
        "rgb": rgb_records,
        "camera": _record(camera_target),
        "keypoints": _record(keypoints_target),
        "copy_policy": "byte-exact project output copy; no resize, crop, color, or camera change",
    }
    (frozen_input / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def require_raw_rgb_config(config: Mapping[str, object]) -> None:
    if config.get("focus_prediction_dir") is not None:
        raise ValueError("Phase 7 must not reuse an existing FOCUS prediction directory")
    checkpoint = config.get("focus_toc_checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("Phase 7 requires the official FOCUS TOC checkpoint")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    if not checkpoint_path.is_file():
        raise ValueError(f"Phase 7 FOCUS TOC checkpoint does not exist: {checkpoint_path}")
    if sha256_file(checkpoint_path) != OFFICIAL_TOC_CHECKPOINT_SHA256:
        raise ValueError("Phase 7 FOCUS TOC checkpoint hash is not the audited official asset")


def require_fresh_prediction_metadata(metadata: Mapping[str, object]) -> None:
    runtime = metadata.get("focus_runtime_metadata")
    mode = runtime.get("prediction_mode") if isinstance(runtime, Mapping) else None
    if mode != "official_predictor_from_rgb":
        raise RuntimeError("Phase 7 did not execute the official RGB predictor from fresh inputs")


def publish_reconstruction(source_mesh: Path, output_dir: Path) -> Path:
    source_mesh = source_mesh.resolve()
    destination = output_dir.resolve() / "reconstruction.obj"
    if not source_mesh.is_file() or source_mesh.stat().st_size == 0:
        raise RuntimeError(f"Pipeline reconstruction is missing or empty: {source_mesh}")
    shutil.copy2(source_mesh, destination)
    if sha256_file(source_mesh) != sha256_file(destination):
        raise RuntimeError("Published reconstruction differs from pipeline mesh")
    return destination


def write_prediction_manifest(prediction_dir: Path, output_path: Path) -> dict[str, object]:
    """Hash the complete per-view prediction boundary used by FOCUS-O."""
    prediction_dir = prediction_dir.resolve()
    view_dirs = sorted(path for path in prediction_dir.iterdir() if path.is_dir())
    if not view_dirs:
        raise RuntimeError(f"FOCUS prediction directory contains no views: {prediction_dir}")
    views: list[dict[str, object]] = []
    for view_dir in view_dirs:
        files: dict[str, dict[str, object]] = {}
        for name in PREDICTION_REQUIRED_FILES:
            path = view_dir / name
            if not path.is_file():
                raise RuntimeError(f"FOCUS prediction file is missing: {path}")
            if path.stat().st_size == 0:
                raise RuntimeError(f"FOCUS prediction file is empty: {path}")
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        views.append({"name": view_dir.name, "files": files})
    manifest = {
        "schema_version": 1,
        "prediction_dir": str(prediction_dir),
        "view_count": len(views),
        "required_files": list(PREDICTION_REQUIRED_FILES),
        "views": views,
    }
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def compose_viewer_montage(view_paths: Mapping[str, Path], output_path: Path) -> Path:
    order = ("front", "side", "top", "perspective")
    missing = [name for name in order if name not in view_paths]
    if missing:
        raise ValueError(f"Viewer render is missing view(s): {', '.join(missing)}")
    loaded = {name: Image.open(view_paths[name]).convert("RGB") for name in order}
    try:
        width = max(image.width for image in loaded.values())
        height = max(image.height for image in loaded.values())
        label_height = 30
        canvas = Image.new("RGB", (width * 2, (height + label_height) * 2), "white")
        draw = ImageDraw.Draw(canvas)
        for index, name in enumerate(order):
            row, column = divmod(index, 2)
            x = column * width
            y = row * (height + label_height)
            canvas.paste(loaded[name], (x, y + label_height))
            draw.text((x + 10, y + 8), name, fill="black")
        output_path = output_path.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path)
    finally:
        for image in loaded.values():
            image.close()
    if output_path.stat().st_size == 0:
        raise RuntimeError(f"Viewer montage is empty: {output_path}")
    return output_path


def exercise_universal_viewer_session(
    glb_path: Path, output_path: Path
) -> dict[str, object]:
    """Serve the real Viewer routes and verify its model/config resources."""
    from scripts.view_3d_model import create_viewer_server, load_viewer_config

    config = load_viewer_config()
    server = create_viewer_server(glb_path, config, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        token = server.access_token  # type: ignore[attr-defined]
        base = f"http://127.0.0.1:{port}"
        with urlopen(f"{base}/", timeout=10) as response:  # noqa: S310 - loopback only
            index_status = response.status
            index = response.read()
        query = urlencode({"token": token})
        with urlopen(f"{base}/model.glb?{query}", timeout=10) as response:  # noqa: S310
            model_status = response.status
            model = response.read()
        with urlopen(f"{base}/viewer-config.json?{query}", timeout=10) as response:  # noqa: S310
            config_status = response.status
            served_config = json.loads(response.read())
        if index_status != 200 or b"Universal 3D Viewer" not in index:
            raise RuntimeError("Universal 3D Viewer page did not load")
        if model_status != 200 or hashlib.sha256(model).hexdigest() != sha256_file(glb_path):
            raise RuntimeError("Universal 3D Viewer served a different GLB")
        if config_status != 200 or served_config != config:
            raise RuntimeError("Universal 3D Viewer served a different configuration")
        evidence = {
            "status": "PASS",
            "server": "scripts.view_3d_model.create_viewer_server",
            "host": "127.0.0.1",
            "ephemeral_port": port,
            "index_http_status": index_status,
            "index_title_present": True,
            "model_http_status": model_status,
            "model_bytes": len(model),
            "model_sha256": hashlib.sha256(model).hexdigest(),
            "config_http_status": config_status,
            "config": served_config,
            "access_token_persisted": False,
        }
        output_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        return evidence
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _load_config(path: Path) -> dict[str, object]:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Phase 7 config must contain a mapping")
    require_raw_rgb_config(values)
    return values


def resolve_scoped_output_dir(config: Mapping[str, object]) -> Path:
    """Bind every writable Phase 7 mesh path to this run's output directory."""
    value = config.get("output_dir")
    if not isinstance(value, str) or not value:
        raise ValueError("Phase 7 config requires output_dir")
    path = Path(value)
    resolved = (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    outputs_root = (PROJECT_ROOT / "outputs").resolve()
    if outputs_root not in resolved.parents:
        raise ValueError(f"Phase 7 output_dir must remain under {outputs_root}")
    find = config.get("find")
    find_output_value = find.get("output_dir") if isinstance(find, Mapping) else None
    if not isinstance(find_output_value, str) or not find_output_value:
        raise ValueError("Phase 7 config requires find.output_dir")
    find_output = Path(find_output_value)
    if not find_output.is_absolute():
        find_output = PROJECT_ROOT / find_output
    expected_find_output = resolved / "find"
    if find_output.resolve() != expected_find_output:
        raise ValueError(
            f"Phase 7 find.output_dir must equal {expected_find_output.resolve()}"
        )
    return resolved


def prepare_empty_output_dir(config: Mapping[str, object]) -> Path:
    output_dir = resolve_scoped_output_dir(config)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Phase 7 output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_process_log(
    output_dir: Path,
    *,
    status: str,
    stdout: str,
    stderr: str,
    failure_traceback: str = "",
) -> Path:
    path = output_dir / "log.txt"
    marker = "SUCCESS" if status == "PASS" else "FAIL"
    sections = [
        f"status={status}",
        "[outer_stdout]",
        stdout.rstrip(),
        "[outer_stderr]",
        stderr.rstrip(),
    ]
    if failure_traceback:
        sections.extend(["[traceback]", failure_traceback.rstrip()])
    sections.extend([f"PHASE7_RGB_TO_3D_STATUS={marker}", ""])
    path.write_text("\n".join(sections), encoding="utf-8")
    return path


def run_end_to_end(config_path: Path, source_sample: Path) -> dict[str, object]:
    config_path = config_path.resolve()
    config = _load_config(config_path)
    output_dir = prepare_empty_output_dir(config)
    started = time.time()
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    try:
        with contextlib.redirect_stdout(
            _Tee(sys.stdout, stdout_capture)
        ), contextlib.redirect_stderr(_Tee(sys.stderr, stderr_capture)):
            input_manifest = freeze_multiview_input(source_sample, output_dir / "input")
            result = FocusFindPipeline(config_path).reconstruct(output_dir / "input")
            require_fresh_prediction_metadata(result["metadata"])
            prediction_manifest = write_prediction_manifest(
                output_dir / "focus_runtime" / "prediction",
                output_dir / "prediction_manifest.json",
            )
            if prediction_manifest["view_count"] != 24:
                raise RuntimeError("Phase 7 must persist exactly 24 complete FOCUS predictions")
            reconstruction = publish_reconstruction(Path(result["mesh_path"]), output_dir)

            from scripts.view_3d_model import prepare_model
            from scripts.visualize_mesh import visualize_mesh

            glb_path, viewer_info = prepare_model(reconstruction)
            viewer_session = exercise_universal_viewer_session(
                glb_path, output_dir / "viewer_ui_validation.json"
            )
            view_paths = visualize_mesh(reconstruction, width=900, height=650)
            visualization = compose_viewer_montage(view_paths, output_dir / "visualization.png")
            viewer_record = {
                "status": "PASS",
                "entrypoint": "scripts.view_3d_model.prepare_model",
                "loader": "visualization.converters.mesh_loader.load_mesh",
                "glb": _record(glb_path),
                "mesh_info": viewer_info,
                "http_ui_session": viewer_session,
                "rendered_views": {name: _record(path) for name, path in view_paths.items()},
                "visualization": _record(visualization),
            }
            (output_dir / "viewer_validation.json").write_text(
                json.dumps(viewer_record, indent=2) + "\n", encoding="utf-8"
            )

            ended = time.time()
            summary = {
                "phase": 7,
                "status": "PASS",
                "started_at_unix": started,
                "ended_at_unix": ended,
                "duration_seconds": ended - started,
                "input": input_manifest,
                "prediction_mode": result["metadata"]["focus_runtime_metadata"][
                    "prediction_mode"
                ],
                "predicted_footedness": result["metadata"]["footedness"],
                "mesh_validation": result["metadata"]["mesh_validation"],
                "official_mesh_comparison": result["metadata"]["official_mesh_comparison"],
                "outputs": {
                    "prediction_manifest": _record(output_dir / "prediction_manifest.json"),
                    "reconstruction": _record(reconstruction),
                    "shape": _record(output_dir / "shape.npy"),
                    "camera": _record(output_dir / "camera.json"),
                    "metadata": _record(output_dir / "metadata.json"),
                    "visualization": _record(visualization),
                    "viewer_validation": _record(output_dir / "viewer_validation.json"),
                    "viewer_ui_validation": _record(output_dir / "viewer_ui_validation.json"),
                },
            }
            result_path = output_dir / "phase7_result.json"
            result_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary, indent=2), flush=True)
            print(f"PHASE7_RESULT={result_path}", flush=True)
            print("PHASE7_RGB_TO_3D_STATUS=SUCCESS", flush=True)
    except Exception:
        _write_process_log(
            output_dir,
            status="FAIL",
            stdout=stdout_capture.getvalue(),
            stderr=stderr_capture.getvalue(),
            failure_traceback=traceback.format_exc(),
        )
        raise
    _write_process_log(
        output_dir,
        status="PASS",
        stdout=stdout_capture.getvalue(),
        stderr=stderr_capture.getvalue(),
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_end_to_end(args.config, args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
