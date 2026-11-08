"""Open any supported A4Scale-Foot mesh in the Universal 3D Viewer."""

from __future__ import annotations

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import sys
from typing import Mapping, Sequence
from urllib.parse import parse_qs, urlencode, urlsplit
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from visualization.converters.mesh_loader import load_mesh
from visualization.converters.obj_to_glb import convert_to_glb
from visualization.utils.mesh_info import get_mesh_info
from visualization.utils.validator import discover_model_path, validate_mesh_path


VIEWER_ROOT = PROJECT_ROOT / "visualization" / "viewer"
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "visualization" / "configs" / "viewer_config.yaml"
)
CONFIG_KEYS = (
    "show_landmarks",
    "show_measurements",
    "show_wireframe",
)
STATIC_ROUTES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/style.css": "style.css",
    "/vendor/three.min.js": "vendor/three.min.js",
    "/vendor/OrbitControls.js": "vendor/OrbitControls.js",
    "/vendor/GLTFLoader.js": "vendor/GLTFLoader.js",
    "/vendor/LICENSE": "vendor/LICENSE",
}


def prepare_model(target: str | Path) -> tuple[Path, dict[str, object]]:
    """Discover, convert, and inspect the GLB served to the Viewer."""
    source = discover_model_path(target)
    glb_path = convert_to_glb(source)
    info = get_mesh_info(load_mesh(glb_path), glb_path)
    return glb_path, info


def load_viewer_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, bool]:
    """Load the supported boolean Viewer flags from YAML."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Viewer config does not exist: {config_path}")
    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read Viewer config: {config_path}") from error
    if raw_config is None:
        raw_config = {}
    if not isinstance(raw_config, Mapping):
        raise ValueError(f"Viewer config must be a mapping: {config_path}")

    unknown = sorted(set(raw_config) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"Unknown Viewer config key: {unknown[0]}")

    config: dict[str, bool] = {}
    for key in CONFIG_KEYS:
        value = raw_config.get(key, False)
        if type(value) is not bool:
            raise ValueError(f"Viewer config value must be boolean: {key}")
        config[key] = value
    return config


class ViewerRequestHandler(BaseHTTPRequestHandler):
    """Serve only the active Viewer resources and model."""

    model_path: Path
    viewer_config: dict[str, bool]
    access_token: str
    viewer_root: Path = VIEWER_ROOT

    def do_GET(self) -> None:
        if not self._has_trusted_host_header():
            self.send_error(403, "Untrusted Host header")
            return

        parsed_request = urlsplit(self.path)
        route = parsed_request.path
        if route == "/model.glb":
            if not self._has_valid_token(parsed_request.query):
                self.send_error(403, "Invalid access token")
                return
            self._send_file(self.model_path, "model/gltf-binary")
            return
        if route == "/viewer-config.json":
            if not self._has_valid_token(parsed_request.query):
                self.send_error(403, "Invalid access token")
                return
            payload = json.dumps(self.viewer_config).encode("utf-8")
            self._send_bytes(payload, "application/json; charset=utf-8")
            return
        relative_path = STATIC_ROUTES.get(route)
        if relative_path is None:
            self.send_error(404, "Not found")
            return
        static_path = (self.viewer_root / relative_path).resolve()
        if not static_path.is_file() or self.viewer_root.resolve() not in static_path.parents:
            self.send_error(404, "Not found")
            return
        content_type = mimetypes.guess_type(static_path.name)[0] or "application/octet-stream"
        self._send_file(static_path, content_type)

    def _has_trusted_host_header(self) -> bool:
        host_header = self.headers.get("Host", "")
        try:
            parsed_host = urlsplit(f"//{host_header}")
            request_port = parsed_host.port
        except ValueError:
            return False
        server_port = int(self.server.server_address[1])
        return (
            parsed_host.hostname in {"127.0.0.1", "localhost"}
            and request_port == server_port
        )

    def _has_valid_token(self, query: str) -> bool:
        values = parse_qs(query, keep_blank_values=True).get("token", [])
        return len(values) == 1 and secrets.compare_digest(values[0], self.access_token)

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            payload = path.read_bytes()
        except OSError:
            self.send_error(404, "Not found")
            return
        self._send_bytes(payload, content_type)

    def _send_bytes(self, payload: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def create_viewer_server(
    model_path: Path,
    config: dict[str, bool],
    host: str,
    port: int,
) -> ThreadingHTTPServer:
    """Create a local HTTP server bound to one validated GLB."""
    resolved_model = validate_mesh_path(model_path)
    if resolved_model.suffix.lower() != ".glb":
        raise ValueError(f"Viewer server requires a GLB model: {resolved_model}")
    normalized_host = host.strip().lower()
    if normalized_host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Viewer server host must be a loopback address")

    class BoundViewerRequestHandler(ViewerRequestHandler):
        pass

    BoundViewerRequestHandler.model_path = resolved_model
    BoundViewerRequestHandler.viewer_config = dict(config)
    BoundViewerRequestHandler.access_token = secrets.token_urlsafe(24)
    server = ThreadingHTTPServer((normalized_host, port), BoundViewerRequestHandler)
    server.access_token = BoundViewerRequestHandler.access_token  # type: ignore[attr-defined]
    return server


def valid_port(value: str) -> int:
    """Parse a TCP port, allowing zero for automatic selection."""
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return port


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert and open a 3D model in the Universal 3D Viewer."
    )
    parser.add_argument("target", type=Path, help="mesh file or supported result directory")
    parser.add_argument("--host", default="127.0.0.1", help="server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=valid_port, default=8000, help="server port (default: 8000)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="start the server without opening the default browser",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_path, info = prepare_model(args.target)
    config = load_viewer_config()
    server = create_viewer_server(model_path, config, args.host, args.port)
    host, port = server.server_address[:2]
    token = server.access_token  # type: ignore[attr-defined]
    query = urlencode(
        {
            "model": f"/model.glb?token={token}",
            "configToken": token,
            "name": model_path.name,
        }
    )
    viewer_url = f"http://{host}:{port}/?{query}"
    bounds = info["bounding_box"]

    print(f"Model: {model_path}")
    print(f"Format: {info['format']}")
    print(f"Vertices: {info['vertices']}")
    print(f"Faces: {info['faces']}")
    print(f"Bounding Box: X={bounds['x']:.6g}, Y={bounds['y']:.6g}, Z={bounds['z']:.6g}")
    print(f"Viewer: {viewer_url}")
    print("Press Ctrl+C to stop the Viewer.")

    if not args.no_browser:
        webbrowser.open(viewer_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
