"""Explicit positive similarities between named frames; column-vector convention."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import json
import math
from numbers import Real
from pathlib import Path
import os
import tempfile

import numpy as np

UNITS = {'mm', 'm', 'cm', 'model_unit', 'pixel'}


def write_strict_json(path, payload):
    """Validate before touching the destination, then atomically replace it."""
    text = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + '\n'
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent,
                                         prefix='.' + destination.name, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def _reject_constant(value):
    raise ValueError('INVALID_METRIC_TRANSFORM: nonfinite JSON ' + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('INVALID_METRIC_TRANSFORM: duplicate JSON field ' + key)
        result[key] = value
    return result


def read_strict_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=_reject_constant,
                      object_pairs_hook=_unique_object)


@dataclass(frozen=True)
class MetricTransform:
    source_frame: str
    target_frame: str
    scale: float
    rotation_3x3: object
    translation: object
    source_unit: str
    target_unit: str
    method: str
    provenance: dict
    confidence: float = 1.0
    residuals: dict = field(default_factory=dict)
    created_from: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ('source_frame', 'target_frame', 'method'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError('INVALID_METRIC_TRANSFORM: missing ' + name)
        if self.source_unit not in UNITS or self.target_unit not in UNITS:
            raise ValueError('INVALID_UNIT: explicit supported unit required')
        if isinstance(self.scale, bool) or not isinstance(self.scale, Real) or not math.isfinite(self.scale):
            raise ValueError('INVALID_METRIC_TRANSFORM: scale must be finite numeric scalar')
        if self.scale <= 0:
            raise ValueError('NEGATIVE_SCALE: scale must be strictly positive')
        rotation = np.array(self.rotation_3x3, dtype=np.float64, copy=True)
        translation = np.array(self.translation, dtype=np.float64, copy=True)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError('INVALID_METRIC_TRANSFORM: expected finite 3x3 rotation')
        if np.linalg.det(rotation) < 0:
            raise ValueError('REFLECTION_DETECTED: proper rotation required')
        if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-8)
                or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-8)):
            raise ValueError('INVALID_METRIC_TRANSFORM: rotation is not orthonormal')
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError('INVALID_METRIC_TRANSFORM: expected finite translation vector')
        if (isinstance(self.confidence, bool) or not isinstance(self.confidence, Real)
                or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1):
            raise ValueError('INVALID_METRIC_TRANSFORM: confidence outside [0,1]')
        for name in ('provenance', 'residuals', 'created_from'):
            value = deepcopy(getattr(self, name))
            if not isinstance(value, dict) or (name == 'provenance' and not value):
                raise ValueError('INVALID_METRIC_TRANSFORM: explicit provenance and dictionary metadata required')
            try:
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ValueError('INVALID_METRIC_TRANSFORM: metadata must be finite strict JSON') from exc
            object.__setattr__(self, name, value)
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, 'scale', float(self.scale))
        object.__setattr__(self, 'confidence', float(self.confidence))
        object.__setattr__(self, 'rotation_3x3', rotation)
        object.__setattr__(self, 'translation', translation)

    @staticmethod
    def _points(value):
        array = np.asarray(value, dtype=np.float64)
        if array.ndim < 1 or array.shape[-1] != 3 or not np.isfinite(array).all():
            raise ValueError('INVALID_METRIC_TRANSFORM: points require finite (...,3) shape')
        return array

    def apply_points(self, points):
        return self.apply_vectors(points) + self.translation

    def apply_camera_centres(self, centres):
        return self.apply_points(centres)

    def apply_vectors(self, vectors):
        result = self.scale * (self._points(vectors) @ self.rotation_3x3.T)
        if not np.isfinite(result).all():
            raise ValueError('INVALID_METRIC_TRANSFORM: transformed vectors overflow')
        return result

    def apply_normals(self, normals):
        result = self._points(normals) @ self.rotation_3x3.T
        lengths = np.linalg.norm(result, axis=-1, keepdims=True)
        if np.any(lengths == 0) or not np.isfinite(lengths).all():
            raise ValueError('INVALID_METRIC_TRANSFORM: normal must have finite nonzero length')
        return result / lengths

    def inverse(self):
        return MetricTransform(self.target_frame, self.source_frame, 1 / self.scale,
                               self.rotation_3x3.T, -self.rotation_3x3.T @ self.translation / self.scale,
                               self.target_unit, self.source_unit, 'inverse',
                               {'inverse_of': self.as_dict()}, self.confidence,
                               deepcopy(self.residuals), deepcopy(self.created_from))

    def compose(self, other):
        """Return self(other(points)); the intermediate frame and unit must match."""
        if self.source_frame != other.target_frame or self.source_unit != other.target_unit:
            raise ValueError('FRAME_CONVENTION_MISMATCH: composition intermediate frame/unit differs')
        return MetricTransform(other.source_frame, self.target_frame, self.scale * other.scale,
                               self.rotation_3x3 @ other.rotation_3x3,
                               self.apply_points(other.translation), other.source_unit, self.target_unit,
                               'composition', {'outer': self.as_dict(), 'inner': other.as_dict()},
                               min(self.confidence, other.confidence),
                               {'reason': 'residuals retained in component provenance'},
                               {'outer': self.created_from, 'inner': other.created_from})

    def as_dict(self):
        result = {name: deepcopy(getattr(self, name)) for name in self.__dataclass_fields__}
        result['rotation_3x3'] = self.rotation_3x3.tolist()
        result['translation'] = self.translation.tolist()
        return result

    def to_json(self, path=None):
        payload = self.as_dict()
        text = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + '\n'
        if path is not None:
            write_strict_json(path, payload)
        return text

    @classmethod
    def from_json(cls, value):
        if isinstance(value, Path):
            payload = read_strict_json(value)
        else:
            payload = json.loads(value, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        return cls(**payload)
