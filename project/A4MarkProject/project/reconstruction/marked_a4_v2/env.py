"""Pinned runtime for the new-board detector and calibration (B1/B2).

Landmark counts, sub-pixel positions and therefore the calibration (fx, selected
distortion model) depend on the OpenCV build: with opencv-python-headless 5.0.0.93 the
51 new-board photos give a different number of landmarks than with 4.10.0.84 on 14 of
51 images (ArUco decoding, JPEG decoding and corner refinement are not identical, and
5.0 adds a ``validBitIdThreshold`` parameter that cannot be switched off to reproduce
4.10: setting it to 0 makes 33 of 51 images differ). Every number in the B1/B2 reports
is for ``opencv-python-headless==4.10.0.84`` (``cv2.__version__ == '4.10.0'``).

numpy and scipy are not pinned (the least-squares solutions agree across the versions
used so far), but their versions are recorded next to every result.
"""
import os
import sys
import warnings

import cv2
import numpy as np

OPENCV_PINNED = '4.10.0'
OPENCV_PINNED_WHEEL = 'opencv-python-headless==4.10.0.84'
ALLOW_OTHER_OPENCV_ENV = 'FOOTTRIRECON_ALLOW_OTHER_OPENCV'


def environment_stamp():
    """Versions that can change a detection or calibration result (JSON-serialisable)."""
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:  # pragma: no cover - scipy is needed for calibration only
        scipy_version = None
    return dict(opencv=cv2.__version__, opencv_pinned=cv2.__version__ == OPENCV_PINNED,
                numpy=np.__version__, scipy=scipy_version,
                python=f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')


def check_opencv(strict=False):
    """True when the pinned OpenCV is running; otherwise warn, or raise when ``strict``."""
    if cv2.__version__ == OPENCV_PINNED:
        return True
    message = (f'OpenCV {cv2.__version__} is running, but the new-board detection and calibration are '
               f'specified for {OPENCV_PINNED_WHEEL}; landmark counts and the calibration differ between '
               'OpenCV versions (see reconstruction/marked_a4_v2/env.py)')
    if strict:
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    return False


def require_pinned_opencv():
    """Guard at the start of the B1, B2 and B4 entry scripts: exit with an error unless the pinned OpenCV is running.

    Raw B4 estimates move by 0.1-0.25 mm between 4.10.0.84 and 5.0.0.93 (contours, resampling), the detector and the calibration by more.  Set the environment variable
    ``FOOTTRIRECON_ALLOW_OTHER_OPENCV=1`` to run on another build on purpose (a comparison between builds); the result files then carry ``opencv_pinned: false`` where they record the stamp.
    """
    if cv2.__version__ == OPENCV_PINNED or os.environ.get(ALLOW_OTHER_OPENCV_ENV) == '1':
        return True
    raise SystemExit(f'OpenCV {cv2.__version__} is running, but the B1, B2 and B4 scripts need {OPENCV_PINNED_WHEEL} (cv2.__version__ == {OPENCV_PINNED!r}): the numbers differ between OpenCV builds '
                     f'(see reconstruction/marked_a4_v2/env.py).  Install the pinned wheel, or set {ALLOW_OTHER_OPENCV_ENV}=1 to compare builds on purpose.')
