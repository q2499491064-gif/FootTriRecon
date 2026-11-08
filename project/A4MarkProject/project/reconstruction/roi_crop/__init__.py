"""Foot-ROI virtual camera for the FOCUS predictor input (C6-H1)."""
from .virtual_camera import (VirtualCamera, roi_from_mask, shift_camera, rotate_camera,
                             warp_to_virtual, unwarp_to_original, rotate_normals_back)

__all__ = ['VirtualCamera', 'roi_from_mask', 'shift_camera', 'rotate_camera', 'warp_to_virtual',
           'unwarp_to_original', 'rotate_normals_back']
