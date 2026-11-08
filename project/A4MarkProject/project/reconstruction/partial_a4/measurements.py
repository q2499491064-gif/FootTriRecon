"""Reproducible geometric foot spans in the recovered plantar frame."""

import cv2
import numpy as np


def measure_planar_outline(vertices_mm):
    """Measure the minimum-area rectangle of the plantar projection.

    This is an overall geometric foot length/width definition.  It is less
    sensitive to a diagonal PCA axis than independent PCA extrema, but it does
    not pretend to locate clinical heel, toe, or metatarsal landmarks.
    """
    vertices=np.asarray(vertices_mm,dtype=float)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<3
            or not np.isfinite(vertices).all()):
        raise ValueError('Foot measurements require at least three finite 3D vertices')
    hull=cv2.convexHull(vertices[:,:2].astype(np.float32)).reshape(-1,2)
    if len(hull)<3 or abs(float(cv2.contourArea(hull)))<1e-6:
        raise ValueError('Plantar projection must span a finite area')
    box=cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
    edge_vectors=np.roll(box,-1,axis=0)-box
    lengths=np.linalg.norm(edge_vectors,axis=1)
    long_axis=edge_vectors[int(np.argmax(lengths))]
    long_axis/=np.linalg.norm(long_axis)
    short_axis=np.array([-long_axis[1],long_axis[0]])
    centered=vertices[:,:2]-vertices[:,:2].mean(0)
    outline_spans=np.ptp(centered@np.column_stack([long_axis,short_axis]),axis=0)
    if outline_spans[0]<outline_spans[1]:
        outline_spans=outline_spans[::-1]
        long_axis=short_axis

    _,_,pca_axes=np.linalg.svd(centered,full_matrices=False)
    pca_spans=np.sort(np.ptp(centered@pca_axes.T,axis=0))[::-1]
    return {
        'unit':'mm',
        'method':'whole_mesh_plantar_projection_minimum_area_rectangle',
        'foot_length_mm':float(outline_spans[0]),
        'foot_width_mm':float(outline_spans[1]),
        # Stable aliases for the earlier geometric-span API.
        'longitudinal_span_mm':float(outline_spans[0]),
        'transverse_span_mm':float(outline_spans[1]),
        'longitudinal_axis_xy':long_axis.tolist(),
        'minimum_area_rectangle_xy_mm':box.tolist(),
        'legacy_whole_mesh_pca_spans_mm':{
            'longitudinal':float(pca_spans[0]),
            'transverse':float(pca_spans[1]),
        },
        'measurement_definition':(
            'overall extrema of the complete mesh projected onto the recovered A4/plantar plane'
        ),
        'anatomical_landmarks_validated':False,
        'accuracy_claim':'NONE',
    }
