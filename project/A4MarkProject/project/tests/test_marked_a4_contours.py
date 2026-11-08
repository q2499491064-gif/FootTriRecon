import cv2
import numpy as np
import pytest

from reconstruction.marked_a4.contour_evidence import (
    extract_external_contour, project_mm, transform_in_foot_frame,
)


def test_internal_mask_cut_does_not_become_an_observed_heel():
    rgb=np.full((180,150,3),240,np.uint8)
    rgb[0:160,45:105]=[110,90,75]
    partial=np.zeros((180,150),np.uint8)
    partial[60:160,45:105]=255
    evidence=extract_external_contour(rgb,partial)
    points=evidence['points_px']
    # The mask's upper edge is inside uniform skin: it is not a silhouette.
    assert not np.any((points[:,1]<65)&(points[:,0]>50)&(points[:,0]<100))
    assert np.any(points[:,1]>155)
    assert np.any(points[:,0]<47)
    assert np.any(points[:,0]>102)


def test_real_edge_is_recovered_when_neural_mask_is_inset():
    rgb=np.full((180,150,3),240,np.uint8)
    rgb[30:160,45:105]=[110,90,75]
    mask=np.zeros((180,150),np.uint8);mask[32:158,47:103]=255
    evidence=extract_external_contour(rgb,mask)
    points=evidence['points_px']
    assert np.max(points[:,1])>158.5
    assert np.min(points[:,0])<45.5


def test_weak_skin_edge_is_retained_beside_strong_toe_edges():
    rgb=np.full((220,180,3),160,np.uint8)
    rgb[:190,50:130]=[160,152,148]
    rgb[140:190,50:130]=[70,40,25]
    mask=np.zeros((220,180),np.uint8);mask[50:190,50:130]=255
    points=extract_external_contour(rgb,mask)['points_px']
    assert np.sum((points[:,0]<52)&(points[:,1]>65)&(points[:,1]<120))>30
    assert not np.any((points[:,1]<53)&(points[:,0]>65)&(points[:,0]<115))


def test_neutral_cast_shadow_is_not_selected_as_skin_boundary():
    rgb=np.full((220,180,3),235,np.uint8)
    rgb[25:195,45:138]=110  # neutral paper shadow extends past the skin.
    rgb[30:190,50:130]=[120,100,85]
    mask=np.zeros((220,180),np.uint8);mask[30:190,50:138]=255
    points=extract_external_contour(rgb,mask)['points_px']
    right=points[(points[:,1]>60)&(points[:,1]<150)&(points[:,0]>120)]
    assert len(right)>40
    assert abs(np.median(right[:,0])-129.5)<1


def test_paper_shadow_color_mode_keeps_real_skin_edge():
    rgb=np.full((220,180,3),235,np.uint8)
    rgb[80:150,130:151]=[110,120,135]
    rgb[30:190,50:130]=[120,100,85]
    mask=np.zeros((220,180),np.uint8);mask[30:190,50:130]=255
    points=extract_external_contour(rgb,mask)['points_px']
    right=points[(points[:,1]>90)&(points[:,1]<140)&(points[:,0]>120)]
    assert len(right)>30
    assert abs(np.median(right[:,0])-129.5)<1


def test_foot_frame_transform_preserves_metric_distance_for_rigid_motion():
    vertices=np.array([[0,0,0],[90,0,0],[0,240,20],[40,100,70.]],float)
    basis=np.array([[0,-1,0],[1,0,0],[0,0,1.]],float)
    params=np.array([0,0,0,.2,-.1,.3,12,-4,5.])
    result=transform_in_foot_frame(vertices,params,basis,np.zeros(3))
    np.testing.assert_allclose(np.linalg.norm(result[2]-result[0]),np.linalg.norm(vertices[2]),atol=1e-8)


def test_projection_uses_metric_translation_and_free_principal_point():
    camera={'K':[[800,0,310],[0,810,245],[0,0,1]],'rotation':np.eye(3).tolist(),'translation':[0,0,2.0]}
    points=np.array([[0,0,0],[30,40,10]],float)
    uv,depth=project_mm(points,camera)
    expected=cv2.projectPoints(points,np.zeros(3),np.array([0,0,594.]),np.array(camera['K'],float),None)[0].reshape(-1,2)
    np.testing.assert_allclose(uv,expected)
    assert depth[0]==594
    with pytest.raises(ValueError,match='behind'):
        project_mm(np.array([[0,0,-600.]]),camera)
