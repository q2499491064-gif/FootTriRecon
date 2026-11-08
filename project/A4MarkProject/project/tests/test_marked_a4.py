import cv2
import numpy as np
import pytest

from reconstruction.marked_a4.geometry import (
    board_geometry, marker_center_object_points, projective_center,
    calibrate_board, detect_board, validate_calibration_inputs,
)


def test_corrected_physical_geometry_and_inner_corner_size():
    b = board_geometry()
    assert b['TR'] == [181.0,30.0]
    assert np.linalg.norm(np.subtract(b['TL'],b['TR'])) == 151.5
    assert np.linalg.norm(np.subtract(b['TL'],b['BL'])) == 237
    p = marker_center_object_points([0,1,2,3])
    np.testing.assert_allclose(p[:,:2], [[29.5,19],[18.5,30],[40.5,30],[29.5,41]])


def test_projective_center_is_diagonal_intersection_not_corner_average():
    p = np.array([[0,0],[2,0],[3,3],[-1,3]],float)
    np.testing.assert_allclose(projective_center(p),[1,1])
    assert not np.allclose(projective_center(p),p.mean(axis=0))


def test_single_planar_view_does_not_observe_full_intrinsics():
    points=np.array([[0,0,0],[20,0,0],[20,20,0],[0,20,0]],float)
    k1=np.array([[1000,0,600],[0,1000,450],[0,0,1]],float)
    k2=np.array([[2000,0,600],[0,2000,450],[0,0,1]],float)
    rv=np.zeros(3)
    one=cv2.projectPoints(points,rv,np.array([0,0,500.]),k1,None)[0]
    two=cv2.projectPoints(points,rv,np.array([0,0,1000.]),k2,None)[0]
    np.testing.assert_allclose(one,two)
    points[:,2]=50
    one=cv2.projectPoints(points,rv,np.array([0,0,500.]),k1,None)[0]
    two=cv2.projectPoints(points,rv,np.array([0,0,1000.]),k2,None)[0]
    assert np.max(np.abs(one-two))>1


def test_joint_calibration_recovers_free_principal_and_focal_synthetic():
    xy = np.array([[x+dx,y+dy,0] for x,y in board_geometry().values()
                   for dx,dy in [(-5.5,-5.5),(5.5,-5.5),(5.5,5.5),(-5.5,5.5)]],float)
    k = np.array([[1900,0,1150],[0,1950,920],[0,0,1]],float)
    observations=[]
    for rv,t in [([.3,.2,.1],[-80,-140,650]),([.6,-.3,0],[-90,-130,600]),([-.4,.5,-.1],[-100,-130,700])]:
        uv=cv2.projectPoints(xy,np.array(rv,float),np.array(t,float),k,np.zeros(5))[0].reshape(-1,2)
        observations.append({'object_points_mm':xy.tolist(),'image_points_px':uv.tolist()})
    out=calibrate_board(observations,(2400,1800),distortion_model='pinhole')
    np.testing.assert_allclose(out['K'],k,rtol=3e-4,atol=.2)
    assert out['rms_px'] < .001


def test_calibration_rejects_insufficient_views():
    with pytest.raises(ValueError,match='three'):
        calibrate_board([], (2400,1800))


def test_three_identical_planes_do_not_create_intrinsic_observability():
    xyz=np.array([[x,y,0] for x in (0,20,40) for y in (0,20,40)],float)
    k=np.array([[1000,0,600],[0,1000,450],[0,0,1]],float)
    uv=cv2.projectPoints(xyz,np.zeros(3),np.array([0,0,500.]),k,None)[0].reshape(-1,2)
    o=dict(object_points_mm=xyz.tolist(),image_points_px=uv.tolist())
    with pytest.raises(ValueError,match='UNOBSERVABLE'):
        calibrate_board([o,o,o],(1200,900))


def test_unknown_distortion_model_fails_closed():
    with pytest.raises(ValueError,match='Unknown distortion'):
        calibrate_board([{}, {}, {}],(1200,900),'typo')


def test_same_named_changed_input_cannot_reuse_calibration(tmp_path):
    import hashlib
    obs={}
    for view in ('top','medial','lateral'):
        (tmp_path/(view+'.jpg')).write_bytes(b'original')
        obs[view]={'image_sha256':hashlib.sha256(b'original').hexdigest()}
    validate_calibration_inputs({'observations':obs},tmp_path)
    (tmp_path/'top.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError,match='CALIBRATION_INPUT_MISMATCH'):
        validate_calibration_inputs({'observations':obs},tmp_path)


def test_unfrozen_calibration_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='no frozen image hash'):
        validate_calibration_inputs({'observations':{'top':{}}},tmp_path)


def test_detects_measured_inner_chess_corners_without_black_frame_size(tmp_path):
    canvas=np.full((1188,840),255,np.uint8)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    for base,(name,(x,y)) in zip((0,20,40,60),board_geometry().items()):
        board=cv2.aruco.CharucoBoard((3,3),11.,7.,dictionary,np.array([base+i for i in range(4)],np.int32))
        image=board.generateImage((132,132),marginSize=0)
        ix=int(x*4-66);iy=int(y*4-66)
        canvas[iy:iy+132,ix:ix+132]=image
    path=tmp_path/'board.png';cv2.imwrite(str(path),canvas)
    result=detect_board(path)
    assert len(result['image_points_px'])==16
    assert result['black_frame_length_used'] is False
    assert result['aruco_black_frame_length_mm'] is None
    np.testing.assert_allclose(np.array(result['image_points_px']),np.array(result['object_points_mm'])[:,:2]*4-.5,atol=.2)


def test_unknown_marker_id_fails_closed():
    with pytest.raises(ValueError,match='Unexpected'):
        marker_center_object_points([4])


def test_degenerate_quadrilateral_fails_closed():
    with pytest.raises(ValueError,match='Degenerate'):
        projective_center([[0,0],[1,0],[2,0],[3,0]])


def test_rotated_distorted_rectification_has_exact_focus_camera_projection():
    from reconstruction.a4_first.geometry import focus_resize_pad_transform,transform_points
    k=np.array([[4710.,0,2845.],[0,4753.,1653.],[0,0,1.]])
    d=np.array([.145,-.382,0,0,0])
    rotation=np.array([[0,-1.,0],[1.,0,0],[0,0,1.]])
    a,_=focus_resize_pad_transform((1080,1920))
    f=np.sqrt(k[0,0]*k[1,1])*1920/5712
    principal=np.linalg.inv(a)@np.array([240,320,1.])
    newk=np.array([[f,0,principal[0]],[0,f,principal[1]],[0,0,1.]])
    xyz=np.array([[20,40,450],[-20,-10,400],[50,-20,500]],float)
    uv=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),k,d)[0]
    rect=cv2.undistortPoints(uv,k,d,R=rotation,P=newk).reshape(-1,2)
    transformed=transform_points(rect,a)
    expected=cv2.projectPoints(xyz,cv2.Rodrigues(rotation)[0],np.zeros(3),a@newk,None)[0].reshape(-1,2)
    np.testing.assert_allclose(transformed,expected,atol=1e-6)
    np.testing.assert_allclose((a@newk)[:2,2],[240,320])
