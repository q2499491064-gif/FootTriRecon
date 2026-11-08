"""Physical evidence from 3x3 ChArUco diamonds, without unknown marker length.

The four ArUco centres sit in the white chess squares. Their centre offsets
depend on the measured chess square (11 mm), not on the ArUco black-frame size.
They initialize a homography only. Final calibration uses subpixel-refined
black/white chess intersections (the central square has side 11 mm).
"""
from pathlib import Path
import json
import hashlib

import cv2
import numpy as np

VIEWS = ('top','medial','lateral')
GROUPS = {0:'TL',20:'TR',40:'BL',60:'BR'}
SQUARE_MM = 11.0
CENTERS = {'TL':[29.5,30.0],'TR':[181.0,30.0],
           'BL':[29.5,267.0],'BR':[181.0,267.0]}


def board_geometry():
    return {k:list(v) for k,v in CENTERS.items()}


def projective_center(corners):
    h = np.column_stack((np.asarray(corners,float).reshape(4,2),np.ones(4)))
    p = np.cross(np.cross(h[0],h[2]),np.cross(h[1],h[3]))
    if abs(p[2]) < 1e-12:
        raise ValueError('Degenerate ArUco quadrilateral')
    return p[:2]/p[2]


def marker_center_object_points(ids):
    offsets = np.array([[0,-11],[-11,0],[11,0],[0,11]],float)
    out=[]
    for raw in ids:
        base=int(raw)//20*20
        local=int(raw)-base
        if base not in GROUPS or local not in range(4):
            raise ValueError(f'Unexpected marker ID {raw}')
        out.append([*(np.array(CENTERS[GROUPS[base]])+offsets[local]),0])
    return np.array(out,float)


def independent_intrinsic_nullity():
    # IAC has six entries up to global scale; one homography contributes two
    # independent orthogonality/equal-norm equations: 5 - 2 = 3.
    return 3


def detect_board(image_path, output=None):
    rgb = cv2.imread(str(image_path))
    if rgb is None:
        raise ValueError(f'Cannot decode {image_path}')
    gray = cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    params.adaptiveThreshWinSizeMax=101
    params.adaptiveThreshWinSizeStep=10
    detector = cv2.aruco.ArucoDetector(dictionary,params)
    by_id={}
    for factor in (1.0,.75,.5):
        small=cv2.resize(gray,None,fx=factor,fy=factor) if factor!=1 else gray
        corners,ids,_=detector.detectMarkers(small)
        if ids is None:
            continue
        for raw,corner in zip(ids.ravel(),corners):
            if int(raw)//20*20 in GROUPS and int(raw)%20<4 and int(raw) not in by_id:
                by_id[int(raw)]=corner.reshape(4,2).astype(float)/factor
    ids=sorted(by_id)
    if len(ids)<6:
        raise ValueError('Fewer than six measured marker centres')
    obj=marker_center_object_points(ids)
    uv=np.array([projective_center(by_id[i]) for i in ids])
    homography,_=cv2.findHomography(obj[:,:2],uv,0)
    initial=cv2.perspectiveTransform(obj[:,:2][None].astype(float),homography)[0]
    errors=np.linalg.norm(initial-uv,axis=1)
    points=[]
    worlds=[]
    labels=[]
    quality=[]
    for base,name in GROUPS.items():
        visible=sum(base+i in by_id for i in range(4))
        if visible<2:
            continue
        center=np.array(CENTERS[name])
        xy=center+np.array([[-5.5,-5.5],[5.5,-5.5],[5.5,5.5],[-5.5,5.5]])
        seeds=cv2.perspectiveTransform(xy[None].astype(float),homography)[0]
        span=np.mean(np.linalg.norm(np.roll(seeds,-1,axis=0)-seeds,axis=1))
        window=max(3,min(25,int(span*.20)))
        refined=cv2.cornerSubPix(gray,seeds.astype(np.float32).reshape(-1,1,2),
             (window,window),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,.001)).reshape(-1,2)
        # A true chess intersection has diagonally matching quadrants. Sample
        # them in board coordinates so perspective/rotation are accounted for.
        for i,(world,seed,pixel) in enumerate(zip(xy,seeds,refined)):
            around=world+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
            sample=cv2.perspectiveTransform(around[None].astype(float),homography)[0]+pixel-seed
            values=cv2.remap(gray,sample[:,0].astype(np.float32)[None],
                sample[:,1].astype(np.float32)[None],cv2.INTER_LINEAR).ravel().astype(float)
            contrast=abs(values[0]+values[2]-values[1]-values[3])/2
            mismatch=(abs(values[0]-values[2])+abs(values[1]-values[3]))/2
            shift=float(np.linalg.norm(pixel-seed))
            accepted=contrast>35 and mismatch<contrast*.65 and shift<window*.9
            quality.append(dict(group=name,corner=i,visible_aruco=visible,
                                contrast=contrast,quadrant_mismatch=mismatch,
                                refinement_shift_px=shift,accepted=bool(accepted)))
            if accepted:
                worlds.append([*world,0.0]);points.append(pixel.tolist());labels.append(f'{name}:{i}')
    if output:
        dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
        (dest/'corner_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    if len(points)<8:
        raise ValueError(f'Insufficient real chess intersections: {len(points)}')
    final_h,_=cv2.findHomography(np.array(worlds)[:,:2],np.array(points),0)
    predicted=cv2.perspectiveTransform(np.array(worlds)[None,:,:2],final_h)[0]
    record=dict(image_path=str(Path(image_path).resolve()),image_size_wh=[rgb.shape[1],rgb.shape[0]],
        image_sha256=hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
        ids=ids,aruco_centers_px=uv.tolist(),marker_centers_mm=obj.tolist(),
        object_points_mm=worlds,image_points_px=points,labels=labels,corner_quality=quality,
        initial_homography=homography.tolist(),homography=final_h.tolist(),
        homography_rms_px=float(np.sqrt(np.mean(np.sum((predicted-points)**2,axis=1)))),
        marker_center_homography_rms_px=float(np.sqrt(np.mean(errors**2))),
        marker_dictionary='DICT_5X5_100-compatible (larger nested dictionaries also match)',
        aruco_black_frame_length_mm=None,black_frame_length_used=False,
        chess_square_mm=11.0,diamond_outer_mm=33.0,
        detection_source='decoded marker centres seed directly refined chess saddle corners')
    if output:
        dest=Path(output);dest.mkdir(parents=True,exist_ok=True)
        for label,p in zip(labels,points):
            pixel=tuple(np.rint(p).astype(int))
            cv2.circle(rgb,pixel,9,(0,0,255),2)
            cv2.putText(rgb,label,(pixel[0]+8,pixel[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
        cv2.imwrite(str(dest/'chess_corners.jpg'),rgb)
        (dest/'detection.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def validate_calibration_inputs(calibration,source):
    """Refuse stale geometry even when image names and resolutions match."""
    for view in VIEWS:
        expected=calibration['observations'][view].get('image_sha256')
        if expected is None:
            raise ValueError('Calibration has no frozen image hash; regenerate calibration')
        actual=hashlib.sha256((Path(source)/(view+'.jpg')).read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f'CALIBRATION_INPUT_MISMATCH: {view}')


def calibrate_board(observations,size_wh,distortion_model='radial1'):
    if len(observations)<3:
        raise ValueError('At least three distinct board poses are required')
    if distortion_model not in ('pinhole','radial1','radial2','brown4'):
        raise ValueError('Unknown distortion model')
    objects=[np.array(o['object_points_mm'],np.float32) for o in observations]
    pixels=[np.array(o['image_points_px'],np.float32) for o in observations]
    design=[]
    width,height=size_wh
    normalization=np.array([[1/max(size_wh),0,-width/2/max(size_wh)],
                            [0,1/max(size_wh),-height/2/max(size_wh)],[0,0,1]])
    def v(a,b):
        return np.array([a[0]*b[0],a[0]*b[1]+a[1]*b[0],a[1]*b[1],
            a[2]*b[0]+a[0]*b[2],a[2]*b[1]+a[1]*b[2],a[2]*b[2]])
    for obj,uv in zip(objects,pixels):
        if len(obj)<8 or not np.isfinite(obj).all() or not np.isfinite(uv).all():
            raise ValueError('Finite measured corners required in every view')
        h,_=cv2.findHomography(obj[:,:2],uv,0)
        h=normalization@h
        for row in (v(h[:,0],h[:,1]),v(h[:,0],h[:,0])-v(h[:,1],h[:,1])):
            design.append(row/max(np.linalg.norm(row),1e-15))
    singular=np.linalg.svd(design,compute_uv=False)
    if singular[4]/singular[0]<1e-6:
        raise ValueError('CALIBRATION_UNOBSERVABLE: insufficient distinct plane orientations')
    flags=cv2.CALIB_FIX_K3|cv2.CALIB_FIX_K4|cv2.CALIB_FIX_K5|cv2.CALIB_FIX_K6
    if distortion_model in ('pinhole','radial1','radial2'):
        flags|=cv2.CALIB_ZERO_TANGENT_DIST
    if distortion_model in ('pinhole','radial1'):
        flags|=cv2.CALIB_FIX_K2
    if distortion_model=='pinhole':
        flags|=cv2.CALIB_FIX_K1
    result=cv2.calibrateCameraExtended(objects,pixels,tuple(size_wh),None,None,flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,300,1e-10))
    rms,k,d,rv,tv,si,se,pe=result
    per_view=[]
    for obj,uv,r,t in zip(objects,pixels,rv,tv):
        projected=cv2.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
        per_view.append(dict(rvec=r.ravel().tolist(),t_mm=t.ravel().tolist(),
            R=cv2.Rodrigues(r)[0].tolist(),camera_center_mm=(-cv2.Rodrigues(r)[0].T@t).ravel().tolist(),
            errors_px=np.linalg.norm(projected-uv,axis=1).tolist(),projected_px=projected.tolist()))
    return dict(K=k.tolist(),distortion=d.ravel().tolist(),rms_px=float(rms),
                intrinsic_stddev=si.ravel().tolist(),per_view=per_view,
                per_view_rms_px=pe.ravel().tolist(),distortion_model=distortion_model,
                cv_flags=int(flags),intrinsics_source='joint measured chess-corner calibration',
                normalized_homography_design_singular_values=singular.tolist(),
                shared_intrinsics_hypothesis=True,skew_constraint=0.0,
                independent_camera_full_intrinsic_nullity=independent_intrinsic_nullity())
