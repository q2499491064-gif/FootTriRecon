"""Observed RGB boundaries, separated from a learned mask's internal cuts.

These are image constraints, not a planar foot-length measurement. A mask
edge crossing uniform skin is not an observed occluding contour of the foot.
All camera translations are converted with the recorded board normalization.
"""
import cv2
import numpy as np


def _sample(image,points):
    return cv2.remap(image,points[:,0].astype(np.float32)[None],
                     points[:,1].astype(np.float32)[None],cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[0].astype(float)


def extract_external_contour_legacy(rgb,mask):
    rgb=np.asarray(rgb);mask=np.asarray(mask)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or mask.shape!=rgb.shape[:2]:
        raise ValueError('Aligned RGB and mask images are required')
    contours,_=cv2.findContours((mask>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:raise ValueError('Empty foot mask')
    points=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
    tangent=np.roll(points,-2,axis=0)-np.roll(points,2,axis=0)
    norm=np.linalg.norm(tangent,axis=1)
    normal=np.column_stack([-tangent[:,1],tangent[:,0]])/np.maximum(norm[:,None],1e-8)
    lab=cv2.cvtColor(rgb.astype(np.uint8),cv2.COLOR_RGB2LAB)
    # The 4 px band is image search support, not a physical foot parameter.
    contrast=np.linalg.norm(_sample(lab,points+normal*4)-_sample(lab,points-normal*4),axis=1)
    threshold,_=cv2.threshold(np.clip(contrast,0,255).astype(np.uint8),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    accepted=(contrast>max(1.,threshold))&(norm>0)
    offsets=np.arange(-4.,4.001,.25)
    strength=np.stack([np.linalg.norm(_sample(lab,points+normal*(s+.5))-
                                      _sample(lab,points+normal*(s-.5)),axis=1)
                       for s in offsets],axis=1)
    peaks=strength.max(axis=1)
    near_peak=strength>=np.maximum(peaks[:,None]*.98,1e-8)
    shift=np.sum(near_peak*offsets,axis=1)/np.maximum(near_peak.sum(axis=1),1)
    refined=points+normal*shift[:,None]
    return dict(points_px=refined[accepted],normals_px=normal[accepted],
                original_contour_px=points,accepted=accepted,contrast=contrast,
                otsu_contrast_threshold=float(threshold),pixel_search_radius=4.,
                semantic_status='RGB_SUPPORTED_EXTERNAL_EDGES_ONLY',
                internally_cut_boundary_used=False)


def extract_external_contour(rgb,mask,paper_mask=None):
    """Fit a chromatic change point, preserving weak skin/paper borders.

    Intensity alone may select the cast shadow. The local a/b profile supplies
    the edge when it has at least two Lab code values of contrast; otherwise
    achromatic edges use L. All thresholds are image-processing choices.
    The 12 px search accommodates a mask that contains the paper shadow.
    """
    legacy=extract_external_contour_legacy(rgb,mask)
    points=legacy['original_contour_px']
    tangent=np.roll(points,-2,axis=0)-np.roll(points,2,axis=0)
    norm=np.linalg.norm(tangent,axis=1)
    normal=np.column_stack([-tangent[:,1],tangent[:,0]])/np.maximum(norm[:,None],1e-8)
    lab=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2LAB)
    offsets=np.arange(-12.,12.001,.25)
    profiles=np.stack([_sample(lab,points+normal*s) for s in offsets],axis=1)
    inward=np.median(profiles[:,:13],axis=1);outward=np.median(profiles[:,-13:],axis=1)
    chroma=np.linalg.norm(inward[:,1:]-outward[:,1:],axis=1)
    chromatic=chroma>2.
    contrast=np.where(chromatic,chroma,np.abs(inward[:,0]-outward[:,0]))
    log=np.log1p(contrast);scale=255./max(log.max(),1.)
    threshold,_=cv2.threshold(np.clip(log*scale,0,255).astype(np.uint8),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    raw_threshold=np.expm1(threshold/scale)
    selected=profiles.copy();selected[chromatic,:,0]=0;selected[~chromatic,:,1:]=0
    cumulative=np.cumsum(selected,axis=1);square=np.cumsum((selected**2).sum(2),axis=1)
    candidates=np.arange(2,len(offsets)-2)
    left_sum=cumulative[:,candidates-1];right_sum=cumulative[:,-1,None]-left_sum
    left_cost=square[:,candidates-1]-(left_sum**2).sum(2)/candidates[None]
    right_cost=square[:,-1,None]-square[:,candidates-1]-(right_sum**2).sum(2)/(len(offsets)-candidates)[None]
    costs=np.maximum(0.,left_cost+right_cost)
    best=costs.argmin(1);split=candidates[best]
    shift=(offsets[split-1]+offsets[split])/2
    # Reject a uniform internal cut. The global threshold is applied to the
    # compressed chromatic contrast, not dominated by strong toe intensities.
    accepted=(contrast>max(1.,raw_threshold))&(norm>0)
    # A change within skin is still not an external boundary. Estimate the
    # actual paper's chromatic distribution from visible background pixels.
    if paper_mask is None:
        paper_mask=np.zeros(mask.shape,np.uint8)
        low=np.maximum(0,np.floor(points.min(0)-16).astype(int));high=np.minimum(np.array(mask.shape[::-1])-1,np.ceil(points.max(0)+16).astype(int))
        cv2.rectangle(paper_mask,tuple(low),tuple(high),1,-1)
    else:
        paper_mask=np.asarray(paper_mask,np.uint8)
        if paper_mask.shape!=mask.shape:raise ValueError('Paper support/mask alignment required')
    exterior=(paper_mask>0)&(cv2.dilate((np.asarray(mask)>0).astype(np.uint8),np.ones((25,25),np.uint8))==0)
    if exterior.sum()<20:exterior=(paper_mask>0)&(np.asarray(mask)==0)
    if exterior.sum()<20:raise ValueError('Insufficient actual background color support')
    background=lab[exterior,1:].astype(float)
    bg_median=np.median(background,axis=0)
    bg_sigma=np.maximum(2.,1.4826*np.median(np.abs(background-bg_median),axis=0))
    # Visible paper may contain several illumination/shadow color modes.
    # Preserve its empirical palette rather than fitting a single Gaussian.
    # The dominant a-channel band removes skin contamination beyond a mask cut.
    neutral=np.abs(background[:,0]-bg_median[0])<=3.*bg_sigma[0]
    palette=np.unique(background[neutral],axis=0)
    if len(palette)==0:raise ValueError('No supported paper chroma palette')
    color_distance=np.linalg.norm(outward[:,None,1:]-palette[None],axis=2).min(1)
    outside_is_paper=color_distance<=3.
    accepted&=outside_is_paper
    refined=points+normal*shift[:,None]
    return dict(points_px=refined[accepted],normals_px=normal[accepted],
        original_contour_px=points,accepted=accepted,contrast=contrast,
        otsu_contrast_threshold=float(raw_threshold),pixel_search_radius=12.,
        semantic_status='LOCALLY_RGB_SUPPORTED_CHANGE_POINTS; not independent anatomical annotations',
        internally_cut_boundary_used=False,profile_method='Lab_chroma_change_point_log_contrast',
        chromatic_profile_fraction=float(chromatic.mean()),
        legacy_accepted_count=int(legacy['accepted'].sum()),refined_contour_px=refined,
        background_chroma_median=bg_median.tolist(),background_chroma_robust_sigma=bg_sigma.tolist(),
        outside_paper_color_supported=outside_is_paper,
        background_model='empirical_chroma_palette',palette_match_radius_lab_codes=3.,
        palette_color_count=int(len(palette)))


def project_mm(points,camera):
    points=np.asarray(points,float)
    rotation=np.asarray(camera['rotation'],float)
    translation=np.asarray(camera['translation'],float)*camera.get('native_to_mm',297.)
    k=np.asarray(camera['K'],float)
    camera_points=points@rotation.T+translation
    if np.any(camera_points[:,2]<=0):raise ValueError('Points behind the measured camera')
    uv=camera_points[:,:2]/camera_points[:,2,None]@k[:2,:2].T+k[:2,2]
    return uv,camera_points[:,2]


def projected_a4_region(camera,shape=(640,480)):
    """Measured 210 x 297 mm paper footprint supplies background pixels only."""
    xyz=np.array([[-105,-148.5,0],[105,-148.5,0],[105,148.5,0],[-105,148.5,0]])
    uv,_=project_mm(xyz,camera);region=np.zeros(shape,np.uint8)
    cv2.fillConvexPoly(region,np.rint(uv).astype(np.int32),1)
    return region


def transform_in_foot_frame(points,parameters,basis,pivot):
    p=np.asarray(parameters,float);basis=np.asarray(basis,float)
    if p.shape!=(9,) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-7):
        raise ValueError('Nine parameters and an orthonormal foot frame required')
    scaled=((np.asarray(points,float)-pivot)@basis)*np.exp(p[:3])
    return scaled@basis.T@cv2.Rodrigues(p[3:6])[0].T+pivot+p[6:]
