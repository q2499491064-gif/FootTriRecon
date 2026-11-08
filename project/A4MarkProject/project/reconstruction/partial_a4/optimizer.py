"""Small robust bundle adjustment with explicit scale observability gates."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.optimize import least_squares
from scale.metric_transform import MetricTransform
from .geometry import (A4_CORNERS_MM, Camera, ViewEvidence, backproject_plane,
                       segment_distances, merge_overlapping_segments)


@dataclass(frozen=True)
class FitConfig:
    line_threshold_px: float = 4.
    max_line_rms_px: float = 3.
    max_scale_relative_std: float = .03
    max_leave_one_out_change: float = .05
    max_shared_a4_scale_difference: float = .05
    max_toc_degradation_px: float = 1.
    max_toc_median_px: float = 8.
    max_contact_mm: float = 4.
    camera_rotation_bound_rad: float = .08
    camera_translation_bound_fraction: float = .04
    hypotheses: int = 2500
    shortlist: int = 12
    max_nfev: int = 100
    seed: int = 17

    def __post_init__(self):
        for name,value in vars(self).items():
            if isinstance(value,bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('hypotheses','shortlist','max_nfev','seed'):
            if type(getattr(self,name)) is not int: raise ValueError(f'{name} must be an integer')


@dataclass
class FitResult:
    accepted: bool
    transform: object
    cameras: list
    diagnostics: dict
    candidate_corners_native: object = None
    assignments: list = field(default_factory=list)
    evidence_views: list = field(default_factory=list)


def _rectangle(parameters, plane, planar=False):
    if planar:
        log_s, angle, x, y = parameters
        rotation = plane.basis@cv2.Rodrigues(np.array([0.,0.,angle]))[0]
        translation = plane.origin+plane.basis@np.array([x,y,0.])
    else:
        log_s = parameters[0]
        rotation = cv2.Rodrigues(parameters[1:4])[0]
        translation = parameters[4:7]
    return np.exp(log_s)*(A4_CORNERS_MM@rotation.T)+translation, rotation, translation


def _associations(views, corners, cameras, threshold):
    associations = []
    for view,camera in zip(views,cameras):
        distances,_,_ = segment_distances(view.segments,camera.project(corners))
        edges = distances.argmin(1)
        keep = distances[np.arange(len(edges)),edges] < threshold
        if np.any(camera.depths(corners)<=0): keep[:] = False
        associations.append((np.flatnonzero(keep),edges[keep]))
    return associations


def _score(views, corners):
    score = 0.
    for view in views:
        if np.any(view.camera.depths(corners)<=0): return -1e9
        distances,_,_ = segment_distances(view.segments,view.camera.project(corners))
        if not len(distances): continue
        best = distances.min(1)
        weights = np.minimum(np.linalg.norm(np.diff(view.segments,axis=1)[:,0],axis=1),60.)
        score += np.sum(weights*np.maximum(0,1-(best/8.)**2))
    return float(score)


def _initial_hypotheses(views, plane, config):
    """RANSAC-like plane hypotheses from opposite edge offsets and a third edge.

    No assumption about which physical edge an observed fragment belongs to.
    Metric dimensions are hard constraints; native mesh size is not a scale cue.
    """
    flattened = []
    for view in views:
        xy,valid = backproject_plane(view.segments,view.camera,plane)
        flattened.extend(xy[valid])
    lines = np.asarray(flattened).reshape(-1,2,2)
    if len(lines)<3: return []
    directions = lines[:,1]-lines[:,0]
    length = np.linalg.norm(directions,axis=1)
    good = length>1e-7
    lines=lines[good]; directions=directions[good]
    if len(lines)<3: return []
    angles = np.arctan2(directions[:,1],directions[:,0])
    rng = np.random.default_rng(config.seed)
    candidates = []
    # In each basis, pick an opposite parallel pair plus one perpendicular edge.
    for _ in range(config.hypotheses):
        angle = angles[rng.integers(len(lines))]
        c,s = np.cos(angle),np.sin(angle)
        basis = np.array([[c,-s],[s,c]])
        rotated = lines@basis
        delta = rotated[:,1]-rotated[:,0]
        horizontal = abs(delta[:,1]) < .12*np.linalg.norm(delta,axis=1)
        vertical = abs(delta[:,0]) < .12*np.linalg.norm(delta,axis=1)
        h = np.flatnonzero(horizontal); v = np.flatnonzero(vertical)
        if len(h)<2 or len(v)<1: continue
        a,b = rng.choice(h,2,replace=False); d = rng.choice(v)
        offset = rotated.mean(1)
        separation = abs(offset[a,1]-offset[b,1])
        # Nearly coincident fragments do not form opposite paper edges.
        if separation < np.median(length)*.25: continue
        for width,height in ((210.,297.),(297.,210.)):
            native_per_mm = separation/height
            for sign in (-1,1):
                centre = np.array([offset[d,0]+sign*width*native_per_mm/2,
                                   (offset[a,1]+offset[b,1])/2])@basis.T
                theta = angle if width==210 else angle+np.pi/2
                p = np.array([np.log(native_per_mm),theta,*centre])
                corners,_,_ = _rectangle(p,plane,True)
                score = _score(views,corners)
                candidates.append((score,p))
    candidates.sort(key=lambda x:-x[0])
    selected = []
    for score,p in candidates:
        if score<=0: break
        # Keep competing scales in the shortlist rather than crowding it with
        # translations/symmetries of the strongest rectangle.
        if any(abs(p[0]-q[0])<.025 for _,q in selected): continue
        selected.append((score,p))
        if len(selected)>=config.shortlist: break
    return selected


def _line_residual(views, cameras, corners, assignments):
    values=[]
    for view,camera,(indices,edges) in zip(views,cameras,assignments):
        _,normal,overrun = segment_distances(view.segments[indices],camera.project(corners))
        n = len(indices)
        # Endpoint errors: both must match one finite physical edge.
        values.extend(normal[np.arange(n),edges].ravel())
        values.extend(overrun[np.arange(n),edges].ravel())
    return np.asarray(values)


def _support(views, associations):
    all_edges = set()
    per_view = {}
    for view,(indices,edges) in zip(views,associations):
        all_edges.update(edges.tolist())
        per_view[view.name]={'segments':len(indices),'edges':sorted(set(edges.tolist()))}
    valid_views=sum(v['segments']>=2 and len(v['edges'])>=2 for v in per_view.values())
    opposite = {0,2}<=all_edges or {1,3}<=all_edges
    return valid_views>=2 and len(all_edges)>=3 and opposite,per_view


def _numeric_jacobian(fun, x):
    columns=[]
    for i in range(len(x)):
        step=1e-5 if i==0 else 1e-6
        a=x.copy();b=x.copy();a[i]+=step;b[i]-=step
        columns.append((fun(a)-fun(b))/(2*step))
    return np.column_stack(columns)


def _correct_camera(camera, correction):
    """Apply an axis-angle rotation and explicit world camera-centre shift."""
    delta=np.asarray(correction,dtype=float)
    if delta.shape!=(6,) or not np.isfinite(delta).all():
        raise ValueError('Camera correction must be a finite 6-vector')
    rotation=cv2.Rodrigues(delta[:3])[0]@camera.R
    centre=-camera.R.T@camera.t+delta[3:]
    return Camera(camera.K,rotation,-rotation@centre,camera.size_wh)


def _lower_envelope_sample(vertices, plane, maximum=2400):
    """Return low vertices independently of mesh topology ordering."""
    points=np.asarray(vertices,dtype=float)
    count=min(len(points),max(600,min(maximum,len(points)//20)))
    heights=(points-plane.origin)@plane.basis[:,2]
    return points[np.argpartition(heights,count-1)[:count]]


def _contact_envelope_heights_mm(vertices,plane,translation,normal,native_per_mm):
    """Measure actual heel/forefoot lower support against the A4 plane.

    A plane fitted to a broad sole patch is an initializer, not a statement
    that every toe/arch vertex must touch the sheet.  Evaluate the lowest 1%
    independently in the two longitudinal support zones; the all-vertex
    penetration check below still prevents selecting a few convenient points
    while the rest of the mesh passes through the paper.
    """
    points=np.asarray(vertices,dtype=float)
    planar=(points-plane.origin)@plane.basis[:,:2]
    centred=planar-np.median(planar,axis=0)
    covariance=centred.T@centred/max(len(centred)-1,1)
    longitudinal=np.linalg.eigh(covariance)[1][:,-1]
    along=centred@longitudinal
    heights=(points-translation)@normal/native_per_mm
    selected=[]
    for lower,upper in ((0.,.25),(.65,.92)):
        lo,hi=np.quantile(along,[lower,upper])
        indices=np.flatnonzero((along>=lo)&(along<=hi))
        if len(indices)<12:
            raise ValueError('Insufficient heel/forefoot contact support')
        # Keep the lowest 1% envelope.  On the 44k-vertex FIND mesh this still
        # retains more than one hundred samples per support zone, while 5%
        # reaches well above the plantar skin on the rounded heel.  A fixed
        # minimum of twelve vertices diluted sparse-but-valid fixtures with
        # unrelated elevated surface points; two points are sufficient there.
        count=max(2,int(np.ceil(len(indices)*.01)))
        selected.extend(indices[np.argsort(heights[indices])[:count]])
    return heights[np.unique(selected)]


def fit_partial_a4(
    views, vertices, plane, config=None, *, camera_corrections_enabled=True,
    shared_a4_native_per_mm=None, shared_a4_scale_prior_log_sigma=None,
):
    config = config or FitConfig()
    vertices=np.asarray(vertices,dtype=float)
    if len(views)!=3 or len({v.name for v in views})!=3:
        raise ValueError('Exactly three distinct views required')
    if vertices.ndim!=2 or vertices.shape[1]!=3 or not np.isfinite(vertices).all():
        raise ValueError('Finite native mesh vertices required')
    original_counts={view.name:len(view.segments) for view in views}
    views=[ViewEvidence(view.name,view.camera,merge_overlapping_segments(view.segments),
                        view.object_points,view.image_points) for view in views]
    cameras=[v.camera for v in views]
    diag={'schema_version':'partial-a4-1','SCALE_STATUS':'UNAVAILABLE',
          'METRIC_MEASUREMENTS':'DISABLED','method':'partial_a4_joint_sim3',
          'optimizer':'scipy_least_squares_trf_soft_l1','intrinsics':'fixed',
          'find_parameters':'frozen','accuracy_claim':'NONE',
          'thresholds':vars(config).copy(),'reasons':[]}
    diag['camera_corrections_enabled']=bool(camera_corrections_enabled)
    if shared_a4_native_per_mm is not None:
        shared_a4_native_per_mm=float(shared_a4_native_per_mm)
        if not np.isfinite(shared_a4_native_per_mm) or shared_a4_native_per_mm<=0:
            raise ValueError('Shared A4 scale must be finite and positive')
        if shared_a4_scale_prior_log_sigma is not None:
            shared_a4_scale_prior_log_sigma=float(shared_a4_scale_prior_log_sigma)
            if (not np.isfinite(shared_a4_scale_prior_log_sigma)
                    or shared_a4_scale_prior_log_sigma<=0):
                raise ValueError('Shared A4 scale prior sigma must be finite and positive')
        diag['shared_a4_scale_prior']={
            'native_per_mm':shared_a4_native_per_mm,
            'source':'accepted_common_plane_board_long_side_native/297_mm',
            'used_for_candidate_disambiguation':True,
            'used_for_joint_optimization':shared_a4_scale_prior_log_sigma is not None,
            'log_sigma':shared_a4_scale_prior_log_sigma,
            'foot_dimensions_consumed':False,
        }
    elif shared_a4_scale_prior_log_sigma is not None:
        raise ValueError('Shared A4 scale prior sigma requires a shared A4 scale')
    diag['line_evidence_counts']={v.name:{'input':original_counts[v.name],
                                        'unique_visible_fragments':len(v.segments)} for v in views}
    def failure(reason,corners=None,assignments=None):
        diag['reasons'].append(reason)
        return FitResult(False,None,cameras,diag,corners,assignments or [],views)
    hypotheses=_initial_hypotheses(views,plane,config)
    diag['initial_hypotheses']=len(hypotheses)
    if not hypotheses: return failure('INSUFFICIENT_A4_GEOMETRY')
    refined=[]
    for _,p in hypotheses:
        for threshold in (10.,6.,config.line_threshold_px):
            corners,_,_=_rectangle(p,plane,True)
            assignments=_associations(views,corners,cameras,threshold)
            if sum(len(a[0]) for a in assignments)<3: break
            initial=p.copy()
            extent=np.exp(p[0])*297
            lower=initial-np.array([.5,.3,extent*.5,extent*.5])
            upper=initial+np.array([.5,.3,extent*.5,extent*.5])
            fit=least_squares(lambda q:_line_residual(views,cameras,_rectangle(q,plane,True)[0],assignments),
                              p,bounds=(lower,upper),loss='soft_l1',f_scale=2.,x_scale='jac',
                              max_nfev=config.max_nfev)
            p=fit.x
        corners,rotation,translation=_rectangle(p,plane,True)
        assignments=_associations(views,corners,cameras,config.line_threshold_px)
        if _support(views,assignments)[0]:
            refined.append((_score(views,corners),p,corners,rotation,translation,assignments))
    if not refined: return failure('INSUFFICIENT_A4_GEOMETRY',_rectangle(hypotheses[0][1],plane,True)[0])
    if shared_a4_native_per_mm is None:
        refined.sort(key=lambda x:-x[0])
    else:
        # The common-plane initializer fixed the physical A4 long edge to a
        # recorded native length.  Use that independent scale observation to
        # select among image-line hypotheses; line, LOVO, TOC and contact gates
        # below remain mandatory and the optimizer still estimates the final
        # scale rather than forcing it to this value.
        refined.sort(
            key=lambda item:(
                abs(np.exp(item[1][0])/shared_a4_native_per_mm-1.0),
                -item[0],
            )
        )
    score,p,corners,rotation,translation,assignments=refined[0]
    diag['competing_scales_native_per_mm']=[float(np.exp(item[1][0])) for item in refined]
    # Raw support length favors larger distractor rectangles. Any independently
    # supported, accurate alternative scale is a real ambiguity, even if shorter.
    def line_rms(board,assoc):
        errors=_line_residual(views,[v.camera for v in views],board,assoc)
        return float(np.sqrt(np.sum(errors**2)/max(1,len(errors)/2)))
    best_count=sum(len(a[0]) for a in assignments)
    diag['alternative_support']=[{'native_per_mm':float(np.exp(item[1][0])),
                                 'segments':sum(len(a[0]) for a in item[5]),
                                 'line_rms_px':line_rms(item[2],item[5])} for item in refined]
    ambiguous=(
        shared_a4_native_per_mm is None
        and any(abs(np.exp(item[1][0]-p[0])-1)>.05
                and sum(len(a[0]) for a in item[5])>=.9*best_count
                and line_rms(item[2],item[5])<=config.max_line_rms_px
                for item in refined[1:])
    )
    extent=float(np.exp(p[0])*297)
    x0=np.r_[p[0],cv2.Rodrigues(rotation)[0].ravel(),translation,np.zeros(18)]
    correction_bound=config.camera_translation_bound_fraction*extent
    camera_limits=(
        np.tile(
            np.r_[
                np.full(3, config.camera_rotation_bound_rad),
                np.full(3, correction_bound),
            ],
            3,
        )
        if camera_corrections_enabled
        else np.full(18, 1e-12)
    )
    limits=np.r_[.35,np.full(3,.3),np.full(3,.35*extent),camera_limits]
    lower=x0-limits;upper=x0+limits
    # Constrain the actual lower envelope, not vertices selected by topology
    # index.  FIND vertex order is unrelated to height; the former uniform-index
    # sample could miss a compact toe/forefoot patch penetrating the paper.
    mesh_sample=_lower_envelope_sample(vertices,plane)
    baseline=[float(np.median(np.linalg.norm(c.project(v.object_points)-v.image_points,axis=1)))
              for v,c in zip(views,cameras)]

    def unpack(x):
        board,r,t=_rectangle(x,plane)
        updated=[]
        for i,camera in enumerate(cameras):
            d=x[7+i*6:13+i*6]
            # Parameterize translation as a world-space camera-centre shift.
            # Adding directly to ``t`` while left-multiplying ``R`` silently
            # moves the centre by R^T dR^T t, allowing a nominally small angle
            # correction to create a very large camera displacement.
            updated.append(_correct_camera(camera,d))
        return board,r,t,updated

    def residual(x,active=(0,1,2),priors=True,associations_override=None):
        board,r,t,updated=unpack(x)
        ids=list(active)
        active_associations=assignments if associations_override is None else associations_override
        values=list(_line_residual([views[i] for i in ids],[updated[i] for i in ids],board,
                                   [active_associations[i] for i in ids])/2.)
        for i in ids:
            v=views[i];c=updated[i]
            # Balance dense TOC against sparse paper edges independently of sample count.
            factor=np.sqrt(80./len(v.object_points))/3.
            values.extend(((c.project(v.object_points)-v.image_points)*factor).ravel())
        if priors:
            s=np.exp(x[0])
            contact=(plane.contact_points-t)@r[:,2]/s
            heights=(mesh_sample-t)@r[:,2]/s
            # The A4 and the plantar support are the same physical plane.  The
            # former 1/2 multiplier made hundreds of independent heel/
            # forefoot samples weaker than a handful of noisy image fragments,
            # allowing a visibly tilted but low-line-error paper pose.  Keep
            # sample-count normalization, but give contact its natural unit
            # weight.  The unchanged line/TOC/contact acceptance gates still
            # reject any compromise that degrades image evidence.
            values.extend(contact/np.sqrt(len(contact)/8))
            values.extend(np.minimum(heights,0)/np.sqrt(len(heights)/40))
            if shared_a4_scale_prior_log_sigma is not None:
                # The common-plane camera initializer observes the same
                # physical 297 mm long edge in every image.  Split the scalar
                # log-scale residual so the global soft-L1 loss does not
                # accidentally suppress an otherwise high-confidence metric
                # observation merely because the line-only initializer is a
                # few percent away.  This remains disabled for inferred or
                # repaired paper corners.
                pieces=36
                scale_residual=(
                    (x[0]-np.log(shared_a4_native_per_mm))
                    / shared_a4_scale_prior_log_sigma
                    / np.sqrt(pieces)
                )
                values.extend(np.full(pieces,scale_residual))
            for i in range(3):
                d=x[7+i*6:13+i*6]
                values.extend(d[:3]/.02)
                values.extend(d[3:]/(extent*.01))
        return np.asarray(values)

    joint_assignments=assignments
    optimized=least_squares(lambda q:residual(q,associations_override=joint_assignments),
                            x0,bounds=(lower,upper),loss='soft_l1',f_scale=1.,
                            x_scale='jac',max_nfev=config.max_nfev)
    x=optimized.x
    # Camera corrections can move a projected edge far enough that the best
    # finite-edge association changes.  Alternate a bounded number of times so
    # diagnostics and the accepted solution describe the same correspondences.
    for _ in range(2):
        current_corners,_,_,current_cameras=unpack(x)
        updated_assignments=_associations(views,current_corners,current_cameras,
                                          config.line_threshold_px)
        unchanged=all(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
                      for a,b in zip(joint_assignments,updated_assignments))
        joint_assignments=updated_assignments
        if unchanged: break
        optimized=least_squares(
            lambda q:residual(q,associations_override=joint_assignments),x,
            bounds=(lower,upper),loss='soft_l1',f_scale=1.,x_scale='jac',
            max_nfev=config.max_nfev)
        x=optimized.x
    corners,rotation,translation,optimized_cameras=unpack(x)
    final_assignments=_associations(views,corners,optimized_cameras,config.line_threshold_px)
    support,per_view=_support(views,final_assignments)
    line_errors=_line_residual(views,optimized_cameras,corners,final_assignments)
    line_rms=float(np.sqrt(np.sum(line_errors**2)/max(1,len(line_errors)/2)))
    final_toc=[float(np.median(np.linalg.norm(c.project(v.object_points)-v.image_points,axis=1)))
               for c,v in zip(optimized_cameras,views)]
    # Profile log-scale against ALL nuisance columns using only image observations.
    # Contact/camera priors cannot manufacture scale information.
    data_jac=_numeric_jacobian(
        lambda q:residual(q,priors=False,associations_override=final_assignments),x)
    nuisance=data_jac[:,1:]
    scale_column=data_jac[:,0]
    remainder=scale_column-nuisance@np.linalg.lstsq(nuisance,scale_column,rcond=1e-7)[0]
    information=float(np.linalg.norm(remainder))
    relative_std=float(1./information) if information>1e-8 else None
    changes=[]; jackknife=[]
    for omitted in range(3):
        active=tuple(i for i in range(3) if i!=omitted)
        loo_assignments=final_assignments
        fit=least_squares(
                          lambda q:residual(q,active,associations_override=loo_assignments),
                          x,bounds=(lower,upper),
                          loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=config.max_nfev)
        # Reassociate against the leave-one-view-out solution before deciding
        # whether that pair actually supports its reported scale.
        for _ in range(2):
            loo_corners,_,_,loo_cameras=unpack(fit.x)
            updated_assignments=_associations(views,loo_corners,loo_cameras,
                                              config.line_threshold_px)
            unchanged=all(np.array_equal(loo_assignments[i][0],updated_assignments[i][0])
                          and np.array_equal(loo_assignments[i][1],updated_assignments[i][1])
                          for i in active)
            loo_assignments=updated_assignments
            if unchanged: break
            fit=least_squares(
                lambda q:residual(q,active,associations_override=loo_assignments),
                fit.x,bounds=(lower,upper),loss='soft_l1',f_scale=1.,x_scale='jac',
                max_nfev=config.max_nfev)
        loo_corners,_,_,loo_cameras=unpack(fit.x)
        loo_assignments=_associations(views,loo_corners,loo_cameras,
                                      config.line_threshold_px)
        has_support,_=_support([views[i] for i in active],
                               [loo_assignments[i] for i in active])
        loo_mm_per_native=float(np.exp(-fit.x[0]))
        signed_change=float(loo_mm_per_native/np.exp(-x[0])-1.0)
        change=abs(signed_change)
        changes.append(change)
        jackknife.append({'omitted_view':views[omitted].name,
                          'candidate_mm_per_native_unit':loo_mm_per_native,
                          'signed_relative_scale_change':signed_change,
                          'relative_scale_change':change,
                          'support':has_support,'converged':bool(fit.success)})
    contact_mm=_contact_envelope_heights_mm(
        vertices,plane,translation,rotation[:,2],np.exp(x[0])
    )
    height_mm=(vertices-translation)@rotation[:,2]/np.exp(x[0])
    contact_rms=float(np.sqrt(np.mean(contact_mm**2)))
    penetration=float(max(0,-height_mm.min()))
    positive=all(np.all(c.depths(corners)>0) and np.mean(c.depths(v.object_points)>0)>.99
                 for c,v in zip(optimized_cameras,views))
    diag.update(converged=bool(optimized.success),line_rms_px=line_rms,support=per_view,
                toc_median_before_px=baseline,toc_median_after_px=final_toc,
                scale_relative_std=relative_std,scale_uncertainty_scope='conditional on fixed intrinsics, mesh and associations',
                leave_one_view_out=jackknife,leave_one_view_out_max_relative_change=max(changes),
                contact_rms_mm=contact_rms,max_penetration_mm=penetration,
                contact_evaluation='heel_and_forefoot_lowest_1pct_against_a4_plane',
                contact_evaluation_vertex_count=len(contact_mm),
                positive_depth=positive,ambiguous_scale=ambiguous,
                candidate_mm_per_native_unit=float(np.exp(-x[0])),
                camera_correction_parameterization='axis_angle_rad_and_world_camera_center_delta_native',
                camera_corrections=x[7:].reshape(3,6).tolist())
    shared_scale_difference=(
        None if shared_a4_native_per_mm is None
        else float(abs(np.exp(x[0])/shared_a4_native_per_mm-1.0))
    )
    diag['shared_a4_scale_relative_difference']=shared_scale_difference
    gates={'OPTIMIZER_DID_NOT_CONVERGE':optimized.success,
           'INSUFFICIENT_A4_GEOMETRY':support,'A4_LINE_RESIDUAL_HIGH':line_rms<=config.max_line_rms_px,
           'AMBIGUOUS_A4_SCALE':not ambiguous,'INVALID_DEPTH':positive,
           'TOC_REPROJECTION_DEGRADED':all(b<=a+config.max_toc_degradation_px and b<=config.max_toc_median_px
                                         for a,b in zip(baseline,final_toc)),
           'SCALE_UNOBSERVABLE':relative_std is not None and relative_std<=config.max_scale_relative_std,
           'VIEW_SCALE_INCONSISTENT':max(changes)<=config.max_leave_one_out_change and all(j['support'] and j['converged'] for j in jackknife),
           'SHARED_A4_SCALE_INCONSISTENT':(
               shared_scale_difference is None
               or shared_scale_difference<=config.max_shared_a4_scale_difference
           ),
           'PLANTAR_CONTACT_INCONSISTENT':contact_rms<=config.max_contact_mm and penetration<=config.max_contact_mm,
           'CAMERA_CORRECTION_AT_BOUND':(
               not camera_corrections_enabled
               or bool(np.all(abs(x[7:])<limits[7:]*.98))
           )}
    diag['reasons']=[name for name,passed in gates.items() if not passed]
    accepted=not diag['reasons']
    transform=None
    if accepted:
        diag.update(SCALE_STATUS='AVAILABLE',METRIC_MEASUREMENTS='ENABLED')
        s=np.exp(-x[0])
        transform=MetricTransform('find_native','a4_centered',s,rotation.T,
                                  -s*rotation.T@translation,'model_unit','mm',
                                  'partial_a4_joint_sim3',{'scale_origin':'visible_blank_A4_210x297_mm',
                                  'shape_frozen':True,'intrinsics_fixed':True},
                                  residuals={'line_rms_px':line_rms,'conditional_relative_scale_std':relative_std})
    return FitResult(accepted,transform,optimized_cameras,diag,corners,final_assignments,views)
