"""Explicit OpenCV cameras and centered A4 geometry (row-array storage)."""
from dataclasses import dataclass
import numpy as np

A4_CORNERS_MM = np.array([[-105., -148.5, 0], [105., -148.5, 0],
                          [105., 148.5, 0], [-105., 148.5, 0]])


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return array


def merge_overlapping_segments(segments, tolerance_px=.75):
    """Union overlapping collinear detections without filling invisible gaps.

    Keep the first observed supporting line; duplicates, reversed endpoints and
    subpixel parallel repeats provide no independent measurement information.
    """
    lines=np.asarray(segments,dtype=float)
    if lines.shape!=(len(lines),2,2) or not np.isfinite(lines).all():
        raise ValueError('Line segments must be finite N x 2 x 2')
    merged=[]
    for line in lines:
        candidate=line.copy()
        if np.linalg.norm(candidate[1]-candidate[0])<1e-6:
            raise ValueError('Zero length line segment')
        index=0
        while index<len(merged):
            anchor=merged[index]
            direction=anchor[1]-anchor[0]
            length=np.linalg.norm(direction);direction/=length
            delta=candidate-anchor[0]
            normal=np.array([-direction[1],direction[0]])
            along=delta@direction
            other=candidate[1]-candidate[0];other/=np.linalg.norm(other)
            parallel=abs(other@direction)>np.cos(np.deg2rad(2))
            overlaps=along.max()>=0 and along.min()<=length
            if parallel and overlaps and np.max(abs(delta@normal))<=tolerance_px:
                start=min(0.,along.min());end=max(length,along.max())
                candidate=anchor[0]+np.array([start,end])[:,None]*direction
                merged.pop(index)
                # The union can bridge two previously separate overlapping
                # observations. Rescan; a true gap is never filled.
                index=0
            else:
                index+=1
        merged.append(candidate)
    return np.asarray(merged,dtype=float).reshape(-1,2,2)


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    size_wh: tuple

    def __post_init__(self):
        self.K = finite_array(self.K, (3, 3), 'K')
        self.R = finite_array(self.R, (3, 3), 'R')
        self.t = finite_array(self.t, (3,), 't')
        if not np.allclose(self.R.T@self.R, np.eye(3), atol=1e-6) or np.linalg.det(self.R) < .999:
            raise ValueError('Camera requires a proper rotation')
        if self.K[0,0] <= 0 or self.K[1,1] <= 0 or not np.allclose(self.K[2], [0,0,1]):
            raise ValueError('Camera requires positive focal lengths and pinhole K')
        if len(self.size_wh) != 2 or min(self.size_wh) <= 0:
            raise ValueError('Camera image size must be positive')

    def project(self, points):
        xyz = np.asarray(points)@self.R.T + self.t
        pixel = xyz@self.K.T
        # Cheirality is checked separately; keep residual dimensions fixed.
        return pixel[..., :2] / np.maximum(xyz[..., 2:], 1e-9)

    def depths(self, points):
        return (np.asarray(points)@self.R.T+self.t)[...,2]


@dataclass
class ViewEvidence:
    name: str
    camera: Camera
    segments: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray

    def __post_init__(self):
        self.segments = np.asarray(self.segments, dtype=float).reshape(-1,2,2)
        self.object_points = np.asarray(self.object_points, dtype=float).reshape(-1,3)
        self.image_points = np.asarray(self.image_points, dtype=float).reshape(-1,2)
        if len(self.image_points) != len(self.object_points) or len(self.object_points) < 6:
            raise ValueError('Each view requires at least six aligned TOC correspondences')
        if not all(np.isfinite(a).all() for a in (self.segments,self.object_points,self.image_points)):
            raise ValueError('Evidence must be finite')
        if len(self.segments) and np.any(np.linalg.norm(np.diff(self.segments,axis=1),axis=2) < 1e-6):
            raise ValueError('Zero length line segment')


@dataclass
class PlantarPlane:
    origin: np.ndarray
    basis: np.ndarray  # columns: two plane axes and upward normal
    contact_points: np.ndarray

    def __post_init__(self):
        self.origin = finite_array(self.origin, (3,), 'plane origin')
        self.basis = finite_array(self.basis, (3,3), 'plane basis')
        self.contact_points = np.asarray(self.contact_points, dtype=float).reshape(-1,3)
        if (not np.allclose(self.basis.T@self.basis,np.eye(3),atol=1e-6)
                or np.linalg.det(self.basis) < .999 or len(self.contact_points)<3
                or not np.isfinite(self.contact_points).all()):
            raise ValueError('Invalid plantar plane')


def initialize_plantar_plane(vertices, sole_indices):
    """Fit lower heel/forefoot patches, never flatten the entire arch."""
    vertices = np.asarray(vertices, dtype=float)
    indices = np.asarray(sole_indices)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices)<12
            or indices.min()<0 or indices.max()>=len(vertices)):
        raise ValueError('Valid mesh and topology-aligned sole indices required')
    sole = vertices[indices]
    origin = np.median(sole,axis=0)
    _, singular, axes = np.linalg.svd(sole-origin,full_matrices=False)
    if singular[1] < singular[0]*.02:
        raise ValueError('Plantar support is collinear')
    normal = axes[-1]
    if (vertices.mean(0)-origin)@normal < 0:
        normal = -normal
    long_axis = axes[0]
    height = (sole-origin)@normal
    along = (sole-origin)@long_axis
    # Both longitudinal ends cover heel/forefoot regardless of PCA sign.
    contacts = []
    for lo,hi in ((0,.25),(.65,.92)):
        patch = (along >= np.quantile(along,lo)) & (along <= np.quantile(along,hi))
        cutoff = np.quantile(height[patch], .2)
        contacts.extend(np.flatnonzero(patch & (height <= cutoff+1e-8)))
    contact = sole[np.unique(contacts)]
    for _ in range(3):
        origin = contact.mean(0)
        _, _, axes = np.linalg.svd(contact-origin,full_matrices=False)
        n = axes[-1]
        if n@normal < 0: n = -n
        residual = np.abs((contact-origin)@n)
        keep = residual <= max(np.quantile(residual,.85), 1e-8)
        if keep.sum() >= 6: contact = contact[keep]
        normal = n
    x = long_axis-normal*(long_axis@normal); x /= np.linalg.norm(x)
    return PlantarPlane(origin,np.column_stack([x,np.cross(normal,x),normal]),contact)


def transform_camera(camera, transform):
    rotation = camera.R@transform.rotation_3x3.T
    translation = transform.scale*camera.t-rotation@transform.translation
    return Camera(camera.K.copy(),rotation,translation,camera.size_wh)


def backproject_plane(segments, camera, plane):
    pixel = np.concatenate([segments,np.ones((*segments.shape[:-1],1))],axis=-1)
    rays = pixel@np.linalg.inv(camera.K).T@camera.R
    centre = -camera.R.T@camera.t
    denominator = rays@plane.basis[:,2]
    valid = np.all(np.abs(denominator)>1e-7,axis=1)
    distance = ((plane.origin-centre)@plane.basis[:,2])/np.where(abs(denominator)>1e-7,denominator,1)
    valid &= np.all(distance>0,axis=1)
    xyz = centre+rays*distance[...,None]
    return ((xyz-plane.origin)@plane.basis)[...,:2], valid


def segment_distances(observed, projected_corners):
    """Distances to finite edges, including tangential endpoint overrun."""
    start = projected_corners
    vector = np.roll(start,-1,axis=0)-start
    length = np.maximum(np.linalg.norm(vector,axis=1),1e-9)
    direction = vector/length[:,None]
    offset = observed[:,None,:,:]-start[None,:,None,:]
    along = np.sum(offset*direction[None,:,None,:],axis=-1)
    normal = np.stack([-direction[:,1],direction[:,0]],axis=-1)
    perpendicular = np.sum(offset*normal[None,:,None,:],axis=-1)
    overrun = np.minimum(along,0)+np.maximum(along-length[None,:,None],0)
    distances = np.sqrt(np.mean(perpendicular**2+overrun**2,axis=-1))
    return distances, perpendicular, overrun
