"""Phone intrinsics and top / medial / lateral pose distributions (OpenCV convention:
camera x right, y down, z forward; X_cam = R @ X_world + t)."""
import numpy as np

SENSOR_DIAG_35MM = 43.267  # mm, diagonal of a 36x24 mm frame


def sample_intrinsics(rng, cfg):
    W, H = cfg.get('image_size', (5712, 3213))
    f35 = rng.choice(cfg.get('f35_choices', (28.0, 29.0)))
    f = f35 / SENSOR_DIAG_35MM * np.hypot(W, H)
    cx = W / 2 + rng.normal(0, cfg.get('pp_sigma_frac', 0.003) * W)
    cy = H / 2 + rng.normal(0, cfg.get('pp_sigma_frac', 0.003) * W)
    k1 = rng.normal(0, cfg.get('k1_sigma', 0.01))
    return dict(K=[[f, 0, cx], [0, f, cy], [0, 0, 1]], dist=[float(k1), 0.0, 0.0, 0.0, 0.0],
                image_size=[int(W), int(H)], f35=float(f35))


def look_at(C, target, up):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


def roll(R, t, angle):
    c, s = np.cos(angle), np.sin(angle)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rz @ R, Rz @ t


def sample_pose(view, foot_centre, foot_axis, medial_dir, rng, cfg):
    """foot_centre (3,), foot_axis (heel->toe, unit, XY), medial_dir (unit XY toward medial side)."""
    ax3 = np.array([*foot_axis, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    target = foot_centre + np.array([*rng.normal(0, cfg.get('target_jitter_mm', 15.0), 2), 0.0])
    if view == 'top':
        H = rng.uniform(*cfg.get('top_height_mm', (350.0, 500.0)))
        tilt = np.radians(rng.uniform(0, cfg.get('top_tilt_max_deg', 25.0)))
        az = rng.uniform(0, 2 * np.pi)
        offset = H * np.tan(tilt) * np.array([np.cos(az), np.sin(az), 0.0])
        C = target + offset + np.array([0, 0, H])
        R, t = look_at(C, target, ax3)  # image "up" roughly toward the toes
    else:
        side = np.array([*medial_dir, 0.0]) * (1 if view == 'medial' else -1)
        az = np.radians(rng.uniform(*cfg.get('side_azimuth_deg', (60.0, 110.0))))
        sgn = rng.choice([-1.0, 1.0])
        # rotate the side direction about Z toward heel (+) or toe (-)
        c, s = np.cos(sgn * (az - np.pi / 2)), np.sin(sgn * (az - np.pi / 2))
        horiz = np.array([c * side[0] - s * side[1], s * side[0] + c * side[1], 0.0])
        elev = np.radians(rng.uniform(*cfg.get('side_elevation_deg', (25.0, 50.0))))
        dist = rng.uniform(*cfg.get('side_distance_mm', (350.0, 600.0)))
        C = target + dist * (np.cos(elev) * horiz + np.sin(elev) * up)
        R, t = look_at(C, target, up)
    R, t = roll(R, t, np.radians(rng.normal(0, cfg.get('roll_deg', 6.0))))
    return dict(R=R.tolist(), t=t.tolist(), C=C.tolist())


def project(X, cam, distort=True):
    K = np.asarray(cam['K'])
    R, t = np.asarray(cam['R']), np.asarray(cam['t'])
    Xc = X @ R.T + t
    z = Xc[:, 2:3]
    xn = Xc[:, :2] / z
    if distort:
        k1 = cam['dist'][0]
        r2 = (xn ** 2).sum(1, keepdims=True)
        xn = xn * (1 + k1 * r2)
    uv = xn * np.array([K[0][0], K[1][1]]) + np.array([K[0][2], K[1][2]])
    return uv, Xc[:, 2]


def camera_centre(cam):
    R, t = np.asarray(cam['R']), np.asarray(cam['t'])
    return -R.T @ t
