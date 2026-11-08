"""SAM 2.1 (Hiera-L) with automatic prompts derived from a coarse mask (e.g. the FOCUS foot mask)."""
import cv2
import numpy as np


def load_sam2(checkpoint, config='configs/sam2.1/sam2.1_hiera_l.yaml', device='cuda'):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(config, str(checkpoint), device=device))


def interior_points(mask, n=3, min_sep_frac=0.15):
    """n well separated points deep inside ``mask`` (distance-transform maxima, greedy)."""
    m = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((0, 2))
    diag = np.hypot(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    pts = []
    work = dist.copy()
    for _ in range(n):
        y, x = np.unravel_index(work.argmax(), work.shape)
        if work[y, x] <= 0:
            break
        pts.append((x, y))
        cv2.circle(work, (int(x), int(y)), int(max(3, min_sep_frac * diag)), 0.0, -1)
    return np.array(pts, float)


def background_points(mask, n=4, margin_frac=0.25):
    """n points in the background far from the mask (distance-transform of the complement, greedy)."""
    inv = (~mask).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    h, w = mask.shape
    dist[:int(h * 0.04), :] = 0
    dist[-int(h * 0.04):, :] = 0
    dist[:, :int(w * 0.04)] = 0
    dist[:, -int(w * 0.04):] = 0
    pts = []
    work = dist.copy()
    for _ in range(n):
        y, x = np.unravel_index(work.argmax(), work.shape)
        if work[y, x] <= 0:
            break
        pts.append((x, y))
        cv2.circle(work, (int(x), int(y)), int(margin_frac * min(h, w)), 0.0, -1)
    return np.array(pts, float)


def box_from_mask(mask, margin=0.08):
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dx, dy = margin * (x1 - x0 + 1), margin * (y1 - y0 + 1)
    h, w = mask.shape
    return np.array([max(x0 - dx, 0), max(y0 - dy, 0), min(x1 + dx, w - 1), min(y1 + dy, h - 1)], float)


def segment(predictor, image_rgb, coarse_mask, n_pos=3, n_neg=4, select='score', box_margin=0.08):
    """SAM mask for the object roughly covered by ``coarse_mask``.

    select: 'score' (highest predicted IoU) or 'overlap' (highest IoU with the coarse mask).
    Returns (mask, info); None if the coarse mask is empty.
    """
    import torch
    if coarse_mask is None or not coarse_mask.any():
        return None, dict(reason='empty coarse mask')
    pos = interior_points(coarse_mask, n_pos)
    neg = background_points(coarse_mask, n_neg)
    coords = np.concatenate([pos, neg]) if len(neg) else pos
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
    box = box_from_mask(coarse_mask, box_margin)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, box=box[None],
                                             multimask_output=True)
    masks = masks.astype(bool)
    if select == 'overlap':
        ious = [(m & coarse_mask).sum() / max((m | coarse_mask).sum(), 1) for m in masks]
        k = int(np.argmax(ious))
    else:
        k = int(np.argmax(scores))
    return masks[k], dict(index=k, scores=scores.tolist(), box=box.tolist(), n_pos=len(pos), n_neg=len(neg))
