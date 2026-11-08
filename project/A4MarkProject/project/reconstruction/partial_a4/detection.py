"""FOCUS-mask-guided visible line fragments; no closed contour required."""
import cv2
import numpy as np


def detect_partial_lines(rgb, mask, *, segments=None, backend='opencv_lsd',
                         min_length=10., max_segments=100, dilation=4):
    rgb = np.asarray(rgb)
    mask = np.asarray(mask)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
        raise ValueError('RGB and FOCUS mask must share the same pixel frame')
    if not np.isfinite(rgb).all() or not np.isfinite(mask).all():
        raise ValueError('Nonfinite image or mask')
    if not (mask>0).any():
        raise ValueError('FOCUS mask has no foreground')
    blocked = cv2.dilate((mask>0).astype(np.uint8),np.ones((2*dilation+1,)*2,np.uint8))>0
    gray = cv2.cvtColor(rgb.astype(np.uint8),cv2.COLOR_RGB2GRAY)
    if segments is None:
        raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        raw = np.empty((0,2,2)) if raw is None else raw.reshape(-1,2,2)
        backend = 'opencv_lsd'
    else:
        raw = np.asarray(segments,dtype=float)
        if raw.ndim != 3 or raw.shape[1:] != (2,2) or not np.isfinite(raw).all():
            raise ValueError('External segments require finite N x 2 x 2 pixel coordinates')
    h,w = mask.shape
    # Search nearby background, but do not assume the foot fits inside the paper.
    yy,xx = np.nonzero(mask>0)
    margin = max(np.ptp(xx),np.ptp(yy))*.9
    candidates = []
    rejected_appearance=0
    after_mask=0
    for line in raw:
        length = np.linalg.norm(line[1]-line[0])
        if length < min_length: continue
        sample = line[0]+np.linspace(0,1,int(np.ceil(length))+1)[:,None]*(line[1]-line[0])
        rounded = np.rint(sample).astype(int)
        inside = ((rounded[:,0]>=1)&(rounded[:,0]<w-1)&(rounded[:,1]>=1)&(rounded[:,1]<h-1))
        x = rounded[:,0].clip(0,w-1); y = rounded[:,1].clip(0,h-1)
        visible = inside & ~blocked[y,x]
        visible &= (x>=xx.min()-margin)&(x<=xx.max()+margin)&(y>=yy.min()-margin)&(y<=yy.max()+margin)
        transitions = np.diff(np.r_[False,visible,False].astype(int))
        for first,last in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
            # Trim a pixel from split endpoints to avoid mask boundary aliasing.
            if last-first < min_length+3: continue
            fragment = sample[[first+1,last-2]]
            after_mask+=1
            direction=(fragment[1]-fragment[0]);direction/=np.linalg.norm(direction)
            normal=np.array([-direction[1],direction[0]])
            centres=fragment[0]+np.linspace(.1,.9,15)[:,None]*(fragment[1]-fragment[0])
            sides=[]
            for sign in (-1,1):
                xy=np.rint(centres+sign*4*normal).astype(int)
                pixels=rgb[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)].astype(float)
                brightness=pixels.mean(1)
                chroma=pixels.max(1)-pixels.min(1)
                sides.append((brightness,chroma))
            bright=np.stack([sides[0][0],sides[1][0]])
            chroma=np.stack([sides[0][1],sides[1][1]])
            # Visible blank white-paper side versus its background; this is an
            # appearance cue, never a metric observation or inferred corner.
            paper=(bright>110)&(chroma<40)
            contrast=abs(bright[0]-bright[1])+.5*abs(chroma[0]-chroma[1])
            if np.mean(paper.any(0)&(contrast>8))<.5:
                rejected_appearance+=1
                continue
            candidates.append(fragment)
    candidates.sort(key=lambda line: -np.linalg.norm(line[1]-line[0]))
    selected = np.asarray(candidates[:max_segments],dtype=float).reshape(-1,2,2)
    return selected, {'backend':backend,'raw_segments':len(raw),'retained_segments':len(selected),
                      'raw_segment_count':len(raw),'after_mask_segment_count':after_mask,
                      'after_appearance_segment_count':len(candidates),
                      'mask_filter_applied':True,'appearance_filter_applied':True,
                      'mask_dilation_px':dilation,'pixel_frame':'FOCUS prediction RGB',
                      'appearance_rejected':rejected_appearance,
                      'appearance_assumption':'visible neutral light paper; low contrast may be unavailable',
                      'closed_contour_required':False}
