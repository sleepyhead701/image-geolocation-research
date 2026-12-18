"""Strict geometric confirmation for high-cosine overlap candidates; no labels."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

from geobaseline.preprocessing import FILL, WIDE_UI, NARROW_UI, mask_interface


def prepared_image(image, ui_masks=True):
    image=ImageOps.exif_transpose(image).convert('RGB')
    # Preregistered 14/224 bottom strip (OSV authors flag visible geotags).
    image=image.copy()
    ImageDraw.Draw(image).rectangle((0,int(image.height*(1-14/224)),image.width-1,image.height-1),fill=FILL)
    return mask_interface(image) if ui_masks else image


def geometric_match(a, b):
    import cv2
    cv2.setNumThreads(1)

    def load(path):
        with Image.open(path) as raw:
            image=prepared_image(raw,True)
        ratio=min(1.,1024/max(image.size))
        if ratio<1:
            image=image.resize(tuple(max(1,round(v*ratio)) for v in image.size),Image.Resampling.BILINEAR)
        return np.asarray(image.convert('L'))

    def detection_mask(shape):
        # Never match corners/descriptors created by identical UI/redaction
        # rectangles in two unrelated images.
        height,width=shape
        mask=np.full((height,width),255,dtype='uint8')
        for x0,y0,x1,y1 in WIDE_UI if width/height>=1.8 else NARROW_UI:
            mask[int(y0*height):max(int(y0*height)+1,int(y1*height)),
                 int(x0*width):max(int(x0*width)+1,int(x1*width))]=0
        mask[int(height*(1-14/224)):]=0
        return cv2.erode(mask,np.ones((33,33),dtype='uint8'))

    aa,bb=load(a),load(b)
    sift=cv2.SIFT_create(nfeatures=2500)
    ka,da=sift.detectAndCompute(aa,detection_mask(aa.shape))
    kb,db=sift.detectAndCompute(bb,detection_mask(bb.shape))
    result={'confirmed':False,'matches':0,'inliers':0,'inlier_ratio':0.,'coverage_a':0.,'coverage_b':0.}
    if da is None or db is None or len(da)<40 or len(db)<40:
        return result
    matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(da,db,k=2)
    good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
    unique={}
    for match in sorted(good,key=lambda m:m.distance):
        unique.setdefault(match.trainIdx,match)
    good=list(unique.values())
    result['matches']=len(good)
    if len(good)<40:
        return result
    x=np.float32([ka[m.queryIdx].pt for m in good])
    y=np.float32([kb[m.trainIdx].pt for m in good])
    homography,inliers=cv2.findHomography(x,y,cv2.RANSAC,3.,maxIters=2000,confidence=.999)
    if homography is None or not np.isfinite(homography).all():
        return result
    valid=inliers.ravel().astype(bool)
    result['inliers']=int(valid.sum())
    result['inlier_ratio']=float(valid.mean())
    if valid.sum()<30:
        return result
    area_a=cv2.contourArea(cv2.convexHull(x[valid]))/(aa.shape[0]*aa.shape[1])
    area_b=cv2.contourArea(cv2.convexHull(y[valid]))/(bb.shape[0]*bb.shape[1])
    projected=cv2.perspectiveTransform(x[None],homography)[0]
    error=float(np.median(np.linalg.norm(projected[valid]-y[valid],axis=1)))
    result.update(coverage_a=float(area_a),coverage_b=float(area_b),median_reprojection_error=error)
    result['confirmed']=result['inlier_ratio']>=.7 and min(area_a,area_b)>=.25 and error<=2.
    return result
