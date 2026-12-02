"""
Stage 5 - Turn U-Net heatmaps into pixel/ordered skeletons.

The U-Net outputs, for each 72x72 frame, a heatmap that is bright along the
worm's centre line. Each heatmap is thresholded (Otsu), reduced to its largest
blob, thinned, and ordered with the same retry logic as the classical route.
"""
import cv2
import numpy as np
import skimage.morphology
from skimage.morphology import skeletonize
from tqdm import tqdm

from .skeleton_ops import find_endpoints, order_skeleton_with_retries


def clean_mask(mask):
    """Keep only the largest connected component of a binary mask (0/255)."""
    mask = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    return (labels == (np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)).astype(np.uint8) * 255


def quick_enhance(heatmap, gamma=2.5):
    """Min-max normalise then gamma-correct (gamma > 1 sharpens the ridge)."""
    norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return np.power(norm, gamma)


def _otsu(img_float01):
    img = (img_float01 * 255).astype(np.uint8)
    _, fg = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return fg


def process_heatmap(heatmap, low_cut=0.1, gamma=1.75, max_attempts=3, window_frac=0.6):
    """One heatmap (values 0..1) -> (pixel_skeleton, endpoints, ordered)."""
    hm = heatmap.astype(np.float32).copy()          # don't modify the caller's array
    hm[hm < low_cut] = 0
    foreground = clean_mask(_otsu(hm))
    skeleton = skimage.morphology.thin(foreground).astype(np.uint8)

    # A single endpoint usually means the ridge blurred into a blob at one end:
    # sharpen the heatmap with gamma correction and re-skeletonise (Lee method).
    if len(find_endpoints(skeleton)) == 1:
        foreground = _otsu(quick_enhance(hm, gamma=gamma))
        skeleton = (skeletonize(foreground > 0, method='lee') > 0).astype(np.uint8)

    return order_skeleton_with_retries(skeleton, foreground, max_attempts, window_frac)


def skeletonize_heatmaps(heatmaps, **kwargs):
    """Run `process_heatmap` on every frame. Returns (skels, ends, ordered) lists."""
    skels, ends, ordered = [], [], []
    for hm in tqdm(heatmaps, desc="Heatmaps -> skeletons"):
        s, e, o = process_heatmap(hm, **kwargs)
        skels.append(s)
        ends.append(e)
        ordered.append(np.array(o))
    return skels, ends, ordered
