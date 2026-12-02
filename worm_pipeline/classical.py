"""
Stage 2 - Classical (non-deep-learning) skeletonisation of one well.

Used to produce the training skeletons for the U-Net. Per well:

  1. Find frames where the worm moves (frame differencing).
  2. Median of those frames = background (the moving worm averages out).
  3. Mark dark, noisy regions of the well floor in the background
     ("inner dark mask") - the worm is low-contrast there and gets a local
     contrast boost.
  4. For each frame: foreground = background - frame, clean and threshold it
     into a worm mask, thin to a 1-px skeleton, and order the skeleton.
"""
import cv2
import numpy as np
import skimage.morphology
from tqdm import tqdm

from .skeleton_ops import order_skeleton_with_retries
from .video_io import iter_crop_frames, video_info


# ---------------------------------------------------------------------------
# Background estimation
# ---------------------------------------------------------------------------
def _n_frames(video_path, max_frames):
    total = video_info(video_path)[1]
    return min(total, max_frames) if max_frames else total


def detect_movement_pixel_based(video_path, box, threshold=10, movement_threshold=50,
                                max_frames=None):
    """Frames where the worm moved.

    A frame counts as "movement" if more than `movement_threshold` pixels
    changed by more than `threshold` grey levels since the previous frame.
    Returns (movement_frames, movement_scores).
    """
    movement_frames, movement_scores = [], []
    prev = None
    total = _n_frames(video_path, max_frames)
    for idx, gray in enumerate(tqdm(iter_crop_frames(video_path, box, gray=True,
                                                     frame_range=range(total)),
                                    total=total, desc="Detecting movement")):
        if prev is None:
            movement_scores.append(0)
        else:
            _, motion = cv2.threshold(cv2.absdiff(prev, gray), threshold, 255, cv2.THRESH_BINARY)
            score = int(np.sum(motion > 0))
            movement_scores.append(score)
            if score > movement_threshold:
                movement_frames.append(idx)
        prev = gray
    return movement_frames, movement_scores


def estimate_background(video_path, box, num_samples=500, movement_frames=None, max_frames=None):
    """Median of `num_samples` frames = static background of the well (BGR).

    Samples are spread evenly over the movement frames (so the worm is in a
    different place in each). Falls back to evenly spaced frames over the
    whole video if no movement frames are given.
    """
    total = _n_frames(video_path, max_frames)
    pool = movement_frames if movement_frames else list(range(total))
    if num_samples >= len(pool):
        positions = list(pool)
    else:
        positions = [pool[i * len(pool) // num_samples] for i in range(num_samples)]

    x1, x2, y1, y2 = box
    cap = cv2.VideoCapture(video_path)
    crops = []
    for pos in tqdm(positions, desc="Sampling background"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            crops.append(frame[y1:y2, x1:x2])
    cap.release()
    # Only frames actually read go into the median (the notebook allocated
    # num_samples rows up front, so unused rows stayed black and biased it).
    return np.median(np.stack(crops), axis=0).astype(np.uint8)


def create_inner_dark_regions_mask(background_crop, exclude_border_width=8, std=1.0):
    """Binary (0/1) mask of background pixels darker than mean - std*SD,
    restricted to a disc inside the well so the dark well rim is ignored."""
    bg = cv2.cvtColor(background_crop, cv2.COLOR_BGR2GRAY) if background_crop.ndim > 2 \
        else background_crop.copy()
    threshold = int(np.mean(bg) - std * np.std(bg))
    dark = (bg < threshold).astype(np.uint8) * 255
    h, w = bg.shape
    inner = np.zeros_like(dark)
    cv2.circle(inner, (w // 2, h // 2), min(w, h) // 2 - exclude_border_width, 1, -1)
    return cv2.bitwise_and(dark, inner)


# ---------------------------------------------------------------------------
# Per-frame segmentation
# ---------------------------------------------------------------------------
def clean_worm_image(foreground, dark_mask, threshold_value=5, min_component_size=30,
                     enhance_value=5):
    """Denoise the foreground and boost contrast in dark regions.

    1. Drop pixels fainter than `threshold_value`.
    2. Keep connected blobs larger than `min_component_size` px.
    3. Inside the blobs, where they overlap `dark_mask`, replace intensities
       by a CLAHE-enhanced version (clipLimit = enhance_value).

    Returns (worm_only, enhanced, component_mask).
    """
    _, noise_mask = cv2.threshold(foreground, threshold_value, 255, cv2.THRESH_BINARY)
    filtered = cv2.bitwise_and(foreground, foreground, mask=noise_mask)
    _, binary = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    component_mask = np.zeros_like(binary)
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] > min_component_size:
            component_mask[labels == label] = 255
    worm_only = cv2.bitwise_and(filtered, filtered, mask=component_mask)

    dark_worm = cv2.bitwise_and(component_mask, dark_mask * 255)
    enhanced = worm_only.copy()
    if np.any(dark_worm > 0):
        clahe = cv2.createCLAHE(clipLimit=enhance_value, tileGridSize=(3, 3))
        enhanced_dark = clahe.apply(cv2.bitwise_and(foreground, foreground, mask=dark_worm))
        enhanced[dark_worm > 0] = enhanced_dark[dark_worm > 0]
    return worm_only, enhanced, component_mask


def _fill_holes(binary):
    """Fill the enclosed background only if exactly one pixel is enclosed
    (kept as in the notebook: avoids filling the hole of a curled worm)."""
    flood = binary.copy()
    h, w = binary.shape[:2]
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return binary | holes if np.count_nonzero(holes) == 1 else binary


def segment_and_fill_remove(foreground, blur_kernel=(5, 5), min_size=50):
    """Grayscale foreground -> binary worm mask (0/255).

    Mask = Otsu(raw)  AND  Otsu(CLAHE + Gaussian blur), then remove objects
    smaller than `min_size` px and fill single-pixel holes.
    """
    _, th_raw = cv2.threshold(foreground, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(3, 3))
    blur = cv2.GaussianBlur(clahe.apply(foreground), blur_kernel, 0)
    _, th_blur = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    combined = cv2.bitwise_and(th_raw, th_raw, mask=th_blur)
    combined = skimage.morphology.remove_small_objects(combined > 0, min_size=min_size)
    return _fill_holes((combined * 255).astype(np.uint8))


def process_frame_classical(foreground_bgr, inner_dark_mask, max_attempts=3, min_points=23,
                            window_frac=0.5):
    """One background-subtracted crop -> (pixel_skeleton, endpoints, ordered).

    If the first skeleton is shorter than `min_points` px (worm partly lost in
    a dark region), retry with stronger local contrast (enhance 6..9) and keep
    whichever gives the longest skeleton.
    """
    fg_gray = cv2.cvtColor(foreground_bgr, cv2.COLOR_BGR2GRAY)
    _, enhanced, _ = clean_worm_image(fg_gray, inner_dark_mask, enhance_value=5)
    mask = segment_and_fill_remove(enhanced)
    skeleton = skimage.morphology.thin(mask).astype(np.uint8)
    n_points = int(skeleton.sum())

    if n_points < min_points:
        for enhance_value in (6, 7, 8, 9):
            _, enh, _ = clean_worm_image(fg_gray, inner_dark_mask, enhance_value=enhance_value)
            mask_s = segment_and_fill_remove(enh)
            skel_s = skimage.morphology.thin(mask_s).astype(np.uint8)
            if skel_s.sum() > n_points:
                skeleton, mask, n_points = skel_s, mask_s, int(skel_s.sum())
                if n_points >= min_points:
                    break

    return order_skeleton_with_retries(skeleton, mask, max_attempts, window_frac)


def skeletonize_video_classical(video_path, box, background, inner_dark_mask,
                                max_attempts=3, min_points=23, max_frames=None):
    """Run `process_frame_classical` over every frame of one well.

    Returns three per-frame lists: pixel skeletons, endpoints, ordered skeletons.
    """
    skels, ends, ordered = [], [], []
    total = _n_frames(video_path, max_frames)
    for crop in tqdm(iter_crop_frames(video_path, box, frame_range=range(total)), total=total, desc="Skeletonising"):
        foreground = cv2.subtract(background, crop)   # worm is darker than background
        s, e, o = process_frame_classical(foreground, inner_dark_mask, max_attempts, min_points)
        skels.append(s)
        ends.append(e)
        ordered.append(np.array(o))
    return skels, ends, ordered
