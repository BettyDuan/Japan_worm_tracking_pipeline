"""
Stage 1 - Video input/output.

Finds the circular wells ("cells") in the plate video, crops one well out of
every frame, and stores the crops in a compressed HDF5 file. Also holds the
small image helpers (resize + normalise) that every later stage uses.

Coordinates convention used everywhere in this package:
    skeleton points are (y, x) = (row, column) in crop-pixel units.
"""
import os

import cv2
import h5py
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Well ("cell") detection
# ---------------------------------------------------------------------------
def detect_cells(gray_frame, min_radius=26, max_radius=32,
                 param1=35, param2=20, blur_kernel=(3, 3)):
    """Detect circular wells with a Hough circle transform.

    Parameters
    ----------
    gray_frame : 2-D uint8 image (one grayscale video frame).
    min_radius, max_radius : expected well radius range in pixels.
    param1 : upper Canny edge threshold used inside HoughCircles.
    param2 : accumulator threshold (lower = more, weaker circles).

    Returns
    -------
    dict {cell_id: {'center': (x, y), 'radius': r}}

    NOTE: cell_id is just the order Hough returns circles in. It is *not*
    guaranteed to be the same well in a different video, so always check the
    centre (it is saved in the HDF5 metadata) when comparing videos.
    """
    blurred = cv2.GaussianBlur(gray_frame, blur_kernel, 0)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1,
        minDist=2 * min_radius, param1=param1, param2=param2,
        minRadius=min_radius, maxRadius=max_radius)
    cells = {}
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i, (x, y, r) in enumerate(circles[0, :]):
            cells[i] = {'center': (int(x), int(y)), 'radius': int(r)}
    return cells


def read_frame(video_path, frame_idx=0, gray=True):
    """Read a single frame from a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read frame {frame_idx} of {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray else frame


def video_info(video_path):
    """Return (fps, total_frames, width, height)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    info = (int(cap.get(cv2.CAP_PROP_FPS)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def get_crop_box(cell, frame_shape, margin=5):
    """Square box around one well: (x1, x2, y1, y2), clipped to the frame."""
    x, y = cell['center']
    r = cell['radius']
    h, w = frame_shape[:2]
    y1, y2 = max(0, y - r - margin), min(h, y + r + margin)
    x1, x2 = max(0, x - r - margin), min(w, x + r + margin)
    return x1, x2, y1, y2


def iter_crop_frames(video_path, box, gray=False, frame_range=None):
    """Yield the cropped well for every frame (BGR by default).

    Reads the video sequentially, which is far faster than seeking each frame.
    """
    x1, x2, y1, y2 = box
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start, stop = (0, total) if frame_range is None else (frame_range.start, frame_range.stop)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(start, stop):
        ret, frame = cap.read()
        if not ret:
            break
        crop = frame[y1:y2, x1:x2]
        yield cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if gray else crop
    cap.release()


# ---------------------------------------------------------------------------
# HDF5 crop storage
# ---------------------------------------------------------------------------
def save_cropped_images_hdf5(video_path, cell, cell_id, output_path, margin=5,
                             compression='gzip', max_frames=None):
    """Crop one well from every frame and save as grayscale to HDF5.

    Dataset 'cropped_images' has shape (n_frames, crop_h, crop_w), uint8.
    Attributes store cell_id, crop_coords [x1, x2, y1, y2], cell_center and
    cell_radius so the crop can always be mapped back to the full frame.
    Frames are written one at a time, so memory use stays small.
    `max_frames` keeps only the first N frames (for quick trials).
    """
    fps, total_frames, w, h = video_info(video_path)
    if max_frames:
        total_frames = min(total_frames, max_frames)
    box = get_crop_box(cell, (h, w), margin)
    x1, x2, y1, y2 = box
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        dset = f.create_dataset(
            'cropped_images', shape=(total_frames, y2 - y1, x2 - x1),
            dtype=np.uint8, compression=compression, compression_opts=9,
            shuffle=True, chunks=True)
        dset.attrs['cell_id'] = cell_id
        dset.attrs['crop_coords'] = [x1, x2, y1, y2]
        dset.attrs['cell_center'] = list(cell['center'])
        dset.attrs['cell_radius'] = cell['radius']
        n = 0
        for i, crop in enumerate(tqdm(iter_crop_frames(video_path, box, gray=True, frame_range=range(total_frames)),
                                      total=total_frames, desc="Saving crops")):
            dset[i] = crop
            n += 1
    print(f"Saved {n} frames to {output_path}")
    return box


def load_crops_hdf5(path):
    """Return (frames, metadata_dict) from a crop file."""
    with h5py.File(path, 'r') as f:
        frames = f['cropped_images'][:]
        metadata = dict(f['cropped_images'].attrs)
    return frames, metadata


# ---------------------------------------------------------------------------
# Image helpers shared by the U-Net and head/tail stages
# ---------------------------------------------------------------------------
def resize_image_and_skeleton(image, skeleton, target_size=(72, 72)):
    """Resize an image and scale its (y, x) skeleton by the same factors."""
    original_height, original_width = image.shape[:2]
    target_width, target_height = target_size
    scale_x = target_width / original_width
    scale_y = target_height / original_height
    resized_image = cv2.resize(image, target_size)
    if skeleton is None:
        return resized_image, None
    scaled = np.array(skeleton, dtype=np.float32).copy()
    scaled[:, 0] *= scale_y
    scaled[:, 1] *= scale_x
    return resized_image, scaled


def resize_frames(frames, size=72):
    """Resize a stack of crops to (size, size)."""
    out = np.zeros((len(frames), size, size), dtype=frames.dtype)
    for i in range(len(frames)):
        out[i] = cv2.resize(frames[i], (size, size))
    return out


def normalize_image(images, use_grayscale=True):
    """Convert to float32 in [0, 1] (and to grayscale if needed)."""
    normalized = []
    for image in images:
        img = image.astype(np.float32)
        if use_grayscale and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.max() > 1.0:
            img = img / 255.0
        normalized.append(np.clip(img, 0.0, 1.0))
    return np.array(normalized)


def prepare_model_input(frames, size=72):
    """Crops -> resized, normalised (N, size, size, 1) array for the U-Net."""
    x = normalize_image(resize_frames(frames, size))
    return np.expand_dims(x, axis=-1)
