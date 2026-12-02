"""
Pixel-skeleton operations shared by both skeletonisation routes
(classical segmentation and U-Net heatmaps).

A "pixel skeleton" is a 1-pixel-wide binary image produced by thinning the
worm mask. These functions find its endpoints and walk along it to turn it
into an *ordered* list of (y, x) points running from one end of the worm to
the other.
"""
import cv2
import numpy as np
import skimage.morphology
from skimage.morphology import disk


# ---------------------------------------------------------------------------
# Neighbourhood helpers
# ---------------------------------------------------------------------------
def get_neighbors(img, y, x, visited=None):
    """8-connected skeleton neighbours of (y, x), skipping visited pixels."""
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if (0 <= ny < img.shape[0] and 0 <= nx < img.shape[1]
                    and img[ny, nx]
                    and (visited is None or not visited[ny, nx])):
                neighbors.append((ny, nx))
    return neighbors


def find_endpoints(skeleton):
    """Skeleton pixels with exactly one neighbour -> list of (y, x)."""
    skel = skeleton > 0
    return [(y, x) for y, x in zip(*np.where(skel))
            if len(get_neighbors(skel, y, x)) == 1]


def detect_loop_flood_fill(skeleton):
    """True if the skeleton encloses a hole (worm curled into a loop).

    Flood-fills the background from the corner; any background pixel that is
    not reached is enclosed by the skeleton.
    """
    binary = skeleton.astype(np.uint8)
    filled = binary.copy()
    h, w = binary.shape[:2]
    cv2.floodFill(filled, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return bool(np.any(np.logical_and(binary == 0, filled == 0)))


# ---------------------------------------------------------------------------
# Direction helpers used to pick the smoothest branch at junctions
# ---------------------------------------------------------------------------
def calculate_direction(p1, p2):
    """Unit vector (dy, dx) from p1 to p2."""
    dy, dx = p2[0] - p1[0], p2[1] - p1[1]
    mag = np.sqrt(dy ** 2 + dx ** 2)
    return (dy / mag, dx / mag) if mag > 0 else (dy, dx)


def direction_angle(dir1, dir2):
    """Angle in radians between two direction vectors (pi if undefined)."""
    if dir1 is None or dir2 is None:
        return np.pi
    dot = dir1[0] * dir2[0] + dir1[1] * dir2[1]
    mags = np.hypot(*dir1) * np.hypot(*dir2)
    if mags == 0:
        return np.pi
    return np.arccos(min(max(dot / mags, -1.0), 1.0))


def calculate_average_direction(path, current_idx, window_size):
    """Mean heading over the last `window_size` steps of `path`."""
    if current_idx < 1:
        return None
    if window_size <= 1:
        return calculate_direction(path[current_idx - 1], path[current_idx])
    start = max(0, current_idx - window_size)
    cy = cx = 0.0
    for i in range(start, current_idx):
        dy, dx = calculate_direction(path[i], path[i + 1])
        cy += dy
        cx += dx
    mag = np.sqrt(cy ** 2 + cx ** 2)
    return (cy / mag, cx / mag) if mag > 0 else (cy, cx)


# ---------------------------------------------------------------------------
# Path tracing
# ---------------------------------------------------------------------------
def trace_path(skeleton, start_point, window_frac=0.6):
    """Walk the skeleton from `start_point` until no unvisited pixel remains.

    At a junction it continues in the direction that changes heading least,
    where "heading" is averaged over the last `window_frac` of the path so far
    (0.5 in the classical notebooks, 0.6 in the heatmap notebook).

    Returns (end_point, path) with path a list of (y, x).
    """
    visited = np.zeros_like(skeleton)
    visited[start_point[0], start_point[1]] = 1
    current = start_point
    path = [current]
    while True:
        neighbors = get_neighbors(skeleton, current[0], current[1], visited)
        if not neighbors:
            break
        if len(neighbors) == 1:
            next_pos = neighbors[0]
        else:
            window = max(1, int(len(path) * window_frac))
            prev_dir = calculate_average_direction(path, len(path) - 1, window)
            next_pos = neighbors[0]
            if prev_dir is not None:
                best = float('inf')
                for nb in neighbors:
                    change = direction_angle(prev_dir, calculate_direction(current, nb))
                    if change < best:
                        best, next_pos = change, nb
        visited[next_pos[0], next_pos[1]] = 1
        current = next_pos
        path.append(current)
    end_point = current if current != start_point else None
    return end_point, path


def find_second_endpoint(skeleton, known_endpoint, window_frac=0.6):
    """Used when only one endpoint exists: trace from it to find the other."""
    return trace_path(skeleton, known_endpoint, window_frac)


def trace_between_endpoints(skeleton, endpoints):
    """Ordered path between two endpoints, only if the skeleton has no junctions.

    (Called `skeleton_to_ordered_path_mst` in the notebooks; the MST part had
    been removed, it only does a junction-free trace.) Returns an empty array
    if there is a junction or the trace does not end at the second endpoint.
    """
    points = np.argwhere(skeleton > 0)
    if len(points) == 0 or len(endpoints) != 2:
        return np.array([])
    for y, x in points:
        if len(get_neighbors(skeleton, y, x)) > 2:
            return np.array([])
    second, path = trace_path(skeleton, endpoints[0])
    if second == tuple(endpoints[1]):
        return np.array(path)
    return np.array([])


def prune_skeleton(skeleton, min_branch_length=2):
    """Remove short spurs: branches from an endpoint to a junction that are
    `min_branch_length` pixels or shorter."""
    pruned = skeleton.copy()
    for y, x in find_endpoints(pruned):
        current = (y, x)
        path = [current]
        visited = np.zeros_like(pruned)
        visited[y, x] = 1
        while True:
            nbs = get_neighbors(pruned, current[0], current[1], visited)
            if len(nbs) != 1:      # dead end or junction reached
                break
            current = nbs[0]
            path.append(current)
            visited[current] = 1
        if len(path) <= min_branch_length:
            for py, px in path:
                pruned[py, px] = 0
    return pruned


def order_skeleton_with_retries(skeleton, foreground, max_attempts=3, window_frac=0.6):
    """Turn a pixel skeleton into an ordered (y, x) path.

    Tries, in order:
      attempt 0: use the skeleton as is (1 endpoint -> trace to the other;
                 2 endpoints -> junction-free trace between them)
      attempt 1: re-thin a median-blurred mask (removes small bumps)
      attempt 2: prune spurs, dilate and re-thin
      final    : give up, return an empty ordered skeleton

    Returns (pixel_skeleton, endpoints, ordered_skeleton).
    """
    endpoints = []
    for attempt in range(max_attempts):
        endpoints = find_endpoints(skeleton)
        ordered = []
        if len(endpoints) == 1:
            second, ordered = find_second_endpoint(skeleton, endpoints[0], window_frac)
            if second is not None:
                endpoints = [endpoints[0], second]
        elif len(endpoints) == 2:
            ordered = trace_between_endpoints(skeleton, endpoints)
        if len(ordered) > 0:
            return skeleton, endpoints, np.array(ordered)

        if attempt == 0:
            skeleton = skimage.morphology.thin(cv2.medianBlur(foreground, 3)).astype(np.uint8)
        else:
            # attempt 1 prunes 3-px spurs, the last attempt 4-px spurs
            skeleton = prune_skeleton(skeleton, min_branch_length=3 if attempt == 1 else 4)
            dilated = skimage.morphology.binary_dilation(skeleton, disk(1))
            skeleton = skimage.morphology.thin(dilated).astype(np.uint8)
            if attempt == max_attempts - 1:
                return skeleton, endpoints, np.array([])
    return skeleton, endpoints, np.array([])
