"""
Post-processing of ordered skeletons (used by both routes).

  smooth  -> resample every ordered skeleton to N points with a spline
  orient  -> make point 0 the same end of the worm (head) in every frame
  impute  -> linearly interpolate short gaps of missing frames
  finalise-> (n_frames, N, 2) array, NaN where there is no skeleton
  cross-video orientation -> keep the head consistent from one video to the next
"""
import numpy as np
from fastdtw import fastdtw
from scipy.interpolate import interp1d, splev, splprep
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from tqdm import tqdm

from .skeleton_ops import detect_loop_flood_fill, find_endpoints, trace_between_endpoints


# ---------------------------------------------------------------------------
# Smoothing / resampling
# ---------------------------------------------------------------------------
def smooth_one_skeleton(skeleton, num_points, smoothing):
    """Fit a smoothing spline (s=`smoothing`) and sample `num_points` points."""
    pts = np.asarray(skeleton, dtype=float)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=smoothing)
    y, x = splev(np.linspace(0, 1, num_points), tck)
    return np.column_stack((y, x))


def smooth_all_skeletons(skeleton_list, num_points=25, smoothing=2, max_len=None):
    """Smooth every ordered skeleton. Skeletons with < 4 points (or more than
    `max_len` points, which on 72x72 heatmaps means a bad, looping trace)
    become empty arrays."""
    out = []
    for i, skel in enumerate(skeleton_list):
        if len(skel) < 4 or (max_len is not None and len(skel) > max_len):
            out.append(np.array([]))
            continue
        try:
            out.append(smooth_one_skeleton(skel, num_points, smoothing))
        except Exception as e:  # spline fit can fail on degenerate traces
            print(f"Error smoothing skeleton {i}: {e}")
            out.append(np.array(skel))
    return out


def get_equidistant_points(tck, num_points=30):
    """Points at equal arc-length spacing along a spline."""
    u_dense = np.linspace(0, 1, 1000)
    dense = np.array(splev(u_dense, tck)).T
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    u_eq = interp1d(arc, u_dense)(np.linspace(0, arc[-1], num_points))
    return splev(u_eq, tck)


def get_equidistant_skeletons(skeletons, num_points=30):
    """Resample every skeleton to `num_points` equally spaced points.
    Missing skeletons become rows of NaN. Returns (n_frames, num_points, 2)."""
    out = []
    for skel in skeletons:
        skel = np.asarray(skel, dtype=float)
        resampled = np.full((num_points, 2), np.nan)
        if len(skel) > 3 and not np.isnan(skel).any():
            try:
                tck, _ = splprep([skel[:, 0], skel[:, 1]], s=0)
                resampled = np.column_stack(get_equidistant_points(tck, num_points))
            except Exception:   # e.g. repeated points make the spline fit fail
                pass
        out.append(resampled)
    return np.array(out)


# ---------------------------------------------------------------------------
# Shape descriptors used to decide head/tail flips
# ---------------------------------------------------------------------------
def ordered_skeleton_curvature(skeleton):
    """Signed turning angle (radians) at each interior point; 0 at the ends."""
    pts = np.asarray(skeleton)
    n = len(pts)
    curv = np.zeros(n)
    for j in range(1, n - 1):
        v1, v2 = pts[j] - pts[j - 1], pts[j + 1] - pts[j]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 0 and n2 > 0:
            angle = np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            cross_z = v1[0] * v2[1] - v1[1] * v2[0]
            curv[j] = angle if cross_z >= 0 else -angle
    return curv


def compare_curvatures_for_flipping(prev_curve, curr_curve):
    """Dissimilarity of curvature profiles for 'same order' vs 'reversed'.

    Uses DTW on z-scored curvature plus 0.5 per point whose sign disagrees.
    Reversing a worm reverses the profile *and* flips its sign.
    Returns (normal_score, flipped_score); lower = more similar.
    """
    def z(c):
        return (c - np.mean(c)) / np.std(c) if np.std(c) > 0 else c
    flipped = -curr_curve[::-1]
    d_norm, _ = fastdtw(z(prev_curve).reshape(-1, 1), z(curr_curve).reshape(-1, 1))
    d_flip, _ = fastdtw(z(prev_curve).reshape(-1, 1), z(flipped).reshape(-1, 1))
    s_norm = np.sum(np.sign(prev_curve) != np.sign(curr_curve))
    s_flip = np.sum(np.sign(prev_curve) != np.sign(flipped))
    return d_norm + 0.5 * s_norm, d_flip + 0.5 * s_flip


def calculate_whole_skeleton_distance(prev_skeleton, curr_skeleton):
    """Sum of point-to-point distances, same order vs reversed order."""
    n = min(len(prev_skeleton), len(curr_skeleton))
    prev = np.asarray(prev_skeleton)[:n]
    curr = np.asarray(curr_skeleton)
    normal = np.sum(np.linalg.norm(prev - curr[:n], axis=1))
    flipped = np.sum(np.linalg.norm(prev - curr[::-1][:n], axis=1))
    return normal, flipped


def calculate_whole_skeleton_distance_shift(prev_skeleton, curr_skeleton,
                                            prev_endpoints, curr_endpoints):
    """Like `calculate_whole_skeleton_distance` but first translates the current
    skeleton so its first endpoint sits on the matching previous endpoint.
    This compares *shape* rather than position, which is more robust when the
    worm moves a lot between frames."""
    n = min(len(prev_skeleton), len(curr_skeleton))
    prev = np.asarray(prev_skeleton)[:n]
    curr = np.asarray(curr_skeleton)[:n]
    shifted_n = curr + (np.asarray(prev_endpoints[0]) - np.asarray(curr_endpoints[0]))
    normal = np.sum(np.linalg.norm(prev - shifted_n, axis=1))
    shifted_f = (curr + (np.asarray(prev_endpoints[-1]) - np.asarray(curr_endpoints[0])))[::-1]
    flipped = np.sum(np.linalg.norm(prev - shifted_f, axis=1))
    return normal, flipped


def full_skeleton_distance_change(prev_endpoints, curr_endpoints, prev_skeleton, curr_skeleton,
                                  prev_pixel, curr_pixel, min_improvement=0.1,
                                  heatmap_rules=False):
    """Decide whether the current skeleton must be reversed to match the previous one.

    Classical rules (heatmap_rules=False):
        both frames curled into a loop -> compare curvature profiles (DTW)
        otherwise                      -> compare point positions
    Heatmap rules (heatmap_rules=True), from the latest notebook:
        use curvature if both looped, or prev looped and |sum curv| of current
        > 2.75, or both have |sum curv| > 2.5; otherwise compare positions after
        aligning the first endpoints (`..._distance_shift`).

    Returns (ordered_endpoints, 'flip' | 'stay').
    """
    if not (prev_endpoints is not None and curr_endpoints is not None
            and len(prev_endpoints) == 2 and len(curr_endpoints) == 2):
        return curr_endpoints, 'stay'
    normal, flipped = 1000.0, 2000.0         # default -> never flip
    try:
        if len(prev_skeleton) >= 5 and len(curr_skeleton) >= 5:
            prev_s, curr_s = np.asarray(prev_skeleton), np.asarray(curr_skeleton)
            curr_loop, prev_loop = detect_loop_flood_fill(curr_pixel), detect_loop_flood_fill(prev_pixel)
            if heatmap_rules:
                cc, pc = ordered_skeleton_curvature(curr_s), ordered_skeleton_curvature(prev_s)
                cs, ps = abs(np.sum(cc)), abs(np.sum(pc))
                if (curr_loop and prev_loop) or (prev_loop and cs > 2.75) or (cs > 2.5 and ps > 2.5):
                    normal, flipped = compare_curvatures_for_flipping(pc, cc)
                else:
                    normal, flipped = calculate_whole_skeleton_distance_shift(
                        prev_s, curr_s, prev_endpoints, curr_endpoints)
            else:
                if curr_loop and prev_loop:
                    normal, flipped = compare_curvatures_for_flipping(
                        ordered_skeleton_curvature(prev_s), ordered_skeleton_curvature(curr_s))
                else:
                    normal, flipped = calculate_whole_skeleton_distance(prev_s, curr_s)
    except Exception as e:
        print(f"Error in skeleton processing: {e}")
    if normal > flipped + min_improvement:
        return [curr_endpoints[1], curr_endpoints[0]], 'flip'
    return curr_endpoints, 'stay'


def find_endpoints_distance(prev_endpoints, curr_endpoints):
    """Mean of head-to-head and tail-to-tail displacement."""
    p, c = np.asarray(prev_endpoints, float), np.asarray(curr_endpoints, float)
    return (np.linalg.norm(p[0] - c[0]) + np.linalg.norm(p[1] - c[1])) / 2


# ---------------------------------------------------------------------------
# Recovering frames where the worm is curled into a closed loop (0 endpoints)
# ---------------------------------------------------------------------------
def break_loop_skeleton(pixel_skel, prev_endpoints, num_points=30, smoothing=5):
    """Classical route: cut the loop at the pixel closest (on average) to the
    previous frame's two endpoints, then order and smooth the opened skeleton."""
    p1, p2 = np.asarray(prev_endpoints[0]), np.asarray(prev_endpoints[1])
    best, best_pt = float('inf'), None
    for pt in np.argwhere(pixel_skel > 0):
        tmp = pixel_skel.copy()
        tmp[pt[0], pt[1]] = 0
        if len(find_endpoints(tmp)) != 2:
            continue
        d = (np.linalg.norm(pt - p1) + np.linalg.norm(pt - p2)) / 2
        if d < best:
            best, best_pt = d, tuple(pt)
    if best_pt is not None:
        broken = pixel_skel.copy()
        broken[best_pt] = 0
        ends = find_endpoints(broken)
        if len(ends) == 2:
            ordered = trace_between_endpoints(broken, ends)
            if len(ordered) >= 4:
                return ends, smooth_one_skeleton(ordered, num_points, smoothing)
    return [], np.array([])


def deform_skeleton_to_pixels(prev_skeleton, pixel_skeleton, alpha=1.0, beta=0.5, gamma=0.2,
                              max_displacement=10.0):
    """Heatmap route: take the previous ordered skeleton and minimally deform
    it onto the current (looped) pixel skeleton.

    Minimises  alpha * sum(dist to nearest skeleton pixel)^2
             + beta  * sum(second difference)^2        (smoothness)
             + gamma * sum(displacement from previous)^2 (stay similar)
    with each coordinate allowed to move at most `max_displacement` px.
    Because the point order is inherited from the previous frame, the head
    stays the head through the curl.

    Returns (endpoints, deformed_skeleton).
    """
    pixel_points = np.argwhere(pixel_skeleton > 0)
    prev = np.asarray(prev_skeleton, dtype=float)
    if len(pixel_points) == 0:
        return [tuple(prev[0]), tuple(prev[-1])], prev
    n = len(prev)

    def energy(x):
        pts = x.reshape(n, 2)
        align = np.sum(np.min(cdist(pts, pixel_points), axis=1) ** 2)
        smooth = np.sum((pts[2:] - 2 * pts[1:-1] + pts[:-2]) ** 2)
        keep = np.sum((pts - prev) ** 2)
        return alpha * align + beta * smooth + gamma * keep

    bounds = [(c - max_displacement, c + max_displacement) for c in prev.flatten()]
    res = minimize(energy, prev.flatten(), method='L-BFGS-B', bounds=bounds)
    deformed = res.x.reshape(n, 2)
    return [tuple(deformed[0]), tuple(deformed[-1])], deformed


# ---------------------------------------------------------------------------
# Consistent head/tail across frames
# ---------------------------------------------------------------------------
def create_consistent_head(pixel_skels, endpoints, smoothed, dist_threshold=9,
                           num_points=30, smoothing=5, loop_strategy='break',
                           min_prev_len=0, heatmap_rules=False, verbose=False):
    """Walk through the video and orient each skeleton like the last good one.

    For each frame:
      * frames with 1 or >2 endpoints are dropped
      * a frame with 0 endpoints whose pixel skeleton is a loop is recovered
        with `loop_strategy` ('break' = cut the loop, 'deform' = deform the
        previous skeleton onto it)
      * compare with the most recent valid frame and reverse if needed
      * drop the frame if the endpoints jumped more than `dist_threshold` px
        (usually a mis-traced skeleton)

    Returns (oriented_skeletons, oriented_endpoints) as per-frame lists
    (empty array / empty list where the frame was dropped).
    """
    out_skel, out_end = [], []
    last_valid = -1                       # index of most recent accepted frame
    flips = processed = 0
    for i in tqdm(range(len(endpoints)), desc="Orienting head/tail"):
        curr_end, skel, pix = endpoints[i], smoothed[i], pixel_skels[i]
        if len(curr_end) == 1 or len(curr_end) > 2:
            out_end.append([])
            out_skel.append(np.array([]))
            continue
        processed += 1

        if last_valid == -1:
            if verbose:
                print(f"Frame {i}: first valid frame")
            out_end.append(curr_end)
            out_skel.append(skel)
            if len(curr_end) == 2 and len(skel) > min_prev_len:
                last_valid = i
            continue

        prev_end, prev_skel, prev_pix = out_end[last_valid], out_skel[last_valid], pixel_skels[last_valid]

        if len(curr_end) == 0 and detect_loop_flood_fill(pix):
            if loop_strategy == 'deform':
                curr_end, skel = deform_skeleton_to_pixels(prev_skel, pix)
            else:
                curr_end, skel = break_loop_skeleton(pix, prev_end, num_points, smoothing)
        if len(curr_end) != 2 or len(skel) == 0:
            out_end.append([])
            out_skel.append(np.array([]))
            continue

        new_end, status = full_skeleton_distance_change(
            prev_end, curr_end, prev_skel, skel, prev_pix, pix,
            min_improvement=0.1, heatmap_rules=heatmap_rules)
        if status == 'flip':
            flips += 1
            skel = skel[::-1]
        jump = find_endpoints_distance(prev_end, new_end)
        if jump > dist_threshold:
            if verbose:
                print(f"exceed dist: frame {i}, {jump:.1f}px (prev {last_valid})")
            out_end.append([])
            out_skel.append(np.array([]))
            continue
        out_end.append(new_end)
        out_skel.append(skel)
        if len(skel) > min_prev_len:
            last_valid = i
    print(f"Frames processed: {processed}, flips: {flips}"
          + (f" ({flips / processed:.1%})" if processed else ""))
    return out_skel, out_end


# ---------------------------------------------------------------------------
# Gap filling
# ---------------------------------------------------------------------------
def interpolate_skeleton_arrays(skel1, skel2, n):
    """`n` evenly spaced linear blends strictly between skel1 and skel2."""
    return [(1 - t) * skel1 + t * skel2 for t in np.linspace(0, 1, n + 2)[1:-1]]


def impute_skeletons_sparse(endpoints, skeletons, pixel_skels=None, min_points=20, max_gap=3,
                            with_reason=False):
    """Fill gaps of <= `max_gap` missing frames by linear interpolation.

    A frame is "present" if it has a skeleton and two endpoints, and (when
    `pixel_skels` is given) its pixel skeleton has > `min_points` pixels or is
    a loop. Present frames with too-short pixel skeletons are re-imputed too.

    Returns {frame_idx: {'skeleton', 'endpoints'[, 'reason']}} for every frame
    that should be replaced (interpolated, or emptied because the gap is too long).
    """
    total = len(skeletons)
    present = []
    for i in range(total):
        ok = len(skeletons[i]) > 0 and len(endpoints[i]) == 2
        if ok and pixel_skels is not None:
            n_px = int(np.count_nonzero(pixel_skels[i]))
            ok = n_px > min_points or detect_loop_flood_fill(pixel_skels[i])
        if ok:
            present.append(i)
    if not present:
        return {}
    present = np.array(present)

    def empty(reason):
        d = {'skeleton': np.array([]), 'endpoints': []}
        if with_reason:
            d['reason'] = reason
        return d

    imputed = {}
    segments = np.split(present, np.where(np.diff(present) != 1)[0] + 1)
    for k in range(1, len(segments)):
        start, end = int(segments[k - 1][-1]), int(segments[k][0])
        gap = end - start - 1
        if gap <= max_gap:
            interp = interpolate_skeleton_arrays(np.asarray(skeletons[start]),
                                                 np.asarray(skeletons[end]), gap)
            for j, s in enumerate(interp):
                imputed[start + j + 1] = {'skeleton': s, 'endpoints': [s[0], s[-1]]}
                if with_reason:
                    imputed[start + j + 1]['reason'] = f'Interpolated gap ({gap} frames)'
        else:
            for j in range(gap):
                imputed[start + j + 1] = empty(f'Gap too large ({gap} frames)')
    for i in range(int(present[0])):
        imputed.setdefault(i, empty('Before first valid frame'))
    for i in range(int(present[-1]) + 1, total):
        imputed.setdefault(i, empty('After last valid frame'))
    return imputed


def apply_imputation(skeletons, endpoints, imputed):
    """Write the output of `impute_skeletons_sparse` back into the lists."""
    skeletons, endpoints = list(skeletons), list(endpoints)
    for idx, d in imputed.items():
        skeletons[idx] = d['skeleton']
        endpoints[idx] = d['endpoints']
    return skeletons, endpoints


def to_array(skeletons, num_points):
    """Per-frame list -> (n_frames, num_points, 2) array, NaN for missing frames."""
    return np.array([np.asarray(s, float) if len(s) == num_points
                     else np.full((num_points, 2), np.nan) for s in skeletons])


# ---------------------------------------------------------------------------
# Head/tail consistency between consecutive videos
# ---------------------------------------------------------------------------
def _first_valid(arr, reverse=False):
    idx = range(len(arr) - 1, -1, -1) if reverse else range(len(arr))
    for i in idx:
        if not np.isnan(arr[i]).any():
            return i
    return None


def videos_need_flip(prev_video, curr_video, curvature_threshold=2.5):
    """Does `curr_video` need reversing to match the end of `prev_video`?

    Compares the last valid skeleton of the previous video with the first valid
    skeleton of this one, by curvature (DTW) and by position. If they disagree,
    trust curvature when the worm is strongly bent (|sum curv| > threshold),
    otherwise trust position. Returns True / False, or None if undecidable.
    """
    i1, i2 = _first_valid(prev_video, reverse=True), _first_valid(curr_video)
    if i1 is None or i2 is None:
        return None
    last, first = np.asarray(prev_video[i1]), np.asarray(curr_video[i2])
    c_last, c_first = ordered_skeleton_curvature(last), ordered_skeleton_curvature(first)
    n_c, f_c = compare_curvatures_for_flipping(c_last, c_first)
    n_d, f_d = calculate_whole_skeleton_distance(last, first)
    by_curve, by_dist = n_c > f_c, n_d > f_d
    if by_curve == by_dist:
        return by_dist
    return by_curve if abs(np.sum(c_first)) > curvature_threshold else by_dist


def compare_video_endpoints(prev_video, curr_video, curvature_threshold=2.5):
    """Return `curr_video` (n_frames, N, 2), reversed if `videos_need_flip`."""
    need = videos_need_flip(prev_video, curr_video, curvature_threshold)
    if need is None:
        print("Warning: cannot find valid frames to compare orientation")
        return curr_video
    if need:
        print("Flipping all skeletons of this video to match the previous video")
        return curr_video[:, ::-1, :]
    return curr_video


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------
def detect_tracking_issues(skeletons, threshold=9):
    """Frame-to-frame endpoint jump (mean of head and tail displacement)
    against the most recent non-empty frame. Returns
    (problem_frames, frame_indices, distances)."""
    problems, idxs, dists = [], [], []
    last = None
    for i, skel in enumerate(skeletons):
        skel = np.asarray(skel)
        if len(skel) < 2 or np.isnan(skel).any():
            continue
        if last is not None:
            d = (np.linalg.norm(last[0] - skel[0]) + np.linalg.norm(last[-1] - skel[-1])) / 2
            idxs.append(i)
            dists.append(d)
            if d > threshold:
                problems.append(i)
        last = skel
    return problems, idxs, dists
