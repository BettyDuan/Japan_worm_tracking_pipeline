"""
Stage 9 - Curate final skeletons for posture modelling (optional).

Three small, local corrections applied after tracking, in this order:

  9a  reroute_recording        Coils where the tracker walked the wrong way round
                                a loop: for hand-listed frames, re-order the points
                                so the body goes P0..Pk, then Plast..Pk+1
                                (bridging point k to the last point), lightly
                                smooth the bridge, and resample every frame to
                                30 equally spaced points.
  9b  round_reroute_junctions  Round the corner left at each bridge with a local
                                bending penalty (endpoints fixed, guarded so the
                                body barely moves and gains no self-crossings).
  9c  adjust_opening_jump      Where a coil opens on a different side from one
                                frame to the next, re-estimate the 7 frames around
                                the jump from the 2 frames on each side.

Ported from GMM_coil&posture_dataprep.ipynb (cells 1-5) and the scripts
rerouted/run_notebook_rerouting.py, rerouted_smoothed/smooth_junctions.py and
opening_consistent/adjust_openings.py. These are geometric estimates; they do
not decide which end is the head.

Coordinates are (row, column) = (y, x), as in the rest of the pipeline.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# 9a - rerouting (GMM_coil&posture_dataprep.ipynb, cell 2)
# ---------------------------------------------------------------------------
def extract_frame_skeleton(keypoints, frame_index):
    """One frame as (points, 2); accepts (frames, points, 2) or flattened (frames, 2*points)."""
    keypoints = np.asarray(keypoints)
    if keypoints.ndim == 3 and keypoints.shape[-1] == 2:
        return np.asarray(keypoints[frame_index], dtype=float)
    if keypoints.ndim == 2 and keypoints.shape[1] % 2 == 0:
        n = keypoints.shape[1] // 2
        row = keypoints[frame_index]
        return np.column_stack([row[:n], row[n:]]).astype(float)
    raise ValueError(f'Expected (frames, points, 2) or (frames, 2*points); received {keypoints.shape}.')


def validate_skeleton(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f'Expected (points, 2); received {points.shape}.')
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('Skeleton must contain at least two finite points.')
    return points


def resample_polyline(points, num_points):
    """Equal arc-length samples along the piecewise-linear centre line."""
    points = validate_skeleton(points)
    if not isinstance(num_points, (int, np.integer)) or num_points < 2:
        raise ValueError('num_points must be an integer of at least 2.')
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, steps > 1e-10]]
    if len(points) < 2:
        raise ValueError('Skeleton has fewer than two distinct points.')
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if cum[-1] <= 0:
        raise ValueError('Skeleton has zero total length.')
    targets = np.linspace(0.0, cum[-1], int(num_points))
    return np.column_stack([np.interp(targets, cum, points[:, d]) for d in range(2)])


def reroute_loop_path(skeleton, selected_point_number):
    """P0..Pk, Plast..Pk+1 with k = selected_point_number - 1 (one-based, as listed)."""
    skeleton = validate_skeleton(skeleton)
    k = int(selected_point_number) - 1
    if not 1 <= k < len(skeleton) - 1:
        raise ValueError('The selected point must be an internal point.')
    path = np.concatenate([skeleton[:k + 1], skeleton[:k:-1]], axis=0)
    junction = (k, k + 1)
    bridge = float(np.linalg.norm(path[junction[1]] - path[junction[0]]))
    steps = np.linalg.norm(np.diff(skeleton, axis=0), axis=1)
    steps = steps[steps > 1e-10]
    median_step = float(np.median(steps)) if len(steps) else np.nan
    if np.isfinite(median_step) and bridge > 3.0 * median_step:
        warnings.warn(f'Reroute bridge is long ({bridge:.2f}px versus {median_step:.2f}px '
                      'median step); inspect this frame.')
    return path, junction, bridge


def smooth_reroute_junction(points, junction_indices, adjacent_points=3, strength=0.30, iterations=3):
    """Neighbour-averaging at the two bridge ends and up to `adjacent_points`
    neighbours per side (full strength at the bridge, half at the outermost)."""
    points = validate_skeleton(points)
    if adjacent_points < 1 or iterations < 1 or not 0 <= strength <= 1:
        raise ValueError('Use adjacent_points>=1, iterations>=1, and 0<=strength<=1.')
    junction_indices = tuple(int(i) for i in junction_indices)
    idx = tuple(i for i in range(1, len(points) - 1)
                if min(abs(i - j) for j in junction_indices) <= adjacent_points)
    smoothed = points.copy()
    for _ in range(int(iterations)):
        prev = smoothed.copy()
        upd = prev.copy()
        for i in idx:
            dist = min(abs(i - j) for j in junction_indices)
            w = float(strength) * (1.0 - 0.5 * dist / adjacent_points)
            upd[i] = (1.0 - w) * prev[i] + w * 0.5 * (prev[i - 1] + prev[i + 1])
        smoothed = upd
    return smoothed, idx


def local_turn_degrees(points):
    d = np.diff(validate_skeleton(points), axis=0)
    theta = np.arctan2(d[:, 0], d[:, 1])
    return np.degrees(np.abs(np.angle(np.exp(1j * np.diff(theta)))))


def bending_energy(points):
    return float(np.sum(np.diff(validate_skeleton(points), n=2, axis=0) ** 2))


def spacing_cv(points):
    steps = np.linalg.norm(np.diff(validate_skeleton(points), axis=0), axis=1)
    m = float(np.mean(steps))
    return float(np.std(steps) / m) if m > 0 else np.nan


def correct_problematic_coil(skeleton, selected_point_number, num_points=30, reverse=True,
                             adjacent_points=3, strength=0.30, iterations=3):
    """Reroute, smooth the bridge, resample to `num_points`, optionally reverse.
    Returns (final float32 (num_points, 2), debug dict)."""
    original = validate_skeleton(skeleton)
    rerouted, junction, bridge = reroute_loop_path(original, selected_point_number)
    smoothed, smoothed_idx = smooth_reroute_junction(rerouted, junction, adjacent_points,
                                                     strength, iterations)
    final = resample_polyline(smoothed, num_points)
    if reverse:
        final = final[::-1].copy()
    debug = dict(original=original.copy(), rerouted=rerouted.copy(), smoothed=smoothed.copy(),
                 final=final.copy(), junction_indices=junction, smoothed_indices=smoothed_idx,
                 bridge_distance=bridge,
                 rerouted_max_turn_degrees=float(np.max(local_turn_degrees(rerouted))),
                 smoothed_max_turn_degrees=float(np.max(local_turn_degrees(smoothed))),
                 rerouted_bending_energy=bending_energy(rerouted),
                 smoothed_bending_energy=bending_energy(smoothed),
                 final_spacing_cv=spacing_cv(final))
    return final.astype(np.float32), debug


def skeleton_loop_metrics(skeleton, min_index_gap=10):
    """Loop descriptors kept as metadata (not used to change anything)."""
    try:
        p = validate_skeleton(skeleton)
    except ValueError:
        return dict(loop_like=False, endpoint_ratio=np.nan, nonlocal_contact_ratio=np.nan, winding=np.nan)
    d = np.diff(p, axis=0)
    L = float(np.linalg.norm(d, axis=1).sum())
    theta = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    winding = float(np.sum(np.abs(np.diff(theta))) / (2 * np.pi))
    endpoint_ratio = float(np.linalg.norm(p[0] - p[-1]) / L)
    dist = np.linalg.norm(p[:, None] - p[None], axis=2)
    i = np.arange(len(p))
    contact = float(np.min(dist[np.abs(i[:, None] - i[None]) >= min_index_gap]) / L)
    return dict(loop_like=bool(winding > 0.45 and (endpoint_ratio < 0.25 or contact < 0.08)),
                endpoint_ratio=endpoint_ratio, nonlocal_contact_ratio=contact, winding=winding)


def reroute_recording(source, corrections, video_key='', num_points=30, reverse=True,
                      adjacent_points=3, strength=0.30, iterations=3):
    """Apply 9a to one recording.

    source      : (frames, points, 2) skeletons (NaN rows = missing)
    corrections : list of (frame_index, selected_point_number), point numbers one-based
    Returns (skeletons float32 (frames, num_points, 2), per-frame metadata DataFrame,
             list of correction rows, list of debug records for plotting).
    """
    manual = {int(f): int(p) for f, p in corrections}
    bad = sorted(set(manual) - set(range(len(source))))
    if bad:
        raise IndexError(f'{video_key} correction frames are out of range: {bad}')
    n = len(source)
    out = np.full((n, num_points, 2), np.nan, dtype=np.float32)
    meta = {k: np.full(n, np.nan, dtype=np.float32)
            for k in ('endpoint_ratio', 'nonlocal_contact_ratio', 'winding', 'spacing_cv')}
    valid = np.zeros(n, bool)
    loop_like = np.zeros(n, bool)
    rows, records = [], []
    for f in range(n):
        original = extract_frame_skeleton(source, f)
        try:
            if f in manual:
                final, debug = correct_problematic_coil(original, manual[f], num_points, reverse,
                                                        adjacent_points, strength, iterations)
                records.append(dict(video_key=video_key, frame_index=f,
                                    selected_point_number=manual[f], **debug))
                rows.append(dict(video_key=video_key, frame_index=f, selected_point_number=manual[f],
                                 **{k: debug[k] for k in ('bridge_distance', 'rerouted_max_turn_degrees',
                                                          'smoothed_max_turn_degrees', 'rerouted_bending_energy',
                                                          'smoothed_bending_energy', 'final_spacing_cv')}))
            else:
                final = resample_polyline(original, num_points).astype(np.float32)
        except ValueError:
            continue                      # missing / degenerate frame stays NaN
        out[f] = final
        valid[f] = True
        meta['spacing_cv'][f] = spacing_cv(final)
        m = skeleton_loop_metrics(final)
        loop_like[f] = m['loop_like']
        for k in ('endpoint_ratio', 'nonlocal_contact_ratio', 'winding'):
            meta[k][f] = m[k]
    metadata = pd.DataFrame(dict(video_key=video_key, frame_index=np.arange(n, dtype=np.int32),
                                 valid=valid, was_manually_corrected=np.isin(np.arange(n), list(manual)),
                                 selected_point_number=[manual.get(i, np.nan) for i in range(n)],
                                 loop_like_after_correction=loop_like, **meta))
    return out, metadata, rows, records


# ---------------------------------------------------------------------------
# 9b - rounding the reroute junctions (rerouted_smoothed/smooth_junctions.py)
# ---------------------------------------------------------------------------
def _arc(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def count_self_crossings(p):
    """Number of proper crossings between non-adjacent polyline segments."""
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]
    count = 0
    for i in range(len(p) - 1):
        for j in range(i + 2, len(p) - 1):
            a, b, c, d = p[i], p[i + 1], p[j], p[j + 1]
            if (cross(b - a, c - a) * cross(b - a, d - a) < -1e-9
                    and cross(d - c, a - c) * cross(d - c, b - c) < -1e-9):
                count += 1
    return count


def _round_once(p, center, lam, window=6):
    """Minimise |q-p|^2 + lam*|D2 q|^2 over points within `window` of `center`
    (endpoints fixed), then spline-resample to the same number of points."""
    n = len(p)
    D = np.diff(np.eye(n), n=2, axis=0)
    i = np.arange(n)
    free = np.flatnonzero((abs(i - center) <= window) & (i > 0) & (i < n - 1))
    fixed = np.setdiff1d(i, free)
    A = np.eye(n) + lam * D.T @ D
    q = p.copy()
    q[free] = np.linalg.solve(A[np.ix_(free, free)], p[free] - A[np.ix_(free, fixed)] @ p[fixed])
    s = _arc(q)
    dense = CubicSpline(s, q, bc_type='natural')(np.linspace(0, s[-1], 1200))
    final = resample_polyline(dense, n).astype(np.float32)
    final[[0, -1]] = p[[0, -1]]
    return final


def round_reroute_junctions(rerouted, raw, corrections, reverse=True, video_key='',
                            strengths=(32., 16., 8., 4., 2., 1.), max_move=0.03, max_length_change=0.03,
                            **coil_kwargs):
    """Apply 9b to the corrected frames of one recording.

    rerouted    : output of `reroute_recording` (frames, N, 2)
    raw         : the original skeletons it was made from (to locate each bridge)
    corrections : same list as for `reroute_recording`
    The strongest smoothing whose largest point shift is <= max_move*length, whose
    length change is <= max_length_change, and which adds no self-crossing is kept.
    Returns (skeletons, list of per-frame change rows).
    """
    after = rerouted.copy()
    n_pts = rerouted.shape[1]
    rows = []
    for f, point in corrections:
        f = int(f)
        p = rerouted[f].astype(float)
        _, debug = correct_problematic_coil(extract_frame_skeleton(raw, f), int(point), n_pts,
                                            reverse, **coil_kwargs)
        a = _arc(debug['smoothed'])
        fraction = np.mean(a[list(debug['junction_indices'])]) / a[-1]
        if reverse:
            fraction = 1 - fraction
        center = fraction * (n_pts - 1)
        old_len = _arc(p)[-1]
        for lam in strengths:
            q = _round_once(p, center, lam)
            move = np.linalg.norm(q - p, axis=1).max()
            dlen = (_arc(q)[-1] - old_len) / old_len
            if move <= max_move * old_len and abs(dlen) <= max_length_change \
                    and count_self_crossings(q) <= count_self_crossings(p):
                break
        else:
            raise RuntimeError(f'No acceptable smoothing candidate: {video_key}, frame {f}')
        after[f] = q
        near = abs(np.arange(1, n_pts - 1) - center) <= 6
        rows.append(dict(video_key=video_key, frame_index=f, junction_index=float(center),
                         smoothing_strength=lam, max_point_displacement_px=float(move),
                         length_change_percent=float(dlen * 100),
                         junction_max_turn_before_deg=float(local_turn_degrees(p)[near].max()),
                         junction_max_turn_after_deg=float(local_turn_degrees(q)[near].max()),
                         self_crossings_before=count_self_crossings(p),
                         self_crossings_after=count_self_crossings(q)))
    return after, rows


# ---------------------------------------------------------------------------
# 9c - opening-consistency (opening_consistent/adjust_openings.py)
# ---------------------------------------------------------------------------
def body_length(p):
    return np.linalg.norm(np.diff(p, axis=-2), axis=-1).sum(axis=-1)


def opening_steps(x):
    """Per-frame movement of the 'opening' (mid-point of the two ends relative
    to the body centre), as a fraction of body length."""
    L = body_length(x)
    opening = x[:, [0, -1]].mean(1) - x.mean(1)
    return np.r_[0, np.linalg.norm(np.diff(opening, axis=0), axis=1) / ((L[:-1] + L[1:]) / 2)]


def adjust_opening_jump(x, frame, half_window=5, n_anchor=2):
    """Re-estimate frames frame-3..frame+3 (with the defaults) from the anchors.

    In an 11-frame window, the first and last `n_anchor` frames are fixed. The
    centred, length-normalised interior frames minimise deviation from the
    observed shapes plus a temporal second-difference penalty (weight 1 at the
    ends of the body, ~0.25 at mid-body, so the ends move most). Each result is
    resampled and restored to its frame's centroid and length.
    Returns (adjusted float32 array, indices of changed frames).
    """
    n_pts = x.shape[1]
    ids = np.arange(frame - half_window, frame + half_window + 1)
    w = len(ids)
    p = x[ids]
    center = p.mean(1)
    L = body_length(p)
    u = (p - center[:, None, :]) / L[:, None, None]
    D = np.diff(np.eye(w), n=2, axis=0)
    free = np.arange(n_anchor, w - n_anchor)
    fixed = np.r_[np.arange(n_anchor), np.arange(w - n_anchor, w)]
    q = u.copy()
    for j in range(n_pts):
        weight = .25 + .75 * abs(2 * j / (n_pts - 1) - 1) ** 2
        A = np.eye(w) + weight * (D.T @ D)
        q[free, j] = np.linalg.solve(A[np.ix_(free, free)], u[free, j] - A[np.ix_(free, fixed)] @ u[fixed, j])
    result = x.copy()
    for i in free:
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[i], axis=0), axis=1))]
        pp = np.column_stack([np.interp(np.linspace(0, a[-1], n_pts), a, q[i, :, k]) for k in (0, 1)])
        result[ids[i]] = (pp - pp.mean(0)) * L[i] / body_length(pp) + center[i]
    return result.astype(np.float32), ids[free]


def circle_mask(x):
    """Frames where the worm is coiled into a near-circle."""
    d = np.diff(x, axis=1)
    L = body_length(x)
    rel = x - x.mean(1)[:, None, :]
    gap = np.linalg.norm(x[:, 0] - x[:, -1], axis=1) / L
    theta = np.unwrap(np.arctan2(d[:, :, 0], d[:, :, 1]), axis=1)
    turns = abs(theta[:, -1] - theta[:, 0]) / (2 * np.pi)
    r = np.linalg.norm(rel, axis=2)
    return (gap < .15) & (turns > .65) & (turns < 1.35) & (r.std(1) / r.mean(1) < .35)


def audit_openings(x, checked):
    """Within `checked` frames, flag opening jumps (opening moves > 8% of length
    while the outline barely changes) and point-order reversals."""
    L = body_length(x)
    rel = x - x.mean(1)[:, None, :]
    opening = opening_steps(x)
    flags, reversals = [], []
    for i in np.flatnonzero(checked):
        if i == 0:
            continue
        a, b = rel[i - 1], rel[i]
        scale = (L[i - 1] + L[i]) / 2
        d = cdist(a, b)
        outline = np.sqrt((np.mean(d.min(0) ** 2) + np.mean(d.min(1) ** 2)) / 2) / scale
        fwd = np.linalg.norm(a[[0, -1]] - b[[0, -1]], axis=1)
        rev = np.linalg.norm(a[[0, -1]] - b[[-1, 0]], axis=1)
        paired = (fwd if fwd.sum() <= rev.sum() else rev).max() / scale
        same = np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))) / scale
        flipped = np.sqrt(np.mean(np.sum((a - b[::-1]) ** 2, axis=1))) / scale
        if opening[i] > .08 and paired > .08 and outline < .04:
            flags.append(int(i))
        if flipped + .03 < same and flipped < .08:
            reversals.append(int(i))
    return dict(opening_jump_frames=flags, point_order_reversal_frames=reversals)


def find_opening_jumps(x, threshold=0.08):
    """Candidate frames for 9c: opening jumps inside coiled stretches."""
    from scipy.ndimage import maximum_filter1d
    x = np.asarray(x, float)
    ok = np.isfinite(x).all(axis=(1, 2))
    checked = (maximum_filter1d(np.where(ok, circle_mask(np.nan_to_num(x)), False).astype(int), size=7) > 0) & ok
    return audit_openings(x, checked)['opening_jump_frames']


def apply_opening_adjustments(x, event_frames, video_key=''):
    """Run `adjust_opening_jump` for each listed frame and check the result
    (no new self-crossings, bounded shifts, the jump reduced below 6% of length,
    every step in the edited block below 8%). Returns (array, rows)."""
    y = x.astype(float)
    rows = []
    for f in event_frames:
        before = opening_steps(y)
        new, changed = adjust_opening_jump(y, int(f))
        new = new.astype(float)
        after = opening_steps(new)
        for j in changed:
            if count_self_crossings(new[j]) > count_self_crossings(y[j]):
                raise RuntimeError(f'{video_key} frame {j}: new self-intersection')
            move = float(np.linalg.norm(new[j] - y[j], axis=1).max())
            if move / body_length(y[j]) >= .12:
                raise RuntimeError(f'{video_key} frame {j}: excessive displacement')
        bounds = np.arange(changed[0], changed[-1] + 2)
        if not (after[f] < before[f] * .6 and after[f] < .06 and after[bounds].max() < .08):
            raise RuntimeError(f'{video_key} frame {f}: opening jump not resolved')
        rows.append(dict(video_key=video_key, event_frame=int(f), edited_start=int(changed[0]),
                         edited_end=int(changed[-1]), opening_step_before=float(before[f]),
                         opening_step_after=float(after[f])))
        y = new
    return y.astype(np.float32), rows
