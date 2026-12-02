"""
High-level wrappers: one call per stage, so the notebook (or a batch script)
only has to pass paths and parameters.
"""
import os

import numpy as np

from . import classical, heatmap_skeleton, postprocess as pp
from .video_io import video_info, get_crop_box


def run_classical(video_path, cell, num_samples=500, inner_mask_width=9, inner_mask_std=0.8,
                  movement_threshold=50, margin=5, num_points=30, smoothing=5,
                  dist_threshold=9, impute_max_gap=3, out_points=30, max_frames=None):
    """Classical skeletons for one well of one video (bgmf_resolvecoil.ipynb).

    Returns a dict with the final (n_frames, out_points, 2) array under
    'skeletons' plus the intermediates for inspection.
    """
    _, _, w, h = video_info(video_path)
    box = get_crop_box(cell, (h, w), margin)

    moving, scores = classical.detect_movement_pixel_based(
        video_path, box, movement_threshold=movement_threshold, max_frames=max_frames)
    background = classical.estimate_background(video_path, box, num_samples, moving, max_frames)
    dark_mask = classical.create_inner_dark_regions_mask(
        background, exclude_border_width=inner_mask_width, std=inner_mask_std)

    pix, ends, ordered = classical.skeletonize_video_classical(video_path, box, background, dark_mask,
                                                          max_frames=max_frames)
    smoothed = pp.smooth_all_skeletons(ordered, num_points=num_points, smoothing=smoothing)
    oriented, oriented_ends = pp.create_consistent_head(
        pix, ends, smoothed, dist_threshold=dist_threshold, num_points=num_points,
        smoothing=smoothing, loop_strategy='break', min_prev_len=0, heatmap_rules=False)
    if impute_max_gap:
        imputed = pp.impute_skeletons_sparse(oriented_ends, oriented, max_gap=impute_max_gap)
        oriented, oriented_ends = pp.apply_imputation(oriented, oriented_ends, imputed)
    final = pp.get_equidistant_skeletons(oriented, num_points=out_points)
    return dict(box=box, background=background, dark_mask=dark_mask,
                movement_scores=scores, pixel_skeletons=pix, endpoints=ends,
                ordered=ordered, oriented=oriented, oriented_endpoints=oriented_ends,
                skeletons=final)


def run_heatmap_skeletons(heatmaps, num_points=25, smoothing=3, max_len=40, min_points=18,
                          dist_threshold=20, impute_max_gap=10):
    """Heatmaps (n, 72, 72) -> skeletons (n, num_points, 2) (skeletonize.ipynb)."""
    pix, ends, ordered = heatmap_skeleton.skeletonize_heatmaps(heatmaps)
    smoothed = pp.smooth_all_skeletons(ordered, num_points=num_points, smoothing=smoothing,
                                       max_len=max_len)
    oriented, oriented_ends = pp.create_consistent_head(
        pix, ends, smoothed, dist_threshold=dist_threshold, num_points=num_points,
        smoothing=smoothing, loop_strategy='deform', min_prev_len=15, heatmap_rules=True)
    imputed = pp.impute_skeletons_sparse(oriented_ends, oriented, pixel_skels=pix,
                                         min_points=min_points, max_gap=impute_max_gap)
    oriented, oriented_ends = pp.apply_imputation(oriented, oriented_ends, imputed)
    print(f"Imputed/cleared frames: {len(imputed)}")
    return dict(pixel_skeletons=pix, endpoints=ends, ordered=ordered, imputed=imputed,
                skeletons=pp.to_array(oriented, num_points))


def save_with_cross_video_orientation(skeletons, out_file, prev_file=None):
    """Save, first reversing if needed so the head matches the previous video's
    last frame (used when there is no head/tail classifier)."""
    if prev_file is not None and os.path.exists(prev_file):
        skeletons = pp.compare_video_endpoints(np.load(prev_file), skeletons)
    os.makedirs(os.path.dirname(out_file) or '.', exist_ok=True)
    np.save(out_file, skeletons)
    return skeletons


def curate_recording(raw, corrections=(), opening_events=None, video_key='', num_points=30,
                     reverse=True):
    """Stage 9 for one recording: reroute listed coils (9a), round their
    junctions (9b), smooth opening jumps (9c).

    raw            : final skeletons (frames, points, 2)
    corrections    : [(frame, selected_point_number), ...] coils to reroute
    opening_events : frames whose opening jump to smooth; None = use the frames
                     `posture.find_opening_jumps` flags (check them first!)
    Returns dict with 'skeletons' (frames, num_points, 2) and per-step records.
    """
    import warnings
    from . import posture
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rerouted, metadata, reroute_rows, records = posture.reroute_recording(
            raw, corrections, video_key, num_points, reverse)
    rounded, rounding_rows = posture.round_reroute_junctions(rerouted, raw, corrections, reverse,
                                                             video_key)
    found = posture.find_opening_jumps(rounded)
    events = found if opening_events is None else list(opening_events)
    final, opening_rows = posture.apply_opening_adjustments(rounded, events, video_key)
    return dict(skeletons=final, rerouted=rerouted, rounded=rounded, metadata=metadata,
                reroute_rows=reroute_rows, rounding_rows=rounding_rows, opening_rows=opening_rows,
                found_opening_jumps=found, preview_records=records,
                warnings=[str(w.message) for w in caught])
