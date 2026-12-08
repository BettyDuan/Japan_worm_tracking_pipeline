This pipeline generates accurate skeletons of hermaphrodite *C. elegans* to build a reference set for fitting Gaussian mixture models (GMMs) of worm body shape. These models are then used as a starting point to infer body shapes in the final dataset. This is a preparatory step, not the final tracking pipeline for hermaphrodites. The final pipeline will be available along with the publish of the paper.

# Worm tracking pipeline

Turns plate videos (one *C. elegans* per circular well) into a head-to-tail
skeleton for every frame: arrays of shape `(n_frames, n_points, 2)` with
`(row, column)` coordinates in crop pixels, NaN where the worm wasn't found,
point 0 = head. Optional later stages curate the skeletons and train a
posture + motion GMM used as a shape prior by the tracker.

```
plate video ─► 1 crop one well ─► 2 classical skeletons ─► 3 train U-Net(points to heatmaps)
                     │                                          │
                     └──────────► 4 U-Net heatmaps ◄────────────┘
                                        │
                     5 heatmap → skeleton (coils: direction-vector tracing)
                     6 head/tail (classifier; optional 6a trains it)
                     7 batch over videos   8 QC + overlay videos
                                        │refine and GMM for other uses
                     9 curate (coil reroutes, junctions, opening jumps)
                    10 posture + motion GMM
```

## From plate to tracked worm

The same frame from stabilized video 1, shown as the full plate, the chamber 73
crop, and the saved tracking overlay. The box identifies the selected chamber.

<a href="docs/assets/plate_to_tracking.png"><img src="docs/assets/plate_to_tracking.png" alt="Full plate, highlighted chamber 73, and tracked worm at frame 90" width="600"></a>

## Classical segmentation steps

Actual intermediate results from the classical branch at frame 90: chamber crop,
median background, background subtraction, Otsu-based mask cleanup, thinning,
and ordered centerline. The background uses 100 samples selected from moving
frames within the first 300 frames, matching the notebook's short-run settings.
This branch supplies skeleton labels for the later U-Net stage.

<a href="docs/assets/segmentation_steps.png"><img src="docs/assets/segmentation_steps.png" alt="Six classical segmentation steps for the same worm frame" width="560"></a>

Click any figure to inspect it at full resolution.

## Tracking preview

A 10-second excerpt (**4:09–4:19**, source frames **4482–4661** at 18 fps)
from the saved filtered tracking video `cell73_animation_filt_0-9000.mp4`,
for **chamber 73 in stabilized video 1**. The worm coils, straightens across
the central hole region, and coils again. Crossing the hole's position in this
view does not establish passage through the opening.

The colored curve shows the ordered skeleton; the blue dot marks its first
point. This is the legacy median-filtered tracking result, rather than the
short stage 8 trial run. The GIF is sampled at 12 fps; the MP4 retains 18 fps.

<a href="docs/assets/video1_coiling_frames4482-4661.gif"><img src="docs/assets/video1_coiling_frames4482-4661.gif" alt="Chamber 73 coiling and crossing the central hole region in stabilized video 1" width="280"></a>

[Watch or download the 10-second MP4](docs/assets/video1_coiling_frames4482-4661.mp4)

## Rerouting: before and after

Examples from stage 9a: the original point order (left), the rerouted path with
the new bridge highlighted in red (middle), and the locally smoothed result
resampled to 30 points (right). Rows identify each recording and zero-based
source frame. Colors indicate point order; endpoint symbols in these figures
mark the first and last points, not independently validated head/tail identities.

<a href="docs/assets/rerouting_examples.png"><img src="docs/assets/rerouting_examples.png" alt="Three examples of original, rerouted, and saved skeletons" width="560"></a>

## Junction smoothing: before and after

The same examples after stage 9b: previous reroute (gray), rounded junction
(teal), and an overlay of both. Both endpoints are preserved. Dots show saved
body coordinates, and curves interpolate them. These are geometric corrections;
the figures do not establish anatomical accuracy against the source video.

<a href="docs/assets/smoothing_examples.png"><img src="docs/assets/smoothing_examples.png" alt="Three examples comparing rerouted skeletons before and after junction smoothing" width="560"></a>

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook worm_tracking_pipeline.ipynb
```

Run the notebook from this folder. Edit the **Configuration** cell (video
number, well, which optional stages to run), then run it top to bottom. Each
stage has a markdown cell explaining what it does. `MAX_FRAMES` limits a run
to the first N frames for a quick test.

## Layout

| Path | What it is |
|---|---|
| `worm_tracking_pipeline.ipynb` | The whole pipeline, stage by stage, with explanations |
| `worm_pipeline/` | The code (below) |
| `gmm_posture_model/` | Trained posture + motion GMM used by the tracker (`trained_model/`), `train_gmm.py` to retrain it, README with details |
| `legacy/notebooks/` | The original exploratory notebooks this was built from |
| `legacy/scripts/` | Original one-off scripts, superseded by `worm_pipeline/posture.py` and `posture_gmm.py` |

| Module | Stage | What it does |
|---|---|---|
| `video_io` | 1 | Hough well detection, crop one well from every frame → HDF5, resize/normalise helpers |
| `classical` | 2 | movement-based median background, dark-region enhancement, segmentation, thinning |
| `skeleton_ops` | 2, 5 | endpoints, direction-vector path tracing (coils), spur pruning, retry logic |
| `postprocess` | 2, 5–8 | spline smoothing, head/tail consistency, closed-loop handling, gap filling, cross-video orientation, QC |
| `unet` | 3–4 | training set (curl oversampling, augmentation, target heatmaps), U-Net + OHEM loss, prediction |
| `heatmap_skeleton` | 5 | U-Net heatmap → ordered skeleton |
| `head_tail` | 6, 6a | head/tail classifier: apply per video, or train a new one |
| `posture` | 9 | coil rerouting, junction rounding, opening-jump smoothing |
| `posture_gmm` | 10 | posture + motion GMM training, plain-array export, scoring |
| `visualize` | all | plots and overlay videos |
| `pipeline` | 2, 5, 9 | one-call wrappers for whole stages |

## Data and models (not in git)

Large files are ignored by `.gitignore`. Put them in this folder:

| Path | Contents | Source |
|---|---|---|
| `corr_000001_stb.mp4`, … | stabilised plate videos (or `corr_000001/corr_000001_stb.mp4`) | lab data |
| `models/` | `best_coordinate_model*.keras` (U-Nets), `best_head_tail_model_c*.keras` (classifiers) | Google Drive `SSBD_WormData/cell_crop/` |
| `skeletons_examples/` | final skeletons of the 8 recordings used for the posture GMM | Drive `SSBD_WormData/cell_crop/cell*/skeletons/` |
| `rerouted/`, `rerouted_smoothed/`, `opening_consistent/` | stage 9 outputs (9a, 9b, 9c) used to train the saved GMM | regenerated exactly by stage 9 |
| `output/` | everything the notebook writes | generated |

The head/tail classifiers were trained in Drive `head_tail_identification.ipynb`
(now stage 6a). Stage 9 reproduces the saved `rerouted/`, `rerouted_smoothed/`
and `opening_consistent/` arrays bit for bit, and stage 10 reproduces
`gmm_posture_model/trained_model/` to ~1e-13.
