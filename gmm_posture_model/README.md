# Japan posture GMM (shape prior for the herm tracker)

## Folder contents

| Path | What it is |
|---|---|
| `train_gmm.py` | Runs `worm_pipeline.posture_gmm.train()` on `../opening_consistent/` and exports the two `.npz` files the tracker loads. (Stage 10 of `worm_tracking_pipeline.ipynb` does the same.) |
| `trained_model/japan_shape_motion.joblib` | The trained model (scikit-learn PCA, scaler, posture GMM, motion GMM). |
| `trained_model/training_report.json` | Training files (with sha256), score centre/scale, convergence. |
| `trained_model/japan_shape.npz` | Plain-array export used by wormtrack `shape.py`. |
| `trained_model/japan_reroute.npz` | Plain-array export used by wormtrack `rerouting.py`. |

Training data chain (stage 9 of the pipeline notebook; `worm_pipeline/posture.py`), each step a folder next to this one:

`skeletons_examples/` (originals) → `rerouted/` (29 hand-listed coil reroutes) → `rerouted_smoothed/` (junction smoothing) → `opening_consistent/` (3 coil-opening jumps smoothed) → **training**

## 1. Where the GMM is used

The herm tracker loads one frozen model and never trains anything. The same model is saved in two files:

| File | Contents | Used by |
|---|---|---|
| `models/japan_shape.npz` | PCA (6 coefficients) + 8-component posture GMM | `shape.py` `ShapeModel.nll`: the prior term (0.5 × NLL) in every Adam fit; also the head/tail step (`orientation.py:412`) |
| `models/japan_reroute.npz` | The same PCA and posture GMM (checked: identical numbers), plus a motion GMM (pairs of consecutive postures) | `rerouting.py`: the coil-route check on existing herm skeletons |

## 2. Where it was trained

Training is `train()` in `worm_pipeline/posture_gmm.py`, ported unchanged from `herm_route_pipeline/skeleton_only_pipeline.py` (a copy of that file is in `legacy/scripts/`). It was run once and saved as `herm_route_pipeline/models/japan_shape_motion.joblib`. The `.npz` files are plain-array copies of that model, so the tracker doesn't need scikit-learn.

What the training does:

- **Data:** the 8 Japan recordings (c19 v1/v5, c70 v1/v2, c73 v1/v2, c93 v1/v2), 10,000 frames each at 20 fps, from `opening_consistent/`.
- **Sampling:** every 8th frame. Each posture is turned into 30-point tangent angles.
- **Augmentation:** each posture is added in 4 versions: as is, reversed head↔tail, mirrored, and both. So the model assumes nothing about which end is the head or which way the worm bends.
- **Posture model:** PCA to 6 coefficients, standardized, then `GaussianMixture(8, full covariance, reg_covar 0.02)`.
- **Motion model:** a second 8-component GMM on (posture now, posture 1/14 s later). The 1/14 s posture is interpolated between Japan frames so the step matches the herm 14 fps frame rate.

## Retraining

```bash
cd <repository folder>
python gmm_posture_model/train_gmm.py
```

The output goes to `gmm_posture_model/retrained/` (or a folder given as the first argument). `trained_model/` is never overwritten. The script needs numpy, scipy, scikit-learn, joblib and threadpoolctl.

`japan_shape.npz` also stores `angle_interpolation`, a natural cubic spline that maps the 29 tangent angles to 100 angles; the tracker uses it to build 101-point curves.

**Check (1 Dec 2026, scikit-learn 1.5.2):** retraining reproduced the model in `trained_model/` to about 1e-13. The only difference is the sign of PCA axes 3 and 5, which comes from the scikit-learn version (the original was trained with 1.9.1). A flipped axis flips the coefficients on it too, so the model is equivalent. Still, if you use a retrained export in wormtrack, use both `.npz` files from the same run.
