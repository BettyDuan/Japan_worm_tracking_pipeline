"""
Stage 10 - Posture + motion GMM (optional): a statistical model of what worm
shapes, and shape changes, look like.

Each skeleton becomes 29 tangent angles (direction of each segment, mean
removed - so position, size and rotation don't matter). Every training posture
is added four times (as is, head<->tail reversed, mirrored, both) so the model
assumes nothing about which end is the head or which way the worm bends.

  * posture model: PCA to 6 coefficients, standardised, 8-component
    full-covariance GaussianMixture (reg_covar 0.02).
  * motion model: a second 8-component GMM on pairs (posture now, posture
    1/14 s later), the later one interpolated between 20 fps frames so the
    step matches a 14 fps target recording.

Training uses every 8th frame of the curated recordings (stage 9 output).
Ported unchanged from gmm_posture_model/skeleton_only_pipeline.py (train) and
gmm_posture_model/train_gmm.py (export). The .npz exports are plain arrays,
so a tracker can use the model without scikit-learn.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _length(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def resample(p, n=30):
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or len(p) < 3:
        raise ValueError('Invalid geometry')
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p = p[np.r_[True, d > 1e-8]]
    if len(p) < 3:
        raise ValueError('Degenerate geometry')
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, arc[-1], n), arc, p[:, k]) for k in (0, 1)])


def theta(p):
    """29 tangent angles of the 30-point resampled curve, mean removed.
    `p` is in (x, y) order."""
    d = np.diff(resample(p, 30), axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return a - a.mean()


def variants(t):
    """As is, reversed, mirrored, reversed + mirrored."""
    return np.stack([t, t[::-1], -t, -t[::-1]])


def train(files, out=None, stride=8, n_components=6, n_mixture=8, seed=42):
    """Fit the posture and motion GMMs on curated skeleton files.

    files : paths to (frames, points, 2) arrays in (row, column) order
    out   : if given, writes japan_shape_motion.joblib and training_report.json there
    Returns the model dict (pca, scaler, shape, motion, calibration numbers).
    """
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    features, pairs, records = [], [], []
    for p in files:
        x = np.load(p, allow_pickle=False)[..., [1, 0]].astype(float)   # -> (x, y)
        ts = np.array([theta(a) for a in x])
        for f in range(0, len(x) - 3, stride):
            current, a, b = ts[f], ts[f + 1], ts[f + 2]
            # keep consecutive postures in the same point order
            if np.mean((a[::-1] - current) ** 2) < np.mean((a - current) ** 2):
                a = a[::-1]
            if np.mean((b[::-1] - a) ** 2) < np.mean((b - a) ** 2):
                b = b[::-1]
            nxt = (4 / 7) * a + (3 / 7) * b        # 1/14 s later, from 20 fps frames
            features.extend(variants(current))
            if np.mean((nxt - current) ** 2) < .25:
                pairs.extend(zip(variants(current), variants(nxt)))
        records.append(dict(path=str(Path(p).resolve()), sha256=_sha(p), frames=len(x)))
        print('TRAIN', Path(p).stem, flush=True)
    features, pairs = np.array(features), np.array(pairs)
    pca = PCA(n_components=n_components, random_state=seed).fit(features)
    scaler = StandardScaler().fit(pca.transform(features))
    z = scaler.transform(pca.transform(features))
    a = scaler.transform(pca.transform(pairs[:, 0]))
    b = scaler.transform(pca.transform(pairs[:, 1]))
    gmm = dict(covariance_type='full', reg_covar=.02, max_iter=150, n_init=1, random_state=seed)
    shape = GaussianMixture(n_mixture, **gmm).fit(z)
    motion = GaussianMixture(n_mixture, **gmm).fit(np.c_[a, b])
    residual = np.mean((features - pca.inverse_transform(pca.transform(features))) ** 2, axis=1)
    model = dict(pca=pca, scaler=scaler, shape=shape, motion=motion,
                 score_center=float(np.median(-shape.score_samples(z))),
                 score_scale=float(max(np.std(shape.score_samples(z)), 1.)),
                 residual_p99=float(np.quantile(residual, .99)), training=records,
                 training_fps=20., target_fps=14.,
                 step_p99=float(np.quantile(np.mean((b - a) ** 2, axis=1), .99)),
                 converged=dict(shape=bool(shape.converged_), motion=bool(motion.converged_)))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out / 'japan_shape_motion.joblib')
        (out / 'training_report.json').write_text(json.dumps(
            {k: v for k, v in model.items() if k not in ('pca', 'scaler', 'shape', 'motion')}, indent=2))
    return model


def export_npz(model, out):
    """Write the plain-array files the tracker loads:
    japan_shape.npz   (PCA + posture GMM + 29->100 angle interpolation)
    japan_reroute.npz (PCA + posture GMM + motion GMM)."""
    out = Path(out)
    pca, scaler, shape, motion = model['pca'], model['scaler'], model['shape'], model['motion']
    interp = np.stack([CubicSpline(np.linspace(0, 1, 29), e, bc_type='natural')(np.linspace(0, 1, 100))
                       for e in np.eye(29)], axis=1)
    common = dict(pca_components=pca.components_, pca_mean=pca.mean_, scaler_mean=scaler.mean_,
                  scaler_scale=scaler.scale_, score_center=model['score_center'],
                  score_scale=model['score_scale'])
    joblib_file = out / 'japan_shape_motion.joblib'
    sha = _sha(joblib_file) if joblib_file.exists() else ''
    np.savez(out / 'japan_shape.npz', **common, gmm_means=shape.means_, gmm_covariances=shape.covariances_,
             gmm_weights=shape.weights_, angle_interpolation=interp,
             provenance=json.dumps(dict(source=str(joblib_file), sha256=sha,
                                        training='eight curated Japan skeleton sequences',
                                        components=pca.n_components_, gmm_components=shape.n_components)))
    np.savez(out / 'japan_reroute.npz', **common, shape_weights=shape.weights_, shape_means=shape.means_,
             shape_covariances=shape.covariances_, motion_weights=motion.weights_,
             motion_means=motion.means_, motion_covariances=motion.covariances_,
             residual_p99=model['residual_p99'],
             provenance=json.dumps(dict(source=str(joblib_file), sha256=sha)))


def compare_exports(reference_npz, new_npz):
    """Max |difference| between two japan_shape.npz exports, after matching PCA
    axis signs (an axis can flip between scikit-learn versions; the model is
    the same). Returns (signs, {array: max_abs_difference})."""
    ref, new = np.load(reference_npz), np.load(new_npz)
    s = np.sign((ref['pca_components'] * new['pca_components']).sum(1))
    pairs = (('pca_components', new['pca_components'] * s[:, None]),
             ('gmm_weights', new['gmm_weights']), ('gmm_means', new['gmm_means'] * s),
             ('gmm_covariances', new['gmm_covariances'] * np.outer(s, s)),
             ('angle_interpolation', new['angle_interpolation']))
    return s.astype(int).tolist(), {k: float(np.abs(ref[k] - b).max()) for k, b in pairs}


def posture_score(skeletons, model):
    """Posture-model negative log-likelihood per frame (lower = more typical),
    best over the four head/mirror variants. NaN frames give NaN.
    `skeletons` in (row, column) order."""
    out = np.full(len(skeletons), np.nan)
    for i, s in enumerate(np.asarray(skeletons, float)):
        if not np.isfinite(s).all():
            continue
        z = model['scaler'].transform(model['pca'].transform(variants(theta(s[:, [1, 0]]))))
        out[i] = -model['shape'].score_samples(z).max()
    return out
