"""Train the Japan posture + motion GMM and export the plain-array files the tracker loads.

    python gmm_posture_model/train_gmm.py [OUT_DIR]

Reads the eight opening_consistent/c*_skeletons_opening_consistent.npy arrays (stage 9 output),
runs worm_pipeline.posture_gmm.train(), and writes into OUT_DIR (default gmm_posture_model/retrained):
  japan_shape_motion.joblib, training_report.json
  japan_shape.npz    PCA + posture GMM + 29->100 angle interpolation  (tracker shape.py)
  japan_reroute.npz  PCA + posture GMM + motion GMM                   (tracker rerouting.py)
then compares the export with trained_model/. trained_model/ is never touched.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from worm_pipeline import posture_gmm  # noqa: E402

DATA = HERE.parent / 'opening_consistent'
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'retrained'
if (out / 'japan_shape_motion.joblib').exists():
    raise SystemExit(f'Refusing to overwrite {out}')

files = sorted(DATA.glob('c*_skeletons_opening_consistent.npy'))
if len(files) != 8:
    raise SystemExit(f'Expected eight opening_consistent arrays in {DATA}, found {len(files)}')
model = posture_gmm.train(files, out)
posture_gmm.export_npz(model, out)

signs, diffs = posture_gmm.compare_exports(HERE / 'trained_model' / 'japan_shape.npz', out / 'japan_shape.npz')
print('PCA axis signs vs trained_model:', signs)
for k, v in diffs.items():
    print(f'{k:20s} max |difference| vs trained_model: {v:.3g}')
print('wrote', out)
