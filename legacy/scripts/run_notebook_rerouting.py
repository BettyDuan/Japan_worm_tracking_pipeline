"""Run only preparation from the supplied notebook, retaining its geometry code."""
from pathlib import Path
import ast, hashlib, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent  # notebook copied next to this folder
SOURCE = OUT.parent / 'skeletons_examples'
NOTEBOOK = ROOT / 'GMM_coil&posture_dataprep.ipynb'
notebook_bytes = NOTEBOOK.read_bytes()
nb = json.loads(notebook_bytes)
cell = lambda index: ''.join(nb['cells'][index]['source'])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
settings_names = {'POSTURE_NUM_POINTS', 'SMOOTH_ADJACENT_POINTS',
                  'LOCAL_SMOOTH_STRENGTH', 'LOCAL_SMOOTH_ITERATIONS',
                  'REVERSE_CORRECTED', 'RECORDINGS'}
settings = {}
for statement in ast.parse(cell(1)).body:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        name = getattr(statement.targets[0], 'id', '')
        if name in settings_names:
            settings[name] = ast.literal_eval(statement.value)
assert settings.keys() == settings_names
inputs = [SOURCE / f"c{r['cell_id']}_v{r['video_number']}_skeletons.npy"
          for r in settings['RECORDINGS']]
assert len(inputs) == 8 and all(p.is_file() for p in inputs)
assert not list(OUT.glob('*_corrected_equidistant.npy')), 'Refusing to overwrite outputs'
input_hashes = {str(p): sha(p) for p in inputs}

def progress(items, desc):
    print(desc, flush=True)
    return items

env = dict(settings, np=np, pd=pd, Path=Path, warnings=warnings,
           CELL_DIR=SOURCE, OUTPUT_DIR=OUT, CORRECTED_DIR=OUT,
           tqdm=progress, display=lambda table: print(table.to_string(index=False)))
# The complete geometry functions are executed verbatim from the notebook.
exec(compile(cell(2), str(NOTEBOOK) + ':cell2', 'exec'), env)
prepare = cell(3)
original_path_code = "CELL_DIR / f'cell{cell_id}' / 'skeletons'\n        / f'{video_key}_skeletons.npy'"
assert prepare.count(original_path_code) == 1
prepare = prepare.replace(original_path_code, "CELL_DIR / f'{video_key}_skeletons.npy'")
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter('always')
    exec(compile(prepare, str(NOTEBOOK) + ':cell3_local_paths', 'exec'), env)
    exec(compile(cell(5), str(NOTEBOOK) + ':cell5_validation', 'exec'), env)

# Check output frame count/order, requested edits, and all unlisted frames.
validation = []
for recording, src in zip(settings['RECORDINGS'], inputs):
    key = src.stem.removesuffix('_skeletons')
    raw = np.load(src, allow_pickle=False)
    saved = np.load(OUT / f'{key}_skeletons_corrected_equidistant.npy', allow_pickle=False)
    assert saved.shape == (len(raw), settings['POSTURE_NUM_POINTS'], 2)
    corrections = dict(recording['corrections'])
    assert sha(src) == input_hashes[str(src)]
    invalid = []
    for frame in range(len(raw)):
        original = env['extract_frame_skeleton'](raw, frame)
        try:
            if frame in corrections:
                expected, debug = env['correct_problematic_coil'](original, corrections[frame])
                # Independent check of the prescribed point-order change.
                junction = corrections[frame] - 1
                order = list(range(junction + 1)) + list(range(len(original)-1, junction, -1))
                np.testing.assert_array_equal(debug['rerouted'], original[order])
                np.testing.assert_array_equal(debug['smoothed'][[0, -1]], debug['rerouted'][[0, -1]])
                endpoints = debug['smoothed'][[-1, 0]] if settings['REVERSE_CORRECTED'] else debug['smoothed'][[0, -1]]
                np.testing.assert_allclose(saved[frame, [0, -1]], endpoints, atol=1e-5)
            else:
                expected = env['resample_polyline'](original, settings['POSTURE_NUM_POINTS']).astype(np.float32)
            np.testing.assert_array_equal(saved[frame], expected)
        except ValueError:
            assert frame not in corrections
            assert np.isnan(saved[frame]).all()
            invalid.append(frame)
    validation.append(dict(recording=key,source_shape=list(raw.shape),output_shape=list(saved.shape),
                           rerouted_frames=sorted(corrections),invalid_frames=invalid,
                           source_unchanged=True,all_saved_frames_match_notebook=True))
assert len(env['preview_records']) == sum(len(r['corrections']) for r in settings['RECORDINGS']) == 29
assert sha(NOTEBOOK) == hashlib.sha256(notebook_bytes).hexdigest()

PREVIEWS = OUT / 'previews'
PREVIEWS.mkdir(exist_ok=True)
records = env['preview_records']

def draw(ax, points, title, junction=None):
    xy = points[:, [1, 0]]
    pieces = np.stack([xy[:-1], xy[1:]], axis=1)
    lc = LineCollection(pieces, cmap='viridis', norm=plt.Normalize(0, 1), linewidths=2.5)
    lc.set_array(np.linspace(0, 1, len(pieces)))
    ax.add_collection(lc)
    ax.scatter(xy[:, 0], xy[:, 1], c=np.linspace(0, 1, len(xy)), cmap='viridis', s=12, zorder=3)
    ax.scatter(*xy[0], marker='x', s=65, color='#df3b3b', zorder=5)
    ax.scatter(*xy[-1], marker='o', s=45, facecolors='none', edgecolors='black', zorder=5)
    if junction is not None:
        bridge = xy[list(junction)]
        ax.plot(bridge[:, 0], bridge[:, 1], color='#e64c30', linewidth=3, linestyle='--', zorder=4)
        ax.scatter(bridge[:, 0], bridge[:, 1], marker='s', s=90, facecolors='none', edgecolors='#e64c30', zorder=5)
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_color('#dde3e8')

def render(items, path):
    fig, axes = plt.subplots(len(items), 3, figsize=(11, 3.2*len(items)), squeeze=False)
    fig.patch.set_facecolor('white')
    for row, rec in enumerate(items):
        label = f"{rec['video_key']} | frame {rec['frame_index']}"
        draw(axes[row, 0], rec['original'], label+'\nOriginal (25 points)')
        draw(axes[row, 1], rec['rerouted'], 'Rerouted\nRed dashed line: new bridge', rec['junction_indices'])
        draw(axes[row, 2], rec['final'], 'Saved result\nLocally smoothed; 30 points')
        xy = np.concatenate([rec[k][:, [1, 0]] for k in ('original', 'rerouted', 'final')])
        low, high = xy.min(0), xy.max(0)
        center = (low+high)/2; radius = max(high-low)*.60
        for ax in axes[row]:
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]+radius, center[1]-radius)
    fig.suptitle('Japan skeletons: notebook rerouting', fontsize=17, y=.995)
    fig.text(.5, .012, 'Frame indices are zero-based. Red × = first point; black circle = last point.\n'
             'Colors follow point order; the notebook reverses corrected curves. These markers do not identify head/tail.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .96))
    fig.savefig(path, dpi=150, facecolor='white'); plt.close(fig)

picks = [('c19_v1', 5887), ('c73_v1', 4929), ('c19_v5', 3873)]
chosen = [next(r for r in records if (r['video_key'], r['frame_index']) == key) for key in picks]
render(chosen, PREVIEWS/'rerouting_examples.png')
pages = []
for start in range(0, len(records), 4):
    name=f'all_corrections_{start//4+1:02d}.png'
    render(records[start:start+4], PREVIEWS/name); pages.append(name)
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Japan skeleton rerouting</title>'
    '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}img{width:100%}</style>'
    '<h1>29 notebook reroutes across eight recordings</h1>'
    '<p>Each output has 10,000 frames and 30 body points in row,column order. Unlisted frames are resampled only. '
    'Original files are preserved. Red × and black circle mark point order, not biological head/tail.</p>'
    '<p><a href="coil_correction_manifest.csv">Correction manifest</a> · <a href="README.txt">Methods and loading</a></p>'
    +''.join(f'<img loading="lazy" src="previews/{name}" alt="Rerouting comparisons {i+1}">' for i,name in enumerate(pages)))
(OUT/'README.txt').write_text('Notebook-exact Japan skeleton rerouting\n\n'
    'Source: GMM_coil&posture_dataprep.ipynb, preparation cells 1-5 only. No GMM training or inference was run. '
    'Only the source/output paths were adapted; the geometry functions, frame lists and settings are unchanged.\n\n'
    'Eight *_skeletons_corrected_equidistant.npy files: float32, shape (10000,30,2), coordinates (row,column). '
    'Source files have 25 points per frame. Frame indices are preserved and zero-based. All valid frames are '
    'resampled to 30 equal arc-length targets; only the 29 listed frames are rerouted. Counts: c19_v1=3, '
    'c73_v1=4, c19_v5=22; the other five recordings have zero reroutes.\n\n'
    'Rerouting connects the chosen internal point to the original last point, then traverses the remaining '
    'body points backwards. Junction smoothing: up to 3 adjacent points per side, strength 0.30, 3 iterations. '
    'REVERSE_CORRECTED=True reverses corrected curves after resampling, exactly as in the notebook. This does '
    'not establish biological head/tail consistency. Manual reroutes are prescribed references, not independently '
    'verified anatomical ground truth.\n\n'
    'all_posture_skeletons.npz combines all recordings with frame mapping and correction flags. '
    'coil_correction_manifest.csv lists each modified frame; posture_frame_metadata.csv and posture_video_summary.csv '
    'record processing results. Open index.html to inspect all 29 changes, or previews/rerouting_examples.png for three examples.\n\n'
    'Loading: a = numpy.load("c19_v1_skeletons_corrected_equidistant.npy"); '
    'a[5887] selects original source frame 5887. For XY plotting use a[..., [1,0]].\n')
(OUT/'verification.json').write_text(json.dumps(dict(notebook=str(NOTEBOOK),
    notebook_sha256=hashlib.sha256(notebook_bytes).hexdigest(),settings=settings,input_sha256=input_hashes,
    validation=validation,warnings=[str(w.message) for w in captured],
    output_sha256={p.name:sha(p) for p in OUT.glob('*.npy')}),indent=2))
print('DONE: eight saved arrays, 29 reroutes, original hashes unchanged; all frames checked.', flush=True)
