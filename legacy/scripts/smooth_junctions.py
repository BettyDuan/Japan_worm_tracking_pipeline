"""Smooth only the 29 notebook-rerouted frames; preserve prior results."""
from pathlib import Path
import json,hashlib,warnings,shutil
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
JAPAN=OUT.parent
SOURCE=JAPAN/'rerouted'
ROOT=JAPAN.parent
manifest=pd.read_csv(SOURCE/'coil_correction_manifest.csv')
settings=json.loads((SOURCE/'verification.json').read_text())['settings']
nb=json.loads((ROOT/'GMM_coil&posture_dataprep.ipynb').read_text())
env=dict(settings,np=np,warnings=warnings)
exec(''.join(nb['cells'][2]['source']),env)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def arc(p):return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def smooth(p,center,lam):
    n=len(p); D=np.diff(np.eye(n),n=2,axis=0)
    free=np.flatnonzero((abs(np.arange(n)-center)<=6)&(np.arange(n)>0)&(np.arange(n)<n-1))
    fixed=np.setdiff1d(np.arange(n),free)
    A=np.eye(n)+lam*D.T@D
    q=p.copy()
    q[free]=np.linalg.solve(A[np.ix_(free,free)],p[free]-A[np.ix_(free,fixed)]@p[fixed])
    s=arc(q);dense=CubicSpline(s,q,bc_type='natural')(np.linspace(0,s[-1],1200))
    final=env['resample_polyline'](dense,30).astype(np.float32)
    final[[0,-1]]=p[[0,-1]]
    return final

def turns(p):
    d=np.diff(p,axis=0);theta=np.arctan2(d[:,0],d[:,1])
    return np.abs(np.angle(np.exp(1j*np.diff(theta))))*180/np.pi

def intersections(p):
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    count=0
    for i in range(len(p)-1):
        for j in range(i+2,len(p)-1):
            a,b,c,d=p[i],p[i+1],p[j],p[j+1]
            if cross(b-a,c-a)*cross(b-a,d-a)<-1e-9 and cross(d-c,a-c)*cross(d-c,b-c)<-1e-9:count+=1
    return count

assert not list(OUT.glob('*.npy')), 'Refusing to overwrite an existing run'
rows=[];examples=[];source_hashes={};filemap={}
for src in sorted(SOURCE.glob('*_skeletons_corrected_equidistant.npy')):
    key=src.name.split('_skeletons')[0];source_hashes[str(src)]=sha(src)
    before=np.load(src,allow_pickle=False);after=before.copy()
    edits=manifest[manifest.video_key==key]
    raw=np.load(JAPAN/f'{key}_skeletons.npy',allow_pickle=False)
    for row in edits.itertuples(index=False):
        f=int(row.frame_index);p=before[f].astype(float)
        _,debug=env['correct_problematic_coil'](raw[f],int(row.selected_point_number))
        a=arc(debug['smoothed']);fraction=np.mean(a[list(debug['junction_indices'])])/a[-1]
        if settings['REVERSE_CORRECTED']:fraction=1-fraction
        center=fraction*29
        old_length=arc(p)[-1]
        # Strength can be reduced if displacement, length or crossing guards fail.
        for lam in (32.,16.,8.,4.,2.,1.):
            q=smooth(p,center,lam)
            maxmove=np.linalg.norm(q-p,axis=1).max()
            lengthchange=(arc(q)[-1]-old_length)/old_length
            if maxmove<=.03*old_length and abs(lengthchange)<=.03 and intersections(q)<=intersections(p):break
        else:raise RuntimeError(f'No acceptable smoothing candidate: {key}, {f}')
        after[f]=q
        neighborhood=abs(np.arange(1,29)-center)<=6
        metrics=dict(video_key=key,frame_index=f,junction_index=float(center),smoothing_strength=lam,
            max_point_displacement_px=float(maxmove),length_change_percent=float(lengthchange*100),
            junction_max_turn_before_deg=float(turns(p)[neighborhood].max()),
            junction_max_turn_after_deg=float(turns(q)[neighborhood].max()),
            self_crossings_before=intersections(p),self_crossings_after=intersections(q))
        rows.append(metrics);examples.append(dict(metrics,before=p,after=q))
    ids=edits.frame_index.to_numpy(dtype=int)
    untouched=np.ones(len(before),bool);untouched[ids]=False
    np.testing.assert_array_equal(after[untouched],before[untouched])
    np.testing.assert_array_equal(after[:,[0,-1]],before[:,[0,-1]])
    assert after.shape==before.shape and np.array_equal(np.isfinite(after),np.isfinite(before))
    target=OUT/f'{key}_skeletons_rerouted_smoothed.npy'
    np.save(target,after)
    np.testing.assert_array_equal(np.load(target),after)
    assert sha(src)==source_hashes[str(src)]
    filemap[key]=target.name
    print(key, len(ids),'frames smoothed',flush=True)

assert len(filemap)==8 and len(rows)==29
pd.DataFrame(rows).to_csv(OUT/'smoothing_changes.csv',index=False)
with np.load(SOURCE/'all_posture_skeletons.npz',allow_pickle=False) as z:combined={k:z[k] for k in z.files}
combined['junction_smoothed']=np.zeros(len(combined['skeletons']),bool)
for key,name in filemap.items():
    ids=np.flatnonzero(combined['video_key']==key)
    result=np.load(OUT/name,allow_pickle=False)
    combined['skeletons'][ids]=result[combined['frame_index'][ids]]
    frames=manifest.loc[manifest.video_key==key,'frame_index'].to_numpy()
    combined['junction_smoothed'][ids]=np.isin(combined['frame_index'][ids],frames)
assert combined['junction_smoothed'].sum()==29
np.savez_compressed(OUT/'all_posture_skeletons_smoothed.npz',**combined)
shutil.copy2(SOURCE/'coil_correction_manifest.csv',OUT/'coil_correction_manifest.csv')

def display_curve(ax,p,color,label):
    s=arc(p);dense=CubicSpline(s,p,bc_type='natural')(np.linspace(0,s[-1],600))
    ax.plot(dense[:,1],dense[:,0],c=color,lw=2.5,label=label)
    ax.scatter(p[:,1],p[:,0],s=11,c=color,zorder=4)
    ax.scatter(p[0,1],p[0,0],s=65,marker='x',c='#dd4941',zorder=5)
    ax.scatter(p[-1,1],p[-1,0],s=50,facecolors='white',edgecolors='black',zorder=5)

def render(items,path):
    fig,axes=plt.subplots(len(items),3,figsize=(11,3.4*len(items)),squeeze=False)
    for i,r in enumerate(items):
        before,after=r['before'],r['after']
        for j,ax in enumerate(axes[i]):
            if j==0:display_curve(ax,before,'#7a8493','Previous')
            elif j==1:display_curve(ax,after,'#008c82','Smoothed')
            else:
                ax.plot(before[:,1],before[:,0],c='#aaaeb5',ls='--',lw=2,label='Previous')
                display_curve(ax,after,'#008c82','Smoothed')
            allp=np.concatenate([before,after]);center=(allp.min(0)+allp.max(0))/2
            radius=np.ptp(allp,axis=0).max()*.60
            ax.set_xlim(center[1]-radius,center[1]+radius);ax.set_ylim(center[0]+radius,center[0]-radius)
            ax.set_aspect('equal');ax.axis('off')
        axes[i,0].set_title(f"{r['video_key']} | frame {r['frame_index']}\nPrevious reroute",fontsize=11)
        axes[i,1].set_title('Rounded junction\nEndpoints preserved',fontsize=11)
        axes[i,2].set_title(f"Overlay\nLargest shift: {r['max_point_displacement_px']:.2f} px",fontsize=11)
    fig.suptitle('Smoother rerouting junctions',fontsize=18,y=.99)
    fig.text(.5,.015,'Dots are saved body points; curves interpolate them. Red × / black circle mark first / last points, not head / tail.\n'
        'Only the 29 rerouted frames were changed. This is geometric smoothing, without video-based anatomical validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.96));fig.savefig(path,dpi=150);plt.close(fig)

preview=OUT/'previews';preview.mkdir(exist_ok=True)
picks=[('c19_v1',5887),('c73_v1',4929),('c19_v5',3873)]
render([next(r for r in examples if (r['video_key'],r['frame_index'])==k) for k in picks],preview/'smoothing_examples.png')
pages=[]
for start in range(0,len(examples),4):
    name=f'smoothing_{start//4+1:02d}.png';render(examples[start:start+4],preview/name);pages.append(name)
summary=dict(recordings=8,frames=80000,smoothed_frames=29,untouched_frames=79971,
    endpoint_coordinates_unchanged=True,frame_order_and_point_order_preserved=True,
    max_displacement_px=max(r['max_point_displacement_px'] for r in rows),
    max_absolute_length_change_percent=max(abs(r['length_change_percent']) for r in rows),
    junction_turn_improved_frames=sum(r['junction_max_turn_after_deg']<r['junction_max_turn_before_deg'] for r in rows),
    anatomical_validation=False,source_sha256=source_hashes,files=filemap,
    output_sha256={name:sha(OUT/name) for name in filemap.values()})
(OUT/'verification.json').write_text(json.dumps(summary,indent=2))
(OUT/'README.txt').write_text('Rounded rerouting junctions\n\n'
    'Eight full-length arrays: 10000 frames x 30 points x 2 coordinates (row,column), float32. '
    'Only the 29 manually rerouted frames from the previous notebook output are changed. '
    'All other frames are exactly unchanged, including all five recordings without reroutes. '
    'Both endpoints, frame indexing and existing point direction are retained.\n\n'
    'Method: locate the notebook bridge by its arc position; optimize nearby body coordinates '
    '(within six point indices) with a squared-displacement plus second-difference bending penalty. '
    'Other control points and both endpoints are fixed. Strength starts at 32 and is reduced if needed '
    'to keep maximum displacement below 3% of body length, length change below 3%, and prevent additional '
    'polyline self-crossings. Fit a natural cubic spline and resample to 30 equal arc-length positions. '
    'Resampling can shift point positions outside the local optimization window.\n\n'
    'The smoother changes actual saved coordinates; it is not only a plot effect. '
    'The separate 30-point arrays are the primary outputs; all_posture_skeletons_smoothed.npz also '
    'combines them with original metadata and a junction_smoothed flag. '
    'smoothing_changes.csv records each edit, displacement, length change and junction turning angles. '
    'index.html shows all 29 comparisons. Original and earlier rerouted files are preserved. '
    'These are geometric estimates, not independently validated worm anatomy.\n')
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Smoothed reroutes</title>'
    '<style>body{font:16px system-ui;max-width:1150px;margin:30px auto;padding:20px}img{width:100%}</style>'
    '<h1>Rounded rerouting junctions</h1><p>29 changed frames; 79,971 unchanged. Both endpoints retained. '
    'Gray: prior reroute. Teal: saved smoothed result.</p><p><a href="smoothing_changes.csv">Per-frame changes</a> · '
    '<a href="README.txt">Method</a></p>'+''.join(f'<img loading="lazy" src="previews/{p}" alt="Smoothing comparisons">' for p in pages))
print(json.dumps({k:v for k,v in summary.items() if k not in ('source_sha256','output_sha256','files')},indent=2))
