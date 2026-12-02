"""Two-sided local temporal adjustment of three explicitly requested opening jumps."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'rerouted_smoothed'
EVENTS={'c19_v1':6459,'c19_v5':3321,'c73_v1':3933}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def length(p):return np.linalg.norm(np.diff(p,axis=-2),axis=-1).sum(axis=-1)
def steps(x):
    L=length(x);opening=x[:,[0,-1]].mean(1)-x.mean(1)
    return np.r_[0,np.linalg.norm(np.diff(opening,axis=0),axis=1)/((L[:-1]+L[1:])/2)]

def adjust(x,f):
    ids=np.arange(f-5,f+6);p=x[ids];center=p.mean(1);L=length(p)
    u=(p-center[:,None,:])/L[:,None,None]
    D=np.diff(np.eye(11),n=2,axis=0);free=np.arange(2,9);fixed=np.array([0,1,9,10]);q=u.copy()
    for j in range(30):
        # Stronger temporal acceleration penalty at endpoints, weaker at midbody.
        weight=.25+.75*abs(2*j/29-1)**2
        A=np.eye(11)+weight*(D.T@D)
        q[free,j]=np.linalg.solve(A[np.ix_(free,free)],u[free,j]-A[np.ix_(free,fixed)]@u[fixed,j])
    result=x.copy()
    for i in free:
        a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q[i],axis=0),axis=1))]
        pp=np.column_stack([np.interp(np.linspace(0,a[-1],30),a,q[i,:,k]) for k in (0,1)])
        # Keep the measured frame's center and polyline body length.
        result[ids[i]]=(pp-pp.mean(0))*L[i]/length(pp)+center[i]
    return result.astype(np.float32),ids[free]

def crossings(p):
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    total=0
    for i in range(len(p)-1):
        for j in range(i+2,len(p)-1):
            a,b,c,d=p[i],p[i+1],p[j],p[j+1]
            total+=bool(cross(b-a,c-a)*cross(b-a,d-a)<-1e-9 and cross(d-c,a-c)*cross(d-c,b-c)<-1e-9)
    return total

def circle_mask(x):
    d=np.diff(x,axis=1);L=length(x);rel=x-x.mean(1)[:,None,:]
    gap=np.linalg.norm(x[:,0]-x[:,-1],axis=1)/L
    theta=np.unwrap(np.arctan2(d[:,:,0],d[:,:,1]),axis=1)
    turns=abs(theta[:,-1]-theta[:,0])/(2*np.pi)
    r=np.linalg.norm(rel,axis=2);cv=r.std(1)/r.mean(1)
    return (gap<.15)&(turns>.65)&(turns<1.35)&(cv<.35)

def audit(x,checked):
    L=length(x);rel=x-x.mean(1)[:,None,:];opening=steps(x);flags=[];reversals=[]
    for i in np.flatnonzero(checked):
        if i==0:continue
        a,b=rel[i-1],rel[i];scale=(L[i-1]+L[i])/2
        d=cdist(a,b);outline=np.sqrt((np.mean(d.min(0)**2)+np.mean(d.min(1)**2))/2)/scale
        forward=np.linalg.norm(a[[0,-1]]-b[[0,-1]],axis=1)
        reverse=np.linalg.norm(a[[0,-1]]-b[[-1,0]],axis=1)
        paired=(forward if forward.sum()<=reverse.sum() else reverse).max()/scale
        same=np.sqrt(np.mean(np.sum((a-b)**2,axis=1)))/scale
        flipped=np.sqrt(np.mean(np.sum((a-b[::-1])**2,axis=1)))/scale
        if opening[i]>.08 and paired>.08 and outline<.04:flags.append(int(i))
        if flipped+.03<same and flipped<.08:reversals.append(int(i))
    return dict(opening_jump_frames=flags,point_order_reversal_frames=reversals)

assert not list(OUT.glob('*.npy')), 'Refusing to overwrite an existing version'
reports=[];frame_rows=[];filemap={};hashes={};examples={};all_audits=[]
for src in sorted(SOURCE.glob('c*_skeletons_rerouted_smoothed.npy')):
    key=src.name.split('_skeletons')[0];hashes[str(src)]=sha(src)
    original=np.load(src,allow_pickle=False);x=original.astype(float)
    if key in EVENTS:
        f=EVENTS[key];y,changed=adjust(x,f)
        before_steps=steps(x);after_steps=steps(y.astype(float))
        for j in changed:
            before_cross=crossings(x[j]);after_cross=crossings(y[j].astype(float))
            assert after_cross<=before_cross,(key,j,'New self-intersection')
            maxmove=float(np.linalg.norm(y[j]-x[j],axis=1).max())
            assert maxmove/length(x[j])<.12,(key,j,'Excessive displacement')
            frame_rows.append(dict(recording=key,frame_index=int(j),temporally_estimated=True,
                before_anchor_first=f-5,before_anchor_last=f-4,after_anchor_first=f+4,after_anchor_last=f+5,
                maximum_point_displacement_px=maxmove,maximum_point_displacement_over_length=maxmove/length(x[j]),
                length_change_px=float(length(y[j])-length(x[j])),center_displacement_px=float(np.linalg.norm(y[j].mean(0)-x[j].mean(0))),
                crossings_before=before_cross,crossings_after=after_cross))
        keep=np.ones(len(x),bool);keep[changed]=False
        np.testing.assert_array_equal(y[keep],original[keep])
        np.testing.assert_allclose(length(y[changed].astype(float)),length(x[changed]),rtol=2e-6)
        np.testing.assert_allclose(y[changed].astype(float).mean(1),x[changed].mean(1),rtol=0,atol=1e-5)
        assert after_steps[f]<before_steps[f]*.6
        assert after_steps[f]<.06
        # Check all transitions touching the edited block, including unchanged anchors.
        bounds=np.arange(changed[0],changed[-1]+2)
        assert after_steps[bounds].max()<.08
        reports.append(dict(recording=key,transition_before=f-1,transition_after=f,
            edited_start=int(changed[0]),edited_end=int(changed[-1]),edited_frames=len(changed),
            opening_step_before=float(before_steps[f]),opening_step_after=float(after_steps[f]),
            maximum_opening_step_in_edited_block=float(after_steps[bounds].max()),
            before_anchor_frames=[f-5,f-4],after_anchor_frames=[f+4,f+5],
            geometry_is_temporally_estimated=True,anatomically_verified=False))
        examples[key]=(x,y.astype(float),f)
    else:
        y=original.copy();changed=np.array([],int)
    checked=maximum_filter1d((circle_mask(x)|circle_mask(y.astype(float))).astype(int),size=7)>0
    if len(changed):checked[max(0,changed[0]-2):changed[-1]+3]=True
    before_audit=audit(x,checked);after_audit=audit(y.astype(float),checked)
    assert not (set(after_audit['opening_jump_frames'])-set(before_audit['opening_jump_frames'])),key
    assert not after_audit['opening_jump_frames'],(key,after_audit)
    assert not after_audit['point_order_reversal_frames'],(key,after_audit)
    all_audits.append(dict(recording=key,before=before_audit,after=after_audit))
    assert np.array_equal(np.isfinite(y),np.isfinite(original)) and y.shape==original.shape
    dest=OUT/f'{key}_skeletons_opening_consistent.npy';np.save(dest,y)
    np.testing.assert_array_equal(np.load(dest),y)
    assert sha(src)==hashes[str(src)]
    filemap[key]=dest.name
    print(key,len(changed),'edited frames',flush=True)

pd.DataFrame(reports).to_csv(OUT/'transition_comparison.csv',index=False)
pd.DataFrame(frame_rows).to_csv(OUT/'edited_frames.csv',index=False)
with np.load(SOURCE/'all_posture_skeletons_smoothed.npz',allow_pickle=False) as z:combined={k:z[k] for k in z.files}
combined['opening_adjusted']=np.zeros(len(combined['skeletons']),bool)
for key,name in filemap.items():
    ids=np.flatnonzero(combined['video_key']==key)
    combined['skeletons'][ids]=np.load(OUT/name)[combined['frame_index'][ids]]
    if key in EVENTS:combined['opening_adjusted'][ids]=np.isin(combined['frame_index'][ids],np.arange(EVENTS[key]-3,EVENTS[key]+4))
combined['opening_adjustment_is_temporal_estimate']=combined['opening_adjusted'].copy()
assert combined['opening_adjusted'].sum()==21
np.savez_compressed(OUT/'all_posture_skeletons_opening_consistent.npz',**combined)

preview=OUT/'previews';preview.mkdir(exist_ok=True)
def draw(ax,p,color):
    ax.plot(p[:,1],p[:,0],'-o',color=color,lw=2,ms=2.2)
    ax.plot(p[[0,-1],1],p[[0,-1],0],'--',color='#dc9a20',lw=1.6)
    ax.scatter(p[[0,-1],1],p[[0,-1],0],c=['#d84b46','#277eaf'],s=35,zorder=5)
    ax.axis('off');ax.set_aspect('equal')

for key,(x,y,f) in examples.items():
    frames=[f-4,f-2,f-1,f,f+1,f+2,f+4]
    fig,axes=plt.subplots(2,7,figsize=(17,7))
    points=np.concatenate([x[frames].reshape(-1,2),y[frames].reshape(-1,2)])
    c=(points.min(0)+points.max(0))/2;r=np.ptp(points,axis=0).max()*.58
    for col,j in enumerate(frames):
        for row,(z,color) in enumerate([(x,'#7d8794'),(y,'#008b82')]):
            ax=axes[row,col];draw(ax,z[j],color)
            ax.set_xlim(c[1]-r,c[1]+r);ax.set_ylim(c[0]+r,c[0]-r)
            ax.set_title(f'f{j}'+(' (anchor)' if j in [f-4,f+4] else ''),fontsize=10)
    axes[0,0].text(-.14,.5,'BEFORE',transform=axes[0,0].transAxes,rotation=90,va='center')
    axes[1,0].text(-.14,.5,'ADJUSTED',transform=axes[1,0].transAxes,rotation=90,va='center')
    a=next(r for r in reports if r['recording']==key)
    fig.suptitle(f"{key}: opening shift at f{f-1} → f{f}: {100*a['opening_step_before']:.1f}% → {100*a['opening_step_after']:.1f}% of body length",fontsize=16)
    fig.text(.5,.015,'Orange dashed line = opening. Red/blue = stored endpoints, not verified head/tail. Anchors unchanged; intermediate frames are temporal estimates.',ha='center',fontsize=9)
    fig.tight_layout(rect=(.015,.05,1,.94));fig.subplots_adjust(hspace=.40)
    fig.savefig(preview/f'{key}_sequence.png',dpi=145);plt.close(fig)

fig,axes=plt.subplots(3,3,figsize=(12,10))
for row,(key,(x,y,f)) in enumerate(examples.items()):
    pts=np.concatenate([x[f],y[f]]);c=(pts.min(0)+pts.max(0))/2;r=np.ptp(pts,axis=0).max()*.6
    for col,(p,color,title) in enumerate([(x[f],'#7d8794','Previous'),(y[f],'#008b82','Adjusted')]):
        ax=axes[row,col];draw(ax,p,color);ax.set_xlim(c[1]-r,c[1]+r);ax.set_ylim(c[0]+r,c[0]-r)
        ax.set_title(f'{key} · f{f}\n{title}',fontsize=11)
    ax=axes[row,2];ids=np.arange(f-5,f+7);ax.plot(ids,steps(x)[ids]*100,'o--',color='#8a919b',label='Previous',ms=3)
    ax.plot(ids,steps(y)[ids]*100,'o-',color='#008b82',label='Adjusted',ms=3)
    ax.axvline(f,color='#d84b46',lw=1,alpha=.5);ax.axhline(8,color='#c59c43',ls=':',label='Audit threshold')
    ax.set_title('Opening movement per frame');ax.set_ylabel('% body length');ax.set_xlabel('Frame');ax.grid(alpha=.15)
    ax.ticklabel_format(useOffset=False,style='plain');ax.tick_params(axis='x',labelrotation=30)
    if row==0:ax.legend(fontsize=8)
fig.suptitle('Opening consistency from before-and-after frames',fontsize=17)
fig.text(.5,.012,'Actual coordinates were adjusted in 21 frames. Body length and center are preserved; anatomical opening positions remain inferred.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.045,1,.96));fig.savefig(preview/'opening_adjustment_overview.png',dpi=145);plt.close(fig)

summary=dict(recordings=8,total_frames=80000,edited_frames=21,untouched_frames=79979,events=reports,
    before_after_audits=all_audits,source_sha256=hashes,files=filemap,
    maximum_point_displacement_px=max(r['maximum_point_displacement_px'] for r in frame_rows),
    output_sha256={name:sha(OUT/name) for name in filemap.values()},anatomically_verified=False,
    method=dict(temporal_penalty=1.,window_frames=11,fixed_first_and_last_frames=2,edited_middle_frames=7,
        body_point_weight='0.25 + 0.75 * abs(2*j/29-1)^2',preserve='per-frame centroid, length, frame order, point direction'))
(OUT/'verification.json').write_text(json.dumps(summary,indent=2))
(OUT/'README.txt').write_text('Opening-consistent version of the eight Japan skeleton recordings\n\n'
    'Inputs: rerouted_smoothed/*.npy. Each output is float32 (10000,30,2), in row,column coordinates. '
    'Only 21 frames are edited: c19_v1 6456-6462; c19_v5 3318-3324; c73_v1 3930-3936. '
    'Indices are zero-based and inclusive. All 79979 other frames and five other recordings are unchanged. '
    'Source and prior versions are preserved.\n\n'
    'Method: a local two-sided temporal fit on centered, body-length-normalized skeletons. '
    'Eleven-frame windows retain the first two and last two frames as anchors. The seven interior frames '
    'minimize squared deviation from observed coordinates plus a second temporal difference penalty. '
    'Penalty strength is 1.0 at endpoints, tapering to approximately 0.25 at midbody. '
    'Each adjusted curve is resampled to 30 arc-length positions, then restored to its original frame '
    'centroid and polyline length. Endpoint positions are allowed to move: this is how the opening is adjusted. '
    'Existing endpoint order is kept; no biological head/tail labels are assigned.\n\n'
    'All three requested opening shifts decrease, all transitions touching the edited blocks remain '
    'below the 8%-of-body-length screening threshold, no additional self-crossings appear, and the '
    'full circle-opening check finds no remaining opening-jump or reversal flags in the checked contexts. '
    'That is an algorithmic consistency result, not an anatomical accuracy guarantee. These coordinates '
    'are temporal estimates derived from surrounding skeletons, without source-video validation.\n\n'
    'Use the eight *_skeletons_opening_consistent.npy files, or the combined NPZ containing '
    'opening_adjusted and opening_adjustment_is_temporal_estimate masks. edited_frames.csv records '
    'each changed frame and anchor span. transition_comparison.csv and index.html show comparisons.\n')
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Opening consistency adjustments</title>'
    '<style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:20px}img{width:100%}td,th{padding:8px}</style>'
    '<h1>Opening consistency adjustments</h1><p>Three local edits using frames before and after each flagged jump. '
    '21 frames changed; 79,979 unchanged. These are temporal estimates, not independently verified anatomy.</p>'
    '<p><a href="transition_comparison.csv">Transition metrics</a> · <a href="edited_frames.csv">Changed frames</a> · '
    '<a href="README.txt">Method and files</a></p><img src="previews/opening_adjustment_overview.png" alt="Overview">'
    +''.join(f'<h2>{key}</h2><img loading="lazy" src="previews/{key}_sequence.png" alt="Before and adjusted sequence">' for key in examples))
print(json.dumps({k:v for k,v in summary.items() if k not in ('source_sha256','output_sha256','files','method')},indent=2),flush=True)
