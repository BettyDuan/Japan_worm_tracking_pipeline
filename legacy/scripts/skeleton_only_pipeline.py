"""Skeleton-only loop rerouting with the frozen eight-Japan shape/motion model.

No image reads, image-derived exclusion intervals, rim tests, or intensity costs.
Shares the image-based version's geometry, priors and temporal acceptance rules.
"""
from pathlib import Path
import argparse,json,hashlib,sys,shutil
import numpy as np,pandas as pd,joblib
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def length(p):return np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
def resample(p,n=30):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or len(p)<3:raise ValueError('Invalid geometry')
    d=np.linalg.norm(np.diff(p,axis=0),axis=1);p=p[np.r_[True,d>1e-8]]
    if len(p)<3:raise ValueError('Degenerate geometry')
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.column_stack([np.interp(np.linspace(0,arc[-1],n),arc,p[:,k]) for k in (0,1)])
def theta(p):
    d=np.diff(resample(p,30),axis=0);a=np.unwrap(np.arctan2(d[:,1],d[:,0]));return a-a.mean()
def energy(p):return float(np.sum(np.diff(theta(p))**2))
def variants(t):return np.stack([t,t[::-1],-t,-t[::-1]])
def turn_metrics(p):
    d=np.diff(theta(p));return dict(energy=float(np.sum(d*d)),total_turn=float(abs(d).sum()),
        opposing_bend=float(min(d[d>0].sum(),-d[d<0].sum())),winding=float(abs(d.sum())/(2*np.pi)))

def proposals(raw):
    p=resample(raw,40);L=length(p);d=np.diff(p,axis=0)
    t=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    meta=[dict(route='original',cut=-1,reverse_input=False,bridge_fraction=0.,bridge_xy=None)]
    curves=[resample(raw,101)]
    if np.abs(np.diff(t)).sum()<3.8:return curves,meta
    for rev in (False,True):
        q=p[::-1] if rev else p
        for j in range(1,20):
            bridge=np.linalg.norm(q[j]-q[-1])/L
            if bridge>.065:continue
            route=np.concatenate([q[:j+1],q[:j:-1]])
            bridge_xy=np.linspace(route[j],route[j+1],13)
            for _ in range(5):
                old=route.copy()
                for k in range(1,len(route)-1):
                    dist=min(abs(k-j),abs(k-j-1))
                    if dist<=3:
                        w=.35*(1-.5*dist/3);route[k]=(1-w)*old[k]+w*(old[k-1]+old[k+1])/2
            route=resample(route,101)
            # Preserve the closest whole-body direction, without claiming anatomy.
            base=curves[0]
            if np.mean((route[::-1]-base)**2)<np.mean((route-base)**2):route=route[::-1].copy()
            if not .85<length(route)/L<1.15:continue
            if any(np.sqrt(np.mean((route-c)**2))<.12 for c in curves):continue
            curves.append(route);meta.append(dict(route='endpoint_loop_reroute',cut=j,reverse_input=rev,
                bridge_fraction=float(bridge),bridge_xy=bridge_xy.tolist()))
    return curves,meta

def train(folder,out):
    files=sorted(Path(folder).glob('c*_skeletons_opening_consistent.npy'))
    if len(files)!=8:raise ValueError('Expected eight Japan opening_consistent arrays')
    features=[];pairs=[];records=[]
    for p in files:
        x=np.load(p,allow_pickle=False)[...,[1,0]].astype(float)
        ts=np.array([theta(a) for a in x])
        # Training cadence: 20 fps. Pair separation: 1/14 second, interpolated
        # in shape coefficients; native herm inference stays at source frames.
        for f in range(0,len(x)-3,8):
            current=ts[f];a=ts[f+1];b=ts[f+2]
            if np.mean((a[::-1]-current)**2)<np.mean((a-current)**2):a=a[::-1]
            if np.mean((b[::-1]-a)**2)<np.mean((b-a)**2):b=b[::-1]
            nxt=(4/7)*a+(3/7)*b
            features.extend(variants(current))
            if np.mean((nxt-current)**2)<.25:
                for u,v in zip(variants(current),variants(nxt)):pairs.append((u,v))
        records.append(dict(path=str(p.resolve()),sha256=sha(p),frames=len(x)))
        print('TRAIN',p.stem,flush=True)
    features=np.array(features);pairs=np.array(pairs)
    pca=PCA(n_components=6,random_state=42).fit(features)
    scaler=StandardScaler().fit(pca.transform(features));z=scaler.transform(pca.transform(features))
    a=scaler.transform(pca.transform(pairs[:,0]));b=scaler.transform(pca.transform(pairs[:,1]))
    shape=GaussianMixture(8,covariance_type='full',reg_covar=.02,max_iter=150,n_init=1,random_state=42).fit(z)
    motion=GaussianMixture(8,covariance_type='full',reg_covar=.02,max_iter=150,n_init=1,random_state=42).fit(np.c_[a,b])
    residual=np.mean((features-pca.inverse_transform(pca.transform(features)))**2,axis=1)
    model=dict(pca=pca,scaler=scaler,shape=shape,motion=motion,
        score_center=float(np.median(-shape.score_samples(z))),score_scale=float(max(np.std(shape.score_samples(z)),1.)),
        residual_p99=float(np.quantile(residual,.99)),training=records,training_fps=20.,target_fps=14.,
        step_p99=float(np.quantile(np.mean((b-a)**2,axis=1),.99)),
        converged=dict(shape=bool(shape.converged_),motion=bool(motion.converged_)))
    joblib.dump(model,out/'japan_shape_motion.joblib')
    (out/'training_report.json').write_text(json.dumps({k:v for k,v in model.items() if k not in ('pca','scaler','shape','motion')},indent=2))
    return model

def features_and_cost(curves,model):
    t=np.array([theta(c) for c in curves]);aug=np.concatenate([variants(a) for a in t])
    pc=model['pca'].transform(aug);z=model['scaler'].transform(pc)
    nll=-model['shape'].score_samples(z);res=np.mean((aug-model['pca'].inverse_transform(pc))**2,axis=1)
    score=(nll-model['score_center'])/model['score_scale']+2*res/max(model['residual_p99'],.005)
    best=np.argmin(score.reshape(-1,4),axis=1);idx=np.arange(len(t))*4+best
    return t,z.reshape(len(t),4,6),score[idx],res[idx]

def gaussian_log(x,mean,cov):
    sign,ld=np.linalg.slogdet(cov);d=x-mean
    return -.5*(len(mean)*np.log(2*np.pi)+ld+np.einsum('...i,ij,...j->...',d,np.linalg.inv(cov),d))
def motion_cost(a,b,model):
    # Orientation/mirror augmentation is selected jointly, not independently
    # for the two poses, so an apparent reversal cannot cheaply reset time.
    g=model['motion'];vals=[]
    for k in range(4):
        aa=a[k];bb=b[k];joint=[];marginal=[]
        for w,mu,cov in zip(g.weights_,g.means_,g.covariances_):
            joint.append(np.log(w)+gaussian_log(np.r_[aa,bb],mu,cov))
            marginal.append(np.log(w)+gaussian_log(aa,mu[:6],cov[:6,:6]))
        vals.append(-(logsumexp(joint)-logsumexp(marginal)))
    return float(np.clip(min(vals)/6,-3,12))

def geometry_distance(a,b):
    p=resample(a);q=resample(b);L=(length(p)+length(q))/2
    p=p-p.mean(0);q=q-q.mean(0)
    return float(min(np.mean(np.sum((p-q)**2,axis=1)),np.mean(np.sum((p-q[::-1])**2,axis=1)))/L**2)

def infer(job,model,out):
    root=out/'recordings'/job['id'];root.mkdir(parents=True)
    with np.load(job['skeletons'],allow_pickle=False) as z:source={k:z[k] for k in z.files}
    raw=source['skeletons'];n=len(raw);finite=np.isfinite(raw).all((1,2))
    original_hash=sha(job['skeletons'])
    if raw.shape[1:]!=(101,2) or job['coordinate_order']!='xy' or job['fps']!=14.:raise ValueError('Input alignment/cadence mismatch')
    frame_key='source_frame' if 'source_frame' in source else 'frame_index'
    frames=source[frame_key]
    if not np.array_equal(frames,np.arange(n)):
        raise ValueError('This pipeline requires one row per original TIFF frame, indexed from zero; preserve missing rows as NaN.')
    candidates={};candidate_rows=[]
    for i in np.flatnonzero(finite):
        curves,meta=proposals(raw[i])
        if len(curves)==1:continue
        t,z,shape,resid=features_and_cost(curves,model);energy0=energy(curves[0]);keep=[]
        for k in range(1,len(curves)):
            c=curves[k];e=energy(c);gain=energy0-e;relative_gain=gain/max(energy0,.05)
            reason='eligible'
            if relative_gain<.22 or gain<.22:reason='insufficient_bend_improvement'
            elif shape[k]>shape[0]+.7 or shape[k]>15 or resid[k]>max(.02,model['residual_p99']*4):reason='japan_prior_not_supported'
            cost=e+.16*np.clip(shape[k],-3,8)+.10+12*meta[k]['bridge_fraction']**2
            row=dict(frame_index=int(frames[i]),candidate=k,reason=reason,original_energy=energy0,energy=e,
                energy_gain=gain,relative_energy_gain=relative_gain,original_shape_score=float(shape[0]),shape_score=float(shape[k]),
                pca_residual=float(resid[k]),
                cut=meta[k]['cut'],reverse_input=meta[k]['reverse_input'],bridge_fraction=meta[k]['bridge_fraction'],cost=float(cost))
            candidate_rows.append(row)
            if reason=='eligible':keep.append((cost,k,row))
        if keep:
            keep=sorted(keep)[:4];indices=[0]+[k for _,k,_ in keep]
            candidates[int(i)]=dict(curves=[curves[k] for k in indices],theta=t[indices],z=z[indices],
                unary=np.array([energy0+.16*np.clip(shape[0],-3,8)]+[v for v,_,_ in keep]),
                info=[None]+[r for _,_,r in keep])
    print(job['worm'],'candidate frames',len(set(r['frame_index'] for r in candidate_rows)),'eligible',len(candidates),flush=True)
    # Add three observed frames at each side; missing frames split blocks.
    active=np.zeros(n,bool)
    for i in candidates:active[max(0,i-3):min(n,i+4)]=True
    active &= finite
    indices=np.flatnonzero(active);blocks=[a for a in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(a)]
    output=raw.copy();changed=np.zeros(n,bool);selected_rows=[]
    for block in blocks:
        if len(block)<3:continue
        # Require unchanged observations on both sides of the candidate run.
        if block[0] in candidates or block[-1] in candidates:continue
        local=[]
        for i in block:
            if i in candidates:local.append(candidates[i])
            else:
                curves=[resample(raw[i],101)];t,z,sc,re=features_and_cost(curves,model)
                local.append(dict(curves=curves,theta=t,z=z,unary=np.zeros(1),info=[None]))
        costs=local[0]['unary'].copy();parents=[]
        for j in range(1,len(local)):
            a,b=local[j-1],local[j];T=np.empty((len(a['curves']),len(b['curves'])))
            for p in range(T.shape[0]):
                for q in range(T.shape[1]):
                    shape_cost=min(np.mean((a['theta'][p]-b['theta'][q])**2),np.mean((a['theta'][p]-b['theta'][q][::-1])**2))
                    T[p,q]=.25*min(shape_cost,4)+.025*motion_cost(a['z'][p],b['z'][q],model)
            joint=costs[:,None]+T;parent=np.argmin(joint,axis=0);parents.append(parent)
            costs=b['unary']+joint[parent,np.arange(len(parent))]
        chosen=int(np.argmin(costs));path=[]
        for j in range(len(local)-1,-1,-1):
            path.append(chosen)
            if j:chosen=int(parents[j-1][chosen])
        path=path[::-1]
        for j,(i,k) in enumerate(zip(block,path)):
            if k==0:continue
            state=local[j];c=state['curves'][k];info=dict(state['info'][k])
            before=local[j-1]['curves'][path[j-1]];after=local[j+1]['curves'][path[j+1]]
            olddist=geometry_distance(raw[i],before)+geometry_distance(raw[i],after)
            newdist=geometry_distance(c,before)+geometry_distance(c,after)
            if newdist>max(olddist*.90,.003):
                info['final_status']='review_temporal_disagreement'
            elif state['unary'][0]-state['unary'][k]<.15:
                info['final_status']='review_weak_score_margin'
            else:
                info['final_status']='accepted_route_hypothesis';output[i]=c.astype(raw.dtype);changed[i]=True
            info.update(temporal_distance_before=olddist,temporal_distance_after=newdist)
            selected_rows.append(info)
    # Recheck against the ACTUAL final neighbors, including proposals rejected
    # above. Reject unstable choices to a fixed point rather than validating
    # against a candidate that will not appear in the saved output.
    for _ in range(len(selected_rows)+1):
        rejected=[]
        for row in selected_rows:
            i=int(row['frame_index'])
            if row['final_status']!='accepted_route_hypothesis':continue
            olddist=geometry_distance(raw[i],output[i-1])+geometry_distance(raw[i],output[i+1])
            newdist=geometry_distance(output[i],output[i-1])+geometry_distance(output[i],output[i+1])
            row.update(temporal_distance_before=olddist,temporal_distance_after=newdist)
            if newdist>max(olddist*.90,.003):rejected.append((i,row))
        if not rejected:break
        for i,row in rejected:
            output[i]=raw[i];changed[i]=False;row['final_status']='review_final_neighbor_disagreement'
    direction_review=np.zeros(n,bool)
    # Endpoint order is geometric correspondence, not a head/tail classification.
    for row in selected_rows:
        if row['final_status']!='accepted_route_hypothesis':continue
        i=int(row['frame_index']);p=resample(output[i]);p=(p-p.mean(0))/length(p);votes=[];cost=np.zeros(2)
        for neighbor in (i-1,i+1):
            q=resample(output[neighbor]);q=(q-q.mean(0))/length(q)
            pair=np.array([np.mean((p-q)**2),np.mean((p[::-1]-q)**2)])
            cost+=pair
            if abs(pair[0]-pair[1])>.003:votes.append(int(pair.argmin()))
        direction_review[i]=len(set(votes))>1
        reverse=bool(cost[1]<cost[0]) and not direction_review[i]
        if reverse:output[i]=output[i,::-1]
        row.update(point_order_reversed_for_continuity=reverse,point_order_review=bool(direction_review[i]))
    np.testing.assert_array_equal(output[~changed],raw[~changed])
    assert np.array_equal(np.isfinite(output),np.isfinite(raw))
    assert sha(job['skeletons'])==original_hash
    payload=dict(source,skeletons=output,source_frame=frames,route_corrected=changed,
        route_estimated=changed,point_order_review=direction_review,head_tail_anatomically_verified=np.array(False),image_evidence_used=np.array(False),source_sha256=np.array(original_hash))
    np.savez_compressed(root/'corrected_skeletons.npz',**payload)
    np.save(root/'corrected_skeletons.npy',output)
    pd.DataFrame(candidate_rows).to_csv(root/'candidate_scores.csv',index=False)
    pd.DataFrame(selected_rows).to_csv(root/'selected_routes.csv',index=False)
    report=dict(id=job['id'],worm=job['worm'],frames=n,finite_frames=int(finite.sum()),
        candidate_frames=len(set(r['frame_index'] for r in candidate_rows)),eligible_frames=len(candidates),
        corrected_frames=int(changed.sum()),corrected_frame_indices=frames[changed].tolist(),
        endpoint_order_review_frames=frames[direction_review].tolist(),
        review_frames=int(sum(r['final_status']!='accepted_route_hypothesis' for r in selected_rows)),
        missing_frames_preserved=int((~finite).sum()),source_sha256=original_hash,
        hypothesis_not_anatomical_ground_truth=True,model_trained_on_herm=False,
        output=str(root/'corrected_skeletons.npz'),image_evidence_used=False)
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    print('DONE',job['worm'],report['corrected_frames'],'corrections',flush=True)
    return report

def deny_image_access(event,args):
    """Runtime guard: inference cannot open image/video files, even accidentally."""
    if event=='open' and isinstance(args[0],(str,bytes)):
        path=args[0].decode() if isinstance(args[0],bytes) else args[0]
        if Path(path).suffix.lower() in {'.tif','.tiff','.png','.jpg','.jpeg','.avi','.mp4','.mov'}:
            raise RuntimeError('Image/video access is forbidden in skeleton-only inference: '+path)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=Path(__file__).parent/'models/japan_shape_motion.joblib')
    args=ap.parse_args()
    sys.addaudithook(deny_image_access)
    args.output=args.output.resolve()
    if args.output.exists():raise SystemExit('Output already exists; choose a new directory')
    model=joblib.load(args.model)
    # Reuse exactly the baseline model: isolate the effect of removing images.
    assert len(model['training'])==8
    for record in model['training']:
        if sha(record['path'])!=record['sha256']:raise ValueError('Japan training input changed: '+record['path'])
    keys=('id','worm','skeletons','fps','coordinate_order','coordinate_hw')
    jobs=[{k:j[k] for k in keys} for j in json.loads(args.manifest.read_text())]
    args.output.mkdir(parents=True)
    (args.output/'code_snapshot.py').write_text(Path(__file__).read_text())
    shutil.copy2(args.model,args.output/'japan_shape_motion.joblib')
    (args.output/'input_manifest.json').write_text(json.dumps(jobs,indent=2))
    config=dict(mode='skeleton_only',model_sha256=sha(args.model),training=model['training'],
        uses_image_evidence=False,uses_image_derived_exclusions=False,uses_rim_location=False,
        image_video_access_guard='enabled for inference',
        unchanged_from_baseline=['proposals','junction smoothing','shape and motion model','bend and prior thresholds','temporal selection and final-neighbor checks','endpoint-order checks'])
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    with threadpool_limits(limits=2):reports=[infer(j,model,args.output) for j in jobs]
    (args.output/'batch_summary.json').write_text(json.dumps(reports,indent=2))
    print('SKELETON-ONLY BATCH COMPLETE; image access forbidden throughout inference',flush=True)
if __name__=='__main__':main()
