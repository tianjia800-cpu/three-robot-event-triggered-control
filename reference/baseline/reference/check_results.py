"""Independently reconstruct logged statistics, local QP optima, and plant increments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from simulation import DT,apply_filter,gp_predict,qp_terms,scene

ROOT=Path(__file__).resolve().parent

def exact_flow(states,actions,dt):
    theta=states[...,2];v,w=np.moveaxis(actions,-1,0)
    mid=theta+.5*dt*w
    # sinc accounts for the exact integral of the harmonic at w or 2w, including w=0.
    one=np.sinc(w*dt/(2*np.pi)); two=np.sinc(w*dt/np.pi)
    dx=dt*(v*np.cos(mid)*one-.05*(1+np.cos(2*mid)*two))
    dy=dt*(v*np.sin(mid)*one-.05*np.sin(2*mid)*two)
    return np.stack([states[...,0]+dx,states[...,1]+dy,theta+dt*w],axis=-1)

def metrics(states,goals,obs):
    n=states.shape[1];p=states[...,:2]
    dif=p[:,:,None,:]-p[:,None,:,:]
    dij=(dif*dif).sum(-1)
    d=np.sqrt(dij[:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]])
    h=dij.sum(-1)-1.
    V=((p-goals)**2).sum(-1)
    clearance=np.linalg.norm(p[:,:,None,:]-obs,axis=-1)-.1 if len(obs) else None
    return d,h,V,clearance

def verify_trace(file,scene_name,mode,seed,table,last_row=None):
    z=np.load(file)
    goals,obs=z['goals'],z['obstacles'];s,e,raw,act,qp,fail=[z[k] for k in ('state','est','raw','action','qp','failed')]
    n=len(goals);T=len(raw)
    if len(s)!=T+1 or len(e)!=T+1 or qp.shape!=(T,n):raise AssertionError('Inconsistent trace dimensions')
    for key in z.files:
        if not np.isfinite(z[key]).all():raise AssertionError('Nonfinite '+key)
    d,h,V,clear=metrics(s,goals,obs)
    rets=.5*(-np.diff(V,axis=0)+np.diff(h,axis=0)).mean(-1)
    reward_diff=float(np.max(np.abs(rets-z['reward'])))
    if reward_diff>2e-5:raise AssertionError('Single-step reward mismatch')
    exact=exact_flow(s[:-1],act,DT)
    plant_diff=float(np.linalg.norm(exact[...,:2]-s[1:,:,:2],axis=-1).max())
    yawdiff=np.abs((exact[...,2]-s[1:,:,2]+np.pi)%(2*np.pi)-np.pi).max()
    if plant_diff>3e-5 or yawdiff>1e-10:raise AssertionError(('exact plant mismatch',plant_diff,yawdiff))
    fine=np.stack([exact_flow(s[:-1],act,DT*k/10) for k in range(11)],axis=1).reshape((-1,n,3))
    fine_d,_,_,fine_clear=metrics(fine,goals,obs)
    pred=gp_predict(table[None],e[None,:-1,:,2])[0]
    terms=qp_terms(e[:-1],goals,obs,pred)
    action_replay,call_replay,fail_replay=apply_filter(terms,raw,dict(raw=0,clock=1,event=2)[mode])
    if not np.array_equal(call_replay,qp.astype(bool)) or not np.array_equal(fail_replay,fail.astype(bool)):
        raise AssertionError('Trigger/failed mask mismatch')
    actdiff=float(np.abs(action_replay-act).max())
    if actdiff>1e-8:raise AssertionError('Executed action mismatch')
    if last_row and (int(last_row['qp_calls'])!=int(qp.sum()) or abs(float(last_row['reward'])-rets.sum())>1e-4):
        raise AssertionError('Last episode differs from saved trajectory')
    errors=e-s
    errors[...,2]=(errors[...,2]+np.pi)%(2*np.pi)-np.pi
    if len(obs): obs_min=float(fine_clear.min())
    else: obs_min=None
    return dict(seed=seed,mode=mode,steps=T,qp_calls=int(qp.sum()),failures=int(fail.sum()),final_errors=np.sqrt(V[-1]).tolist(),
                max_final_error=float(np.sqrt(V[-1]).max()),sampled_min_pair=float(d.min()),substep_min_pair=float(fine_d.min()),
                substep_min_obstacle_clearance=obs_min,min_aggregate_h=float(h.min()),
                max_abs_e_x=float(abs(errors[...,0]).max()),max_abs_e_dot_xy=float(abs(np.diff(errors[...,:2],axis=0)/DT).max()),
                exact_hold_plant_max_position_difference=plant_diff,max_action_replay_diff=actdiff,max_step_reward_diff=reward_diff,
                total_reward=float(rets.sum()),joint_steps_with_trigger=int(qp.any(-1).sum()))

def qp_reference():
    rng=np.random.default_rng(427)
    est=rng.normal(0,2,(200,3,3));goals=scene('three_obstacles')[1];obs=scene('three_obstacles')[2]
    mu=rng.normal(0,.05,(200,3,4));mu[...,3]=.01
    t=qp_terms(est,goals,obs,mu)
    raw=rng.uniform([-1,-2],[1,2],(200,3,2))
    ans,ev,fail=apply_filter(t,raw,2)
    clk,_,_=apply_filter(t,raw,1)
    err=[];inf_count=0;fallback_error=0.
    for k in range(len(t)):
        for i,row in enumerate(t[k]):
            a,b0,c,d,lo,hi,im=row[:7]
            b=b0-row[7:10]@raw[k,:,0]
            if a>1e-10:lo=max(lo,b/a)
            if a< -1e-10:hi=min(hi,b/a)
            if lo>hi+1e-9 or (abs(a)<=1e-10 and b>1e-9) or im:
                if not fail[k,i]:raise AssertionError('Infeasible local constraint not flagged')
                fallback_error=max(fallback_error,abs(ans[k,i,0]));inf_count+=1;continue
            if fail[k,i]:raise AssertionError('Feasible local constraint flagged infeasible')
            f=lambda v:(v-raw[k,i,0])**2+100*max(0.,c*v+d)**2
            sol=minimize_scalar(f,bounds=(lo,hi),method='bounded',options={'xatol':2e-12})
            candidates=[lo,hi,sol.x];vref=min(candidates,key=f)
            err.append(abs(vref-ans[k,i,0]))
    diff=float(np.max(err))
    if diff>2e-5 or fallback_error>0:raise AssertionError(('local QP',diff,fallback_error))
    same=float(abs(ans-clk).max())
    if same>1e-8:raise AssertionError('Clock/event projection mismatch at equal states')
    return dict(cases=est.shape[0]*est.shape[1],feasible=len(err),infeasible=inf_count,scipy_max_speed_difference=diff,
                fixed_state_clock_event_max_action_difference=same)

def directory(path):
    cfg=json.loads((path/'config.json').read_text())
    summ=json.loads((path/'complete.json').read_text())
    bank=np.load(path/'gp.npz')
    tables=dict(zip(bank['seeds'],bank['table']))
    with (path/'epochs.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    n=len(cfg['goals']);T=cfg['horizon'];worlds=cfg['worlds'];epochs=cfg['epochs']
    cadence=cfg['update_every_vector_steps']
    warmup=(cfg['batch']+worlds-1)//worlds
    def expected_updates(vector_steps):
        return max(0,vector_steps//cadence-(warmup-1)//cadence)
    total_updates=expected_updates(epochs//worlds*T)
    if summ['updates_per_run']!=total_updates:raise AssertionError('Optimizer update count differs from the training schedule')
    for field in ('adam_actor_steps','adam_critic_steps'):
        if field in summ and summ[field]!=total_updates:raise AssertionError(f'Invalid {field}: {summ[field]}')
    keys={(int(r['epoch']),int(r['seed']),r['method']):r for r in rows}
    if len(keys)!=len(rows) or len(keys)!=epochs*len(cfg['modes']):raise AssertionError('Missing or duplicate episode')
    for first in range(0,epochs,worlds):
        v=np.load(path/'steps'/f'ep_{first+1:03d}.npz')
        if tuple(v['qp'].shape)!=(T,len(cfg['seeds']),worlds,n):raise AssertionError('Bad per-step array')
        sums=v['reward'].sum(0,dtype=np.float64);counts=v['qp'].sum((0,3));fails=v['failed'].sum((0,3))
        for j,(seed,mode) in enumerate(zip(cfg['seeds'],cfg['modes'])):
            for w in range(worlds):
                entry=keys[first+w+1,seed,mode]
                if int(entry['training_updates_at_block_end'])!=expected_updates((first//worlds+1)*T):
                    raise AssertionError('Epoch optimizer count differs from the training schedule')
                if abs(float(entry['reward'])-sums[j,w])>1e-6 or int(entry['qp_calls'])!=counts[j,w] or int(entry['qp_failures'])!=fails[j,w]:
                    raise AssertionError('Epoch totals differ from the measured steps')
                if (mode=='raw' and counts[j,w]!=0) or (mode=='clock' and counts[j,w]!=T*n):
                    raise AssertionError('Per-agent counting mismatch')
    traces=[verify_trace(path/f'last_{seed}_{mode}.npz',cfg['stage'],mode,seed,tables[seed],keys[epochs,seed,mode])
            for seed,mode in zip(cfg['seeds'],cfg['modes'])]
    result={'stage':cfg['stage'],'episodes_checked':len(keys),'joint_transitions':len(keys)*T,
            'updates_per_run':total_updates,'adam_counters':{k:summ[k] for k in ('adam_actor_steps','adam_critic_steps') if k in summ},
            'traces':traces,'scipy_check':qp_reference()}
    (path/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(path.name,result['episodes_checked'],result['joint_transitions'],result['scipy_check'],flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directories',nargs='*',type=Path)
    args=ap.parse_args()
    for p in args.directories: directory(p)
    if not args.directories: print(qp_reference())
