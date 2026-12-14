"""Contiguous second 220-unit test. No seed, tuning, ramp or alteration of the original."""
import argparse,hashlib,csv,json
from time import monotonic
from dataclasses import replace
from pathlib import Path
import numpy as np
from windlab.levels import Nested,reference,layout
from windlab.bridge import savejson
from windlab.statistics import rowmetrics,peaks
from .movie1000 import loads,read,OUT
from .grid_design import config
from .multirun import save_ck,restore

def run(key,budget,resume=False):
    if key not in ('M4_closed','M3_design32'):raise ValueError(key)
    old=OUT/key;out=OUT/'holdout'/key
    assert read(old/'progress.json')['reason']=='complete'
    s=read(old/'spec.json');snap=old/'checkpoint.npz'
    with snap.open('rb') as z:sha=hashlib.file_digest(z,'sha256').hexdigest()
    b,c=config() if key=='M3_design32' else (layout(4),replace(reference(48),Re=1000.))
    h=Nested(b,c)
    prep=h.description()
    for k,v in prep.items():assert s[k]==v,k
    prep.update(parent=key,source_signature=s['signature'],source_state=sha,start=300.,end=520.,
                intent='fixed contiguous follow-up, same length, post-selection of D32 and D48',
                step_dt=c.dt,check_windows=[[300,410],[410,520],[300,520],[80,520]],
                producer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ident=hashlib.sha256(json.dumps(prep,sort_keys=True).encode()).hexdigest();prep['signature']=ident
    prior=0.;checks=[];hist='';pu=[]
    if resume:hist,pu,checks,prior=restore(out,h,ident)
    else:
        with np.load(snap,allow_pickle=False) as z:
            assert str(z['signature'])==s['signature']
            for i,f in enumerate(h.flows):
                f.a[...]=z['a'+str(i)];f.step=int(z['steps'][i]);f.b.fill(0);f.imp.fill(0)
        assert h.leaf.step==s['steps']
        out.mkdir(exist_ok=False,parents=True);savejson(out/'spec.json',prep)
    gap=round(.1/c.dt);end=round(520./c.dt);assert end==5200*gap and gap%h.ratio==0
    cmd=np.zeros((gap,2),'f4');cmd[:,0]=c.ul
    clock=monotonic()
    with (out/'force.csv').open('w',encoding='utf8',newline='') as stream:
        if hist:stream.write(hist)
        w=None
        for lo in range(h.leaf.step,end,gap):
            hi=lo+gap;i=hi//gap
            h.advance(cmd);val,u,_=h.wall.sample(0.)
            row=dict(step=hi,t=hi*c.dt,t_me=.5*(lo+hi)*c.dt,U=float(cmd[0,0])/c.ul,acc=0.,**val,wake_v=h.probe()[0])
            if w is None:
                w=csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n')
                if not hist:w.writeheader()
            w.writerow(row);pu.append(u.astype('f4'))
            if i%50==0 or i==3010:
                stream.flush()
                stats=[f.summary() for f in h.flows]
                ma=max(z['Ma_max'] for z in stats);dr=max(z['drho_max'] for z in stats)
                checks.append(dict(step=hi,t=hi*c.dt,Ma=ma,drho=dr))
                elapsed=monotonic()-clock;reason='complete' if hi==end else 'running'
                if not np.isfinite([ma,dr]).all() or ma>.24 or dr>.08:reason='guard'
                if reason=='running' and (elapsed>=budget or (out/'PAUSE_REQUESTED').exists()):reason='paused'
                if i%250==0 or i==4100 or reason!='running':save_ck(out,h,(out/'force.csv').read_text(),pu,checks,prior+elapsed,ident)
                print(key,'continuation t',round(hi*c.dt,3),'Ma',round(ma,4),'elapsed',round(prior+elapsed,2),flush=True)
                progress=dict(reason=reason,t=hi*c.dt,step=hi,checks=checks,elapsed=prior+elapsed)
                if reason!='complete':savejson(out/'progress.json',progress)
                if reason in ('guard','paused'):raise SystemExit(3)
    x=loads(out);assert len(x)==2200
    np.savez_compressed(out/'wall.npz',pu=pu,t=x['t'],xy=h.wall.r,n=h.wall.n)
    raw=np.concatenate([loads(old),x])
    np.testing.assert_allclose(raw['t'],np.arange(1,5201)*.1,rtol=0,atol=1.e-10)
    rows=[]
    for a,b in prep['check_windows']:
        f=raw[(raw['t_me']>=a)&(raw['t_me']<b)]
        v=raw['wake_v'][(raw['t']>=a)&(raw['t']<b)]
        assert len(f)==len(v)==10*(b-a)
        rows.append(dict(start=a,end=b,**rowmetrics(f,.1),St_v=peaks(v,.1)['St']))
    savejson(out/'windows.json',rows)
    savejson(out/'progress.json',progress)
    print(rows[2],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('key')
    ap.add_argument('--budget',type=float,required=True);ap.add_argument('--resume',action='store_true')
    opt=ap.parse_args();run(opt.key,opt.budget,opt.resume)
