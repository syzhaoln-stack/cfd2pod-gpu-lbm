"""Dedicated D2Q9 RR3 multilevel diagnostic. Kept outside the production dataset."""
from pathlib import Path
from time import monotonic
import argparse, csv, hashlib, json, os
import numpy as np
from windlab.levels import Nested,layout,reference
from windlab.engine import host
from windlab.bridge import savejson
from windlab.statistics import rowmetrics,peaks

from dataclasses import replace
from .multirun import save_ck,restore
OUT=Path('evidence/re1000')

from .re1000 import vector_frame
from windlab.levels import Block
def configuration(name):
    boxes=layout(3);c=replace(reference(24),Re=1000.)
    if name=='u030':c=replace(c,ul=.030)
    elif name=='u020':c=replace(c,ul=.020)
    elif name=='domain':
        # Li et al., Ocean Eng. (2024), x measured from LE. Geometry only, 2D here.
        boxes=(Block(6,-12.5,52.5,15.5),*boxes[1:])
        c=replace(c,xc=12.5,lx=65,ly=31)
    elif name=='stretch':
        # Keep D12 probe and identical leaf time step, move only the inner 2:1 interface.
        boxes=(*boxes[:-1],Block(24,-4.75,8.5,2.75))
    else:raise ValueError(name)
    return boxes,c
def run(dest,name,end=300.,budget=4680.,resume=False,monitor=5.,save_every=20.,storage='templates'):
    if not np.isfinite([end,budget,monitor,save_every]).all() or min(end,budget,monitor,save_every)<=0:raise ValueError('Budget')
    boxes,c=configuration(name)
    h=Nested(boxes,c,storage=storage);desc=h.description()
    gap=round(.1/c.dt);steps=round(end/c.dt)
    if gap%h.ratio or steps%gap:raise ValueError('Require whole 0.1 sampling bins')
    seed=gap*40
    desc.update(variant=name,frame_interval=2.0,frame_precision="archival fp16 only, solver fp32",end=end,steps=steps,actual_interval=gap*c.dt,discard=80.,seed_step=seed,probe=[9.5,0.],
        probe_nd=boxes[h.probe()[1]].nd,unit='D/U',wall_quantities='cp and u/U at first two centres, end of bin',
        owner='finest for wall and force, finest admitting full support for probe',
        run_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key=hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest();desc['signature']=key
    dest=Path(dest)
    hist='';pu=[];checks=[];prior=0.
    if resume:
        if json.loads((dest/'progress.json').read_text())['reason']=='complete':raise ValueError('Already complete')
        hist,pu,checks,prior=restore(dest,h,key)
    else:
        dest.mkdir(exist_ok=False,parents=True)
        savejson(dest/'spec.json',desc)
    t0=monotonic();cmd=c.commands(steps)
    tlog=max(1,round(monitor/.1));ck=max(1,round(save_every/.1))
    with (dest/'force.csv').open('w',encoding='utf8',newline='') as f:
        if hist:f.write(hist)
        writer=None
        for lo in range(h.leaf.step,steps,gap):
            hi=lo+gap;i=hi//gap;batch=cmd[lo:hi]
            h.advance(batch)
            if hi==seed:h.seed()
            k=c.nd/c.ul**2
            val,u,_=h.wall.sample(float(batch[-1,1])*k,float(batch[:,1].mean(dtype='d'))*k)
            rec=dict(step=hi,t=hi*c.dt,t_me=(lo+hi)*(.5*c.dt),U=float(batch[-1].sum())/c.ul,
                     acc=float(batch[-1,1])*k,**val,wake_v=h.probe()[0])
            if not np.all(np.isfinite(list(rec.values()))) or not np.all(np.isfinite(u)):raise FloatingPointError('Bad loads')
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rec),lineterminator='\n')
                if not hist:writer.writeheader()
            writer.writerow(rec);pu.append(u.astype('f4'))
            if i%20==0 or i==1:vector_frame(dest,h,hi)
            if i==1 or i%tlog==0 or i%ck==0 or hi==steps:
                f.flush();ms=[z.summary() for z in h.flows]
                ma=[p['Ma_max'] for p in ms];dr=[p['drho_max'] for p in ms]
                integ=h.integral().tolist()
                if abs(integ[0]-(c.lx*c.ly-5))>1e-8:raise ArithmeticError('Composite volume')
                t=monotonic()-t0
                checks.append(dict(step=hi,t=rec['t'],Ma=ma,drho=dr,integral=integ))
                status='running' if hi!=steps else 'complete'
                if max(ma)>.24 or max(dr)>.08 or not np.isfinite(ma+dr+integ).all():status='guard'
                if status=='running' and (t>=budget or (dest/'PAUSE_REQUESTED').exists()):status='paused'
                print(dest.name,'t*',round(rec['t'],3),'CD',round(val['CD'],5),'CL',round(val['CL'],5),
                      'Ma',round(max(ma),4),'elapsed',round(prior+t,1),'s',flush=True)
                if status=='paused' or i%ck==0 or hi==steps:
                    save_ck(dest,h,(dest/'force.csv').read_text(),pu,checks,prior+t,key)
                progress=dict(reason=status,step=hi,t=rec['t'],elapsed=prior+t,checks=checks)
                if status!='complete':savejson(dest/'progress.json',progress)
                if status=='paused':return status
                if status=='guard':raise FloatingPointError('Health check')
    x=np.atleast_1d(np.genfromtxt(dest/'force.csv',names=True,delimiter=','))
    if len(x)!=len(pu) or len(x)!=steps//gap:raise ArithmeticError('Incomplete force history')
    w=h.wall
    np.savez_compressed(dest/'wall.npz',pu=pu,t=x['t'],xy=w.r,n=w.n)
    stats=[]
    for a,b in ((80,300),(80,190),(190,300),(80,135),(135,190),(190,245),(245,300)):
        if end<b:continue
        mask=(x['t_me']>=a)&(x['t_me']<b);m=rowmetrics(x[mask],gap*c.dt)
        probe=x['wake_v'][(x['t']>=a)&(x['t']<b)]
        stats.append(dict(start=a,end=b,n=int(mask.sum()),**m,St_probe=peaks(probe,gap*c.dt)['St']))
    savejson(dest/'windows.json',stats)
    savejson(dest/'progress.json',progress)
    if stats:print(stats[0],flush=True)
    return 'complete'
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['u030','u020','domain','stretch'])
    p.add_argument('--budget',type=float,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    result=run(OUT/f'M3_{a.name}',a.name,budget=a.budget,resume=a.resume)
    if result!='complete':raise SystemExit(3)
