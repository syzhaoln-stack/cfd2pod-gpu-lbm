"""Atomic multilevel checkpoints."""
import io,json,os
import numpy as np
from windlab.engine import host

def save_ck(dest,h,history,pus,checks,elapsed,key):
    raw=dict(signature=key,elapsed=elapsed,csv=history,pu=np.asarray(pus),
             checks=json.dumps(checks,allow_nan=False),steps=[f.step for f in h.flows])
    for i,f in enumerate(h.flows):
        raw['a'+str(i)]=host(f.a)
        raw['j'+str(i)]=host(f.imp)
    tmp=dest/'checkpoint.tmp.npz'
    np.savez(tmp,**raw)
    os.replace(tmp,dest/'checkpoint.npz')

def restore(dest,h,key):
    with np.load(dest/'checkpoint.npz',allow_pickle=False) as z:
        if str(z['signature'])!=key:raise ValueError('Checkpoint signature mismatch')
        for i,f in enumerate(h.flows):
            f.step=int(z['steps'][i]);f.a[...] = f.xp.asarray(z['a'+str(i)])
            f.b.fill(0);f.imp[...]=f.xp.asarray(z['j'+str(i)])
        if not all(f.step*(h.ratio>>i)==h.leaf.step for i,f in enumerate(h.flows)):raise ValueError('Staggered restart')
        history=str(z['csv']);data=np.atleast_1d(np.genfromtxt(io.StringIO(history),delimiter=',',names=True))
        pu=list(z['pu'])
        if len(pu)!=len(data) or data['step'][-1]!=h.leaf.step:raise ValueError('Restart history mismatch')
        return history,pu,json.loads(str(z['checks'])),float(z['elapsed'])
