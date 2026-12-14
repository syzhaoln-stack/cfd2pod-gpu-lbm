"""Matched-population counterfactual at four tangent vertex links (eight directions).
An AB split of a frozen checkpoint is a numerical sensitivity test, not an experiment.
Reconstruct an independent control volume entirely within the finest region.
"""
from dataclasses import replace
from pathlib import Path
import argparse,hashlib
import numpy as np
from .movie1000 import read,loads,OUT
from windlab.levels import Nested,layout,reference
from .grid_design import config
from windlab.bridge import savejson
from bench.contour import Links,Contour

class Collar(Nested):
    def _step(self,i,idx,cmd):
        fine=i==len(self.links)
        if fine:
            for j,v in enumerate(self.controls):self.inflow[j]+=v.inward(self.leaf.a)
        super()._step(i,idx,cmd)
        if fine and self.first is None:
            self.first=self.linkwall.flux(self.leaf)

def one(key,t0,duration=1.):
    p=OUT/key;s=read(p/'spec.json')
    if key not in ('M2_closed','M3_closed','M4_closed','M3_pass','M3_design32'):raise ValueError(key)
    if t0==300 and read(p/'progress.json')['reason']!='complete':raise ValueError('incomplete terminal')
    snap=p/('initial_t80.npz' if t0==80 else 'checkpoint.npz')
    if t0 not in (80,300):raise ValueError(t0)
    b=config()[0] if key=='M3_design32' else layout(len(s['blocks']))
    d=b[-1].nd
    c=replace(reference(d,s['case']['vertex']),Re=1000.,ul=s['case']['ul'])
    a=loads(p) if t0==80 else None
    with snap.open('rb') as fp:sha=hashlib.file_digest(fp,'sha256').hexdigest()
    gap=round(.1/c.dt);bins=round(duration/.1)
    cmd=np.zeros((gap,2),'f4');cmd[:,0]=c.ul
    rows=[];sigs=[];maxerr=0.;controls=0.;base=0.;matched=0;nc=None
    for treatment in ('closed','pass'):
        h=Collar(b,replace(c,vertex=treatment))
        if treatment==c.vertex:
            for z,v in h.description().items():
                if v!=s[z]:raise ValueError((key,z))
        with np.load(snap,allow_pickle=False) as z:
            if str(z['signature'])!=s['signature']:raise ValueError('wrong state')
            sig=hashlib.sha256()
            for j,f in enumerate(h.flows):
                f.a[...]=z[f'a{j}'];f.b.fill(0);f.step=int(z['steps'][j]);f.imp.fill(0)
                sig.update(f.a.tobytes());sig.update(f.geom['solid'].tobytes())
            sigs.append(sig.hexdigest())
        assert abs(h.leaf.step*c.dt-t0)<1.e-10
        # Tangent paths do not affect the fluid mask. Do not reset any population.
        h.controls=[Contour(h.view,h.leaf,m) for m in [max(2,d//8),d//3]]
        h.linkwall=Links(h.view,h.leaf)
        counts=h.linkwall.counts.tolist()
        if nc is None:nc=counts
        else:assert nc[:-1]==counts[:-1] and nc[-1]-counts[-1]==8
        for j in range(bins):
            before=np.stack([r.stored(h.leaf.a) for r in h.controls])
            h.inflow=np.zeros_like(before);h.first=None
            h.advance(cmd)
            after=np.stack([r.stored(h.leaf.a) for r in h.controls])
            cv=(h.inflow-(after-before))*h.controls[0].fac/gap
            links=h.linkwall.flux(h.leaf)
            q,_,_=h.wall.sample(0.)
            force=np.array([q[k] for k in ('CD','CL','CM')])
            maxerr=max(maxerr,abs(links.sum(axis=0)-force).max())
            controls=max(controls,abs(cv-force).max())
            if t0==80 and treatment==c.vertex:
                z=a[a['step']==h.leaf.step]
                assert len(z)==1
                base=max(base,max(abs(z[k][0]-q[k]) for k in ('CD','CL','CM','CDp0','CDp1')))
                matched+=1
            item=dict(case=key,start=t0,source=c.vertex,treatment=treatment,nd=d,offset=(j+.5)/10,step=h.leaf.step,
                      CD=q['CD'],CL=q['CL'],CM=q['CM'],CDp=q['CDp0'],first_step_CD=h.first[:,0].sum(),
                      first_touch_CD=h.first[-1,0],cv1_CD=cv[0,0],cv2_CD=cv[1,0])
            item.update({f'CD_{k}':v for k,v in zip(Links.names,links[:,0])})
            if not np.isfinite(list(item.values())[4:]).all():raise ArithmeticError('nonfinite')
            rows.append(item)
    if sigs[0]!=sigs[1] or base>1.e-6 or maxerr>2.e-5 or controls>.003:raise AssertionError((sigs,base,maxerr,controls))
    if t0==80:assert matched==bins
    # On the very first step only tangent populations can change the measured force.
    first=rows[0]['first_step_CD']-rows[bins]['first_step_CD']
    tangent=rows[0]['first_touch_CD']
    np.testing.assert_allclose(first,tangent,atol=2.e-9,rtol=2.e-7)
    def delta(k):return np.array([r[k] for r in rows[:bins]])-np.array([r[k] for r in rows[bins:]])
    cd=delta('CD');direct=delta('CD_corner_touch')
    result=dict(case=key,start=t0,source=c.vertex,nd=d,length=duration,sha256=sha,state_sha=sigs[0],bins=bins,
        matched=matched,matched_error=base if matched else None,max_link_error=maxerr,max_cv_error=controls,count_closed=nc[-1],
        first_step=first,first_step_corner=tangent,first_bin=cd[0],whole=cd.mean(),last_bin=cd[-1],
        touch_mean=direct.mean(),other_mean=(cd-direct).mean(),lift_mean=delta('CL').mean(),moment_mean=delta('CM').mean())
    print(key,t0,'match',base,'cv',controls,'step, bin, whole, touch, rest',*[round(result[q],6) for q in ['first_step','first_bin','whole','touch_mean','other_mean']],flush=True)
    dest=OUT/'corners';dest.mkdir(exist_ok=True)
    savejson(dest/f'{key}_{t0}.json',dict(summary=result,bins=rows))
    return result
