"""Paired post-start intervention. NEVER included as an independent startup.
Switch only tangent topology at t*=80. A fixed 55-unit buffer precedes 135..245.
"""
import argparse,csv,hashlib,json
from time import monotonic
from dataclasses import replace
import numpy as np
from .movie1000 import OUT,loads,read
from .re1000 import vector_frame
from windlab.levels import Nested,reference,layout
from windlab.bridge import savejson
from .multirun import save_ck,restore
from windlab.statistics import rowmetrics,peaks

def run(n,budget,resume=False):
    name='M%d_closed'%n
    home=OUT/name; s=read(home/'spec.json'); snap=home/'initial_t80.npz'
    original=s['case'];d=original['nd'];c=replace(reference(d,'pass'),Re=1000.)
    h=Nested(layout(n),c)
    out=OUT/'fork'/('M%d_switched'%n)
    spec=h.description()
    with snap.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    ref_flow=Nested(layout(n),replace(c,vertex='closed'))
    for k,v in ref_flow.description().items():
        assert v==s[k],('source changed',k)
    for k,v in spec.items():
        if k=='case':assert dict(v,vertex='closed')==s[k]
        elif k!='kernel_hash':assert v==s[k],k
    for old,new in zip(ref_flow.flows,h.flows):
        # Native fingerprint includes geometry. The eight tangent directions must be
        # the only difference, with the same mask at each level.
        np.testing.assert_array_equal(old.geom['solid'],new.geom['solid'])
        assert old.geom['meta']['n_links']==new.geom['meta']['n_links']+8
        assert old.geom['meta']['fluid_to_fluid']==8 and new.geom['meta']['fluid_to_fluid']==0
    del ref_flow
    # Derive the short reference from this run, not a pre-existing private file.
    # Rechecking both control volumes before creating the branch avoids a partial directory.
    from .corner1000 import one
    one(name,80)
    reference_record=read(OUT/'corners'/f'{name}_80.json')
    if reference_record['summary']['sha256']!=sha:
        raise ValueError('Corner reference is for a different t*=80 checkpoint')
    ref=[r for r in reference_record['bins'] if r['treatment']=='pass']
    if len(ref)!=10:raise ArithmeticError('Expected 10 reference bins for the switched branch')
    spec['original_kernel_hash']=s['kernel_hash']
    spec.update(start=80.,end=245.,settle=55.,primary=[135.,245.],source=name,sha=sha,source_sign=s['signature'],
        probe=[9.5,0.],intervention='identical populations, closed -> pass, no reseed',frame_interval=2.5,
        reference='OpenLB 1.9 setBouzidiBoundary.h:242-264, selection logic only',
        run_sha=hashlib.sha256(open(__file__,'rb').read()).hexdigest())
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest();spec['signature']=key
    hist='';checks=[];prior=0.;pu=[]
    if resume:
        hist,pu,checks,prior=restore(out,h,key)
    else:
        with np.load(snap,allow_pickle=False) as a:
            assert str(a['signature'])==s['signature']
            for i,f in enumerate(h.flows):
                f.a[...]=a['a'+str(i)];f.b.fill(0);f.imp.fill(0);f.step=int(a['steps'][i])
            assert h.leaf.step==round(80./c.dt)
        out.mkdir(parents=True,exist_ok=False);savejson(out/'spec.json',spec)
    gap=round(.1/c.dt);end=round(245./c.dt)
    cmd=np.zeros((gap,2),dtype='f4');cmd[:,0]=c.ul
    clock=monotonic()
    with (out/'force.csv').open('w',encoding='utf8',newline='') as stream:
        if hist:stream.write(hist)
        writer=None
        for lo in range(h.leaf.step,end,gap):
            h.advance(cmd);hi=lo+gap;j=hi//gap
            val,u,_=h.wall.sample(0.)
            row=dict(step=hi,t=c.dt*hi,t_me=.5*c.dt*(lo+hi),U=float(cmd[0,0])/c.ul,acc=0.,**val,wake_v=h.probe()[0])
            if j<=810:
                for col in ('CD','CL','CM'):np.testing.assert_allclose(val[col],ref[j-801][col],atol=2.e-7,rtol=0)
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n')
                if not hist:writer.writeheader()
            writer.writerow(row);pu.append(u.astype('f4'))
            if j%25==0:vector_frame(out,h,hi)
            if j==810 or j%50==0:
                stream.flush()
                vals=[f.summary() for f in h.flows]
                ma=max(z['Ma_max'] for z in vals);rr=max(z['drho_max'] for z in vals)
                checks.append(dict(step=hi,t=hi*c.dt,Ma=ma,drho=rr))
                used=monotonic()-clock;reason='complete' if hi==end else 'running'
                if not np.isfinite([ma,rr]).all() or ma>.24 or rr>.08:reason='guard'
                if reason=='running' and (used>=budget or (out/'PAUSE_REQUESTED').exists()):reason='paused'
                print(name,'change at 80, now',round(row['t'],3),'Ma',round(ma,4),'elapsed',round(prior+used,2),flush=True)
                if j%250==0 or reason!='running':
                    save_ck(out,h,(out/'force.csv').read_text(),pu,checks,prior+used,key)
                if reason!='complete':savejson(out/'progress.json',dict(t=hi*c.dt,reason=reason,checks=checks,elapsed=prior+used))
                if reason in ('paused','guard'):raise SystemExit(3)
    x=loads(out);assert len(x)==1650
    np.savez_compressed(out/'wall.npz',pu=pu,t=x['t'],xy=h.wall.r,n=h.wall.n)
    finalize(n)
def finalize(n):
    """A checkpoint at 80 is shared by both branches. First NEW end sample is 80.1."""
    home=OUT/f'M{n}_closed';out=OUT/'fork'/f'M{n}_switched'
    s=read(out/'spec.json')
    x=loads(out);base=loads(home)
    np.testing.assert_allclose(x['t'],np.arange(801,2451)/10.,rtol=0,atol=1.e-10)
    assert len(base)>=2450 and s['source_sign']==read(home/'spec.json')['signature']
    with np.load(out/'checkpoint.npz',allow_pickle=False) as z:
        assert str(z['signature'])==s['signature'] and z['steps'][-1]==x['step'][-1]
        checks=json.loads(str(z['checks']));elapsed=float(z['elapsed'])
        assert len(z['pu'])==len(x) and abs(checks[-1]['t']-245.)<1.e-10
        assert all(u['Ma']<=.24 and u['drho']<=.08 for u in checks)
        assert str(z['csv'])==(out/'force.csv').read_text()
        with np.load(out/'wall.npz',allow_pickle=False) as wall:
            np.testing.assert_array_equal(wall['pu'],z['pu'])
            np.testing.assert_allclose(wall['t'],x['t'],rtol=0,atol=1.e-10)
    probe_t=np.r_[base['t'][799],x['t']]
    probe_v=np.r_[base['wake_v'][799],x['wake_v']]
    np.testing.assert_allclose(probe_t,np.arange(800,2451)/10.,rtol=0,atol=1.e-10)
    data=[]
    for l,r in [(135,245),(135,190),(190,245),(80,135),(80,245)]:
        m=x[(x['t_me']>=l)&(x['t_me']<r)]
        v=probe_v[(probe_t>=l)&(probe_t<r)]
        assert len(v)==len(m)==10*(r-l)
        data.append(dict(start=l,end=r,**rowmetrics(m,.1),St_probe=peaks(v,.1)['St']))
    savejson(out/'windows.json',data)
    savejson(out/'progress.json',dict(t=245.,reason='complete',checks=checks,elapsed=elapsed,
        step=int(x['step'][-1]),probe80='shared value from source at switch, only for windows starting at 80',
        finalize_sha=hashlib.sha256(open(__file__,'rb').read()).hexdigest()))
    print(data[0],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('n',type=int,choices=[3,4]);a.add_argument('--budget',type=float,required=True);a.add_argument('--resume',action='store_true')
    z=a.parse_args();run(z.n,z.budget,z.resume)
