"""Run at most one convective unit from the identical CPU checkpoint on CPU/CUDA.
This checks short trajectory consistency only. No direct use of the full simulation paths.
"""
from dataclasses import replace
from pathlib import Path
import argparse,csv,hashlib,platform,time,json
import numpy as np
from windlab.levels import Nested,layout,reference
from windlab.engine import host

def digest(f):
    with Path(f).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def prepare(p,n,backend):
    s=json.loads((p/'spec.json').read_text(encoding='utf-8-sig'))
    c=replace(reference(s['case']['nd']),Re=1000.)
    h=Nested(layout(n),c,backend=backend)
    for k,v in h.description().items():
        if k!='backend' and s[k]!=v:raise ValueError(('Reference and source mismatch',k))
    with np.load(p/'initial_t80.npz',allow_pickle=False) as z:
        if str(z['signature'])!=s['signature']:raise ValueError('Invalid checkpoint identity')
        for i,f in enumerate(h.flows):
            f.step=int(z['steps'][i]);f.a[...]=f.xp.asarray(z['a'+str(i)])
            f.b.fill(0);f.imp.fill(0)
            assert f.step*(h.ratio>>i)==round(80./c.dt)
    h.leaf.sync()
    return h
def do(h,u):
    h.leaf.sync();t=time.perf_counter()
    h.advance(u);h.leaf.sync();tim=time.perf_counter()-t
    val,_,_=h.wall.sample(0.)
    val['wake_v']=h.probe()[0]
    return val,tim
def checkpoint_delta(cpu,device):
    acc=0.;den=0.;peak=0.
    for f,g in zip(cpu.flows,device.flows):
        y=host(g.a)
        if f.step!=g.step or not np.isfinite(y).all():raise ArithmeticError('invalid checked state')
        res=np.subtract(f.a,y,dtype=np.float64)
        acc+=float(np.sum(res**2));den+=float(np.sum(f.a.astype('d')**2));peak=max(peak,float(abs(res).max()))
    return float(np.sqrt(acc/den)),peak
def probe(n,backend,bins,base):
    if backend not in ('cpu','cuda','cuda-split') or n not in (3,4) or bins not in range(1,11):raise ValueError('Invalid bounded probe')
    p=Path(base)/('M%d_closed'%n)
    original=np.genfromtxt(p/'force.csv',delimiter=',',names=True)
    rows=original[800:800+bins]
    np.testing.assert_allclose(rows['t_me'],80.05+.1*np.arange(bins),rtol=0,atol=1.e-9)
    c=prepare(p,n,'cpu');g=prepare(p,n,backend) if backend!='cpu' else None
    if g is not None and checkpoint_delta(c,g)!=(0.,0.):raise ArithmeticError('checkpoint transfer')
    stride=round(.1/c.case.dt)
    u=np.zeros((stride,2),'f4');u[:,0]=c.case.ul
    keys=['CD','CL','CM','CDp0','CLp0','CMp0','wake_v']
    data=[]
    for i,r in enumerate(rows):
        cpu,tc=do(c,u)
        if c.leaf.step!=r['step']:raise ArithmeticError('wrong sample')
        dc=max(abs(cpu[k]-r[k]) for k in keys)
        obs=dict(time=float(r['t']),cpu_reference_max_abs=float(dc),cpu_wall_s=tc)
        if dc>1.e-5:raise ArithmeticError(('CPU replay changed',dc))
        if g is not None:
            val,tg=do(g,u)
            d={k:float(abs(cpu[k]-val[k])) for k in keys}
            l2,peak=checkpoint_delta(c,g)
            if not np.isfinite([*d.values(),l2,peak]).all():raise ArithmeticError('non-finite solver output')
            obs.update(gpu_wall_s=tg,delta=d,all_stored_populations_rel_l2=l2,max_abs_population=peak,
                       cpu_force={k:float(cpu[k]) for k in keys},gpu_force={k:float(val[k]) for k in keys})
        data.append(obs)
    def median(field):return float(np.median([z[field] for z in data[1:]])) if bins>1 else None
    rec=dict(levels=n,backend=backend,source_sha=digest(p/'initial_t80.npz'),history_sha=digest(p/'force.csv'),
             fingerprint=c.description()['kernel_hash'],sites=c.description()['sites'],steps_per_bin=stride,
             timed='0.1 time unit per bin, advance plus device synchronization, excluding field and force retrieval. First bin excluded from median.',
             median_cpu_s=median('cpu_wall_s'),trajectory=data,device_executed=g is not None)
    if g:
        rec.update(median_cuda_s=median('gpu_wall_s'),max_force_abs=max(max(z['delta'][k] for k in keys[:3]) for z in data),
                   max_pop_l2=max(z['all_stored_populations_rel_l2'] for z in data))
    return rec
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--backend',choices=['cpu','cuda','cuda-split'],default='cpu')
    arg.add_argument('--base',type=Path,default=Path('evidence/re1000'))
    arg.add_argument('--bins',type=int,choices=range(1,11),default=5)
    arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    driver=None
    if a.backend!='cpu':
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()==0:raise RuntimeError('No visible GPU')
        q=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        driver=dict(device=str(q['name']),cupy=cp.__version__,driver=cp.cuda.runtime.driverGetVersion(),
                    runtime=cp.cuda.runtime.runtimeGetVersion())
    rec=dict(scope='Short trajectory replay only. No validation of long-time statistics, grid convergence or GPU speedup.',device=driver,
             backend=a.backend,python=platform.python_version(),numpy=np.__version__,cases=[])
    for n in [3,4]:
        result=probe(n,a.backend,a.bins,a.base);rec['cases'].append(result)
        print(n,a.backend,len(result['trajectory']),'bins CPU archive gap',max(x['cpu_reference_max_abs'] for x in result['trajectory']),
              'GPU CD/CL/CM delta',result.get('max_force_abs','not run'),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf8') as f:json.dump(rec,f,ensure_ascii=False,allow_nan=False,indent=2)
if __name__=='__main__':main()
