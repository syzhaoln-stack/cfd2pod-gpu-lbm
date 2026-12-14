"""Time-series reduction for BARC. No force-based trimming of a record is allowed."""
from pathlib import Path
import json,csv
import numpy as np
from .bridge import savejson

REFERENCE=dict(CD=.9437,CLmean=-.0155,CLrms=.2893,St=.1274,L1=3.955)
def loadrows(path):
    return np.atleast_1d(np.genfromtxt(Path(path)/'force.csv',delimiter=',',names=True))

def moments(y):
    return dict(mean=float(np.mean(y)),std=float(np.std(y)),maximum=float(np.max(y)),minimum=float(np.min(y)))

def spectrum(y,dt,refine=8):
    """One-sided Hann periodogram. Padding interpolates peak location, not resolution."""
    n=len(y)
    if n<12:raise ValueError("Too short for an FFT")
    w=np.hanning(n);nfft=int(n*refine)
    x=(y-y.mean())*w
    freq=np.fft.rfftfreq(nfft,dt)
    psd=abs(np.fft.rfft(x,n=nfft))**2*(2*dt/np.dot(w,w))
    psd[0]*=.5
    if nfft%2==0:psd[-1]*=.5
    return freq,psd

def align_reference(stats,y,dt,reynolds):
    """Use the peak of f S_lift for comparison with CQ21. Retain the ordinary peak for diagnostics."""
    f,p=spectrum(y,dt)
    ii=np.flatnonzero((f>=.04)&(f<=.30))
    if ii.size and np.std(y)>=1.e-9:
        premultiplied=float(f[ii[np.argmax(f[ii]*p[ii])]])
    else:
        premultiplied=None
    avg=stats['basic']
    avg['St_fs']=premultiplied
    stats['frequency_definition']=dict(St='largest ordinary lift PSD peak in band',
        St_fs='maximum f times lift PSD in band',band_St_D=[.04,.30],
        reference_metric='St_fs',coefficient='CL',window='Hann',padding_factor=8)
    if reynolds==3000:
        refs={'CD':REFERENCE['CD'],'CLrms':REFERENCE['CLrms'],
              'L1':REFERENCE['L1'],'St_fs':REFERENCE['St']}
        stats['signed_deviation_pct_vs_dns']={k:float(100*(avg[k]/v-1)) for k,v in refs.items()
                                             if avg.get(k) is not None}
    return stats
def peaks(y,dt,band=(.04,.30)):
    n=len(y)
    if n<12 or np.std(y)<1e-9:return dict(St=None,peaks=[],resolution=1/(n*dt),cycles=0.)
    f,p=spectrum(y,dt)
    ix=np.flatnonzero((p[1:-1]>p[2:])&(p[1:-1]>=p[:-2]))+1
    ix=ix[(f[ix]>=band[0])&(f[ix]<=band[1])]
    inds=[]
    for k in ix[np.argsort(-p[ix])]:
        if all(abs(f[j]-f[k])>1/(n*dt) for j in inds):inds.append(k)
        if len(inds)==3:break
    raw=int(np.argmax(p[1:]))+1
    return dict(St=float(f[inds[0]]) if inds else None,
       peaks=[[float(f[j]),float(p[j]/p[inds[0]])] for j in inds],
       resolution=1/(n*dt),cycles=float(f[inds[0]]*n*dt) if inds else 0.,
       dominant_all=float(f[raw]),dominant_to_band=float(p[raw]/p[inds[0]]) if inds else None)
def rowmetrics(a,dt):
    return dict(CD=float(np.mean(a['CD'])),CDstd=float(np.std(a['CD'])),CLmean=float(np.mean(a['CL'])),
        CLrms=float(np.std(a['CL'])),CMmean=float(np.mean(a['CM'])),CMrms=float(np.std(a['CM'])),
        CDp1=float(np.mean(a['CDp1'])),CDp0=float(np.mean(a['CDp0'])),St=peaks(a['CL'],dt)['St'],
        St_pressure=peaks(a['CLp1'],dt)['St'],CDpstd=float(np.std(a['CDp1'])))
def zeros(x,u):
    j=np.flatnonzero((u[:-1]<0)&(u[1:]>=0))
    return (x[j]-u[j]*(x[j+1]-x[j])/(u[j+1]-u[j])).tolist()
def primary(x,u):
    roots=zeros(x,u)
    start=[v for v in roots if (v>=1. and v<=4.95)]
    persist=[]
    for v in start:
        post=u[(x>=v)&(x<=min(5.,v+.2))]
        pre=u[(x<v)&(x>=v-.2)]
        if len(pre) and len(post) and np.mean(pre)<0 and np.mean(post)>0:persist.append(v)
    return dict(roots=roots,last=roots[-1] if roots else None,persistent=persist,L1=persist[-1] if persist else None)
def shear(c,raw):
    """Near-wall kinematic gradient from one-sided linear/quadratic reconstructions."""
    d=c['nd']
    v1,v2=raw[2],raw[3]
    g=(9*v1-v2)/3.
    yp=.5*np.sqrt(abs(g)*c['Re']/d)
    layers={}
    x=(np.arange(5*d)+.5)/d
    for name,v in [('near_cell',v1),('wall_grad',g)]:
        bot=v[2*d:7*d];top=v[7*d:]
        layers[name]={lab:primary(x,u) for lab,u in [('top',top),('bottom',bot),('both',.5*(top+bot))]}
    return layers,dict(zip(['p50','p95','p99','max'],np.percentile(yp[2*d:],[50,95,99,100]).tolist()))
def blockstats(values):
    """Non-overlapping block dispersion. Not a guarantee of independence."""
    s=np.array(values,dtype=float)
    return dict(min=float(s.min()),max=float(s.max()),std=float(np.std(s)),
                spread=float(np.ptp(s)),n=len(s))
def analyze(folder,allow_partial=False):
    folder=Path(folder)
    plan=json.loads((folder/'spec.json').read_text())
    st=json.loads((folder/'progress.json').read_text())
    if not allow_partial and st['reason']!='complete':raise RuntimeError('Unfinished case')
    if not (folder/'surface.npz').is_file():
        # A compact backup contains the reduced wall.csv and statistics, not the surface history.
        # Do not destroy those results by recomputing an incomplete replacement.
        raise FileNotFoundError('surface.npz required for a full reduction. Existing statistics are preserved. Use bench.barc_audit for a compact backup.')
    c=plan['case'];dt=plan['actual_interval'];gap=round(dt/plan['dt']);discard=plan['discard']
    if not c.get('integrate'):raise ValueError('Single-step subsampling is a diagnostic only')
    if c['signal']!='steady':raise ValueError('Use pulse analysis')
    data=loadrows(folder)
    past=data[(data['step']%gap==0)&(data['t_me']>=discard)]
    if len(past)<36:raise RuntimeError('Not enough observations after spin-up')
    if (not np.allclose(np.diff(past['t_me']),dt,rtol=0,atol=1e-10)
        or abs(past['CD_bg']).max()>1e-10):
        raise ValueError('Irregular sampling or acceleration in steady window')
    avg=rowmetrics(past,dt)
    stats=dict(status=st['reason'],window=[float(past['t_me'][0]),float(past['t_me'][-1])],
        samples=len(past),physics_t=len(past)*dt,basic=avg,full={k:moments(past[k]) for k in
            ('CD','CL','CM','CDp1','CLp1','CMp1','CDp0','CLp0','CMp0')},
        cd_band=peaks(past['CD'],dt,(.04,.6)),lift_band=peaks(past['CL'],dt),
        Ma_sampled=max(d['Ma_max'] for d in st['checks']),drho_sampled=max(d['drho_max'] for d in st['checks']))
    cuts=np.array_split(past,4)
    chunks=[rowmetrics(s,dt) for s in cuts]
    stats['blocks']=chunks
    stats['block_variability']={k:blockstats([s[k] for s in chunks]) for k in ('CD','CLmean','CLrms','CMrms','St')
                 if all(s[k] is not None for s in chunks)}
    a,b=[rowmetrics(s,dt) for s in np.array_split(past,2)]
    stats['halves']=[a,b]
    stats['half_difference']={k:b[k]-a[k] for k in a if a[k] is not None and b[k] is not None}
    progress=[]
    for timepoint in np.arange(float(discard)+20.,past['t'][-1]+1.,10.):
        sub=past[past['t_me']<timepoint]
        if len(sub)>=36:progress.append(dict(time=timepoint,**rowmetrics(sub,dt)))
    stats['cumulative']=progress
    if (folder/'surface.npz').exists():
        with np.load(folder/'surface.npz') as s:
            times=s['times']
            good=(times-.5*dt>=discard)
            pu=s['values'][good].reshape(-1,4,12*c['nd'])
            if len(pu)!=len(past):raise ValueError('Sample alignment')
            mean=np.mean(pu,axis=0,dtype='d')
            stats['separation'],stats['yp_mean_proxy']=shear(c,mean)
            stats['basic']['L1']=stats['separation']['wall_grad']['both']['L1']
            stats['basic']['L1_first']=stats['separation']['near_cell']['both']['L1']
            stats['L1_blocks']=[shear(c,r.mean(axis=0,dtype='d'))[0]['wall_grad']['both']['L1'] for r in np.array_split(pu,4)]
            stats['press_reeval_error']=float(np.max(abs(pu[:,0]@(-s['normals'][:,0]/c['nd'])-past['CDp1'])))
            if s['span'].size:
                z=s['span'][good].astype('d')
                stats['per_span_mean_check']=float(abs(z.mean(1)[:,1]-past['CL']).max())
                if z.shape[1]>1:
                    l=z[:,:,1]-z[:,:,1].mean(axis=0)
                    cov=np.array([np.mean(l*np.roll(l,k,axis=1)) for k in range(z.shape[1]//2+1)])
                    stats['span']=dict(nz=c['nz'],span_D=c['nz']/c['nd'],
                        local_rms_avg=float(z[:,:,1].std(0).mean()),load_rms=float(z[:,:,1].mean(1).std()),
                        rms_z=float(np.sqrt(np.mean(z[:,:,1].var(1)))),
                        rho=(cov/max(cov[0],1e-30)).tolist(),
                        lag_D=(np.arange(len(cov))/c['nd']).tolist())
            x,y=s['xy'].T
            table=np.column_stack([x,y,s['normals'],mean.T,pu[:,0].std(0,dtype='d'),1.5*mean[0]-.5*mean[1]])
            np.savetxt(folder/'wall.csv',table,delimiter=',',header='x_D,y_D,nx,ny,Cp1,Cp2,u1,u2,Cp1_rms,Cp_wall',comments='')
    align_reference(stats,past['CL'],dt,c['Re'])
    stats['step_averaging_transfer_at_St_ref']=float(abs(np.sinc(.1274*dt)/np.sinc(.1274*plan['dt'])))
    f,p=spectrum(past['CL'],dt)
    np.savetxt(folder/'spectra.csv',np.column_stack([f,p,spectrum(past['CD'],dt)[1],spectrum(past['CM'],dt)[1],
       spectrum(past['CLp1'],dt)[1]]),header='f_D_over_U,CL,CD,CM,CLp1',delimiter=',',comments='')
    savejson(folder/'stats.json',stats)
    return stats
if __name__=='__main__':
    import sys
    for p in sys.argv[1:]:
        r=analyze(p)
        print(p,{k:round(v,5) if v is not None else None for k,v in r['basic'].items()},r['lift_band']['peaks'])
