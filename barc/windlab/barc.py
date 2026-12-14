"""BARC 5:1, zero incidence. Use D,U_inf, rho and D/U_inf as units.
Geometric alignment is enforced so that pressure probes are placed analytically.
"""
from dataclasses import dataclass,asdict
import numpy as np
import time,json,os,csv,hashlib
from pathlib import Path
from .engine import Flow,host,Options
from .lattice import eq,fields
from .rectangle import rectangle
from .bridge import savejson

@dataclass(frozen=True)
class BARC:
    nd:int=16
    nz:int=1
    Re:float=3000.
    ul:float=.035
    lx:float=60
    ly:int=40
    xc:float=20
    vertex:str='closed'
    model:str='rlb'
    cs:float=.14
    magic:float=3/16
    dtype:str='f4'
    ramp:float=8.
    seed_amp:float=.002
    seed:int=1107
    sponge:float=5.
    regularize_ends:bool=True
    outlet:str='characteristic'
    beta:float=0.
    filter_every:int=16
    integrate:bool=True
    signal:str='steady'
    pulse_at:float=80.
    pulse_duration:float=30.
    pulse_ratio:float=.4
    lateral:str='slip'
    def __post_init__(self):
        if (not all(isinstance(j,int) for j in (self.nd,self.nz,self.ly,self.seed))
            or not (float(self.xc*self.nd).is_integer() and float(self.lx*self.nd).is_integer())
            or self.nd%2 or self.nd<6 or self.nz<1 or self.nz==2 or self.ly<8
            or self.xc<6 or self.lx-self.xc<7+self.sponge
            or not np.isfinite([self.ul,self.Re,self.ramp,self.cs,self.seed_amp,self.sponge,
                                self.magic,self.pulse_ratio,self.pulse_at,self.pulse_duration]).all()
            or min(self.ul,self.Re,self.ramp,self.magic,self.pulse_duration)<=0 or self.ul>.1
            or self.pulse_ratio<0 or self.pulse_at<self.ramp or self.sponge<0
            or self.dtype not in ('f4','f8') or self.model not in ('rlb','bgk','trt','rr3','rr3-bulk')
            or (self.model=='rr3-bulk' and self.nz!=1)
            or self.vertex not in ('closed','pass') or self.seed<0
            or not 0<=self.beta<=1 or not isinstance(self.filter_every,int) or self.filter_every<1
            or self.signal not in ('steady','pulse') or self.outlet not in ('pressure','characteristic','nee-pressure','nee-characteristic','nee-buffer-characteristic','nee-buffer-convective')
            or self.lateral not in ('slip','uniform','open-pressure')
            or (self.lateral=='open-pressure' and self.nz!=1)
            or (self.lateral in ('uniform','open-pressure') and (not self.outlet.startswith('nee-') or self.beta))
            or (self.outlet.startswith('nee-buffer-') and self.sponge>=self.xc-2.5)
            or not 0<=self.cs<=.3 or not 0<=self.seed_amp<=.05):raise ValueError(asdict(self))
    @property
    def tau(self):return .5+3*self.ul*self.nd/self.Re
    @property
    def dt(self):return self.ul/self.nd
    @property
    def dims(self):return int(self.lx*self.nd),self.ly*self.nd,self.nz
    @property
    def center(self):return int(self.xc*self.nd),self.ly*self.nd//2
    def flow(self,backend='cpu',threads=128,void=False):
        if self.outlet.startswith('nee-buffer-') and not self.sponge:
            raise ValueError('The external grid requires a nonzero buffer width')
        nx,ny,nz=self.dims
        if nx*ny*nz>2**31-1:raise MemoryError('Too many sites')
        g=rectangle(self.nd,nx,ny,*self.center,vertex=self.vertex,void=void)
        o=Options(9 if nz==1 else 19,model=self.model,x=self.outlet,y=self.lateral,dtype=self.dtype,
                 sponge=self.sponge>0,les=self.cs>0,regularize_ends=self.regularize_ends,integrate=self.integrate)
        return Flow(g,self.tau,nz=nz,options=o,backend=backend,magic=self.magic,cs=self.cs,
                    sponge=self.sponge*self.nd,threads=threads,beta=self.beta,filter_every=self.filter_every)
    def commands(self,last):
        t=np.arange(last+1,dtype=np.float64)*self.dt
        v=.5*(1-np.cos(np.pi*np.minimum(t/self.ramp,1.)))
        if self.signal=='pulse':
            r=np.clip((t-self.pulse_at)/self.pulse_duration,0,1)
            v+=.5*self.pulse_ratio*(1-np.cos(2*np.pi*r))
        v*=self.ul
        return np.ascontiguousarray(np.stack([v[:-1],np.diff(v)],axis=1),self.dtype)

def add_seed(f,c,spanwise=True):
    """One compact divergence-free seed near wake at half-ramp. No ongoing forcing."""
    if c.seed_amp==0:return
    xp=f.xp
    x,y=c.center
    d=c.nd
    box=np.s_[:,y-d:y+d,x+3*d:x+5*d]
    a=f.a[(slice(None),)+box]
    # psi compact, value AND discrete outside derivative vanish at the ROI boundary.
    m=np.arange(2*d)
    dist=(m-(2*d-1)*.5)/(d-2)
    q=np.maximum(1-dist**2,0)**4
    psi=(q[:,None]*q[None,:])*(1+.25*dist)
    phi=np.ones((c.nz,1,1))
    if c.nz>1 and spanwise:
        rng=np.random.default_rng(c.seed)
        z=2*np.pi*np.arange(c.nz)[:,None,None]/c.nz
        for i in range(1,min(c.nz//2,6)+1):
            phi+=.6/np.sqrt(i)*np.cos(i*z+rng.uniform(0,2*np.pi))
    psi=psi*phi
    du=(np.roll(psi,-1,1)-np.roll(psi,1,1))/2
    dv=(np.roll(psi,1,2)-np.roll(psi,-1,2))/2
    factor=c.ul*c.seed_amp/np.sqrt(np.max(du**2+dv**2))
    dr,u,v,w=map(host,fields(f.st,a,xp))
    q3=c.model in ('rr3','rr3-bulk')
    delta=eq(f.st,[u+du*factor,v+dv*factor,w],dr,dtype='d',third=q3)-eq(f.st,[u,v,w],dr,dtype='d',third=q3)
    a+=xp.asarray(delta,dtype=f.dtype)

class Wall:
    def __init__(self,c,f):
        self.c=c;self.f=f
        d=c.nd; x,y=c.center
        il=x-5*d//2;ir=x+5*d//2; ib=y-d//2; it=y+d//2
        xx=np.arange(il,ir); yy=np.arange(ib,it)
        solid=f.geom['solid']
        assert int(solid.sum())==5*d*d
        # order front, base, bottom, top. n outward. For pressure, force=-p*n.
        s=(np.arange(5*d)+.5)/d-2.5
        t=(np.arange(d)+.5)/d-.5
        self.r=np.column_stack([np.r_[np.full(d,-2.5),np.full(d,2.5),s,s],np.r_[t,t,np.full(5*d,-.5),np.full(5*d,.5)]])
        self.n=np.repeat([[-1.,0],[1.,0],[0,-1.],[0,1.]], [d,d,5*d,5*d],axis=0)
        self.ind=[]
        for layer in range(2):
            a=np.r_[np.full(d,il-1-layer),np.full(d,ir+layer),xx,xx]
            b=np.r_[yy,yy,np.full(5*d,ib-1-layer),np.full(5*d,it+layer)]
            assert not solid[b,a].any()
            self.ind.append(a+b*f.nx)
        self.ind=f.xp.asarray(self.ind)
        self.base=np.column_stack([-self.n[:,0],-self.n[:,1],-self.r[:,0]*self.n[:,1]+self.r[:,1]*self.n[:,0]])/d
        self.take=np.s_[:,y-2*d:y+2*d,x-4*d:x+4*d]
        self.frame=np.s_[f.nz//2,y-3*d:y+3*d,x-5*d:min(x+13*d,f.nx)]
    def surface_values(self,pop):
        f=self.f;c=self.c;xp=f.xp
        # Sparse gather before host transfer. Sum links per z-plane before averaging in z.
        a=pop.reshape(f.o.q,f.nz,-1)[:,:,self.ind]
        density,u,_,_=fields(f.st,a,xp)
        cp=density*(2/(3*c.ul**2))
        return host(xp.stack([cp,u/c.ul],axis=0).mean(axis=1,dtype=xp.float64))
    def sample(self,acc,acc_mean=None):
        f=self.f;c=self.c;xp=f.xp
        pu=self.surface_values(f.a)
        p1,p2=pu[0];v1,v2=pu[1]
        wall=1.5*p1-.5*p2
        f1=p1@self.base
        f0=wall@self.base
        j=f.force()
        me=np.array([j[0],j[1],j[3]/c.nd])*(2/(c.nd*c.ul**2))
        # This uniform-driving body-force representation omits the physical imposed
        # pressure gradient. For a 5D x D rectangle it contributes 10 a* to CD only.
        bg=10*acc
        mbg=10*(acc if acc_mean is None else acc_mean)
        out=dict(CD=me[0]+mbg,CL=me[1],CM=me[2],CD_body=me[0],CD_bg=mbg,CDp_bg=bg,
                 CDp1=f1[0]+bg,CLp1=f1[1],CMp1=f1[2],CDp0=f0[0]+bg,CLp0=f0[1],CMp0=f0[2])
        if f.nz>1:
            imp=f.imp
            per=-xp.sum(imp,axis=1,dtype=xp.float64)@xp.asarray(f.st.c,dtype=xp.float64)
            per=host(per)*(2/(c.nd*c.ul**2))
        else:per=me[:2][None,:]
        return out,pu,per[:,:2]
    def mean_roi(self,probe_file=None,time_d=None,*,previous=False):
        f=self.f
        values=(fields(f.st,f.b[(slice(None),)+self.take],f.xp) if previous else f.fields(self.take))
        if probe_file is not None:
            # Four x/D planes, counted from the LE, matching JFM 946 A35 fig. 4.
            # Retain velocity before any span, time, or top/bottom averaging.
            d=self.c.nd;xp=f.xp
            ix=xp.arange(3,7)*d
            iy=xp.arange(d)+d//2
            ii=xp.concatenate([2*d+iy,2*d-1-iy])
            strip=xp.stack([r[:,ii,:] for r in values[1:]])
            vel=.5*(strip[...,ix-1]+strip[...,ix])/self.c.ul
            # components, z, two sides * d heights, station -> side, station, component, height, z
            uvw=host(vel).reshape(3,f.nz,2,d,4).transpose(2,4,0,3,1).astype('f')
            np.savez(probe_file,t=time_d,u=uvw)
        return np.stack([host(t.mean(axis=0,dtype=f.xp.float64)) for t in values],axis=0)
    def render_roi(self):
        f=self.f
        d,u,v,w=f.fields(self.frame)
        return np.stack([host(t) for t in (u,v,w,d)]).astype('f')

    def volume(self,filename,t):
        """Near-body velocities at every span station, distinct from the single-plane movie."""
        f=self.f;c=self.c
        x,y=c.center;d=c.nd
        region=np.s_[:,y-5*d//2:y+5*d//2,x-4*d:min(x+10*d,f.nx)]
        dr,u,v,w=f.fields(region)
        xx,yy,zz=[(np.arange(n)+.5)/d-o for n,o in zip(u.shape[::-1],(4.,2.5,.5*c.nz/d))]
        uvw=np.stack([host(a/c.ul).astype('f') for a in (u,v,w)])
        np.savez_compressed(filename,t=t,nd=d,u=uvw,x=xx,y=yy,z=zz,
               mask=f.geom['solid'][region[1:]],drho=host(dr).astype('f'))

def parity_advance(f,c,commands):
    """Observe the two-step force mode over one regular bin. No filtering or population changes.

    Preserve the ordered sum of link impulses for wall sampling. On GPU, reduce
    both aggregates on device, fetching one extra set of force coefficients.
    Only the spatially integrated wall impulse is projected (not the analytic
    background). The first lattice step of this bin is the positive phase.
    """
    n=len(commands)
    if n<4 or n%2 or not f.o.integrate:raise ValueError('Need even integrated bins of at least four steps')
    w=(2./n)*np.sin(np.pi*(np.arange(n)+.5)/n)**2
    w[1::2]*=-1
    total=f.xp.zeros_like(f.imp)
    alt=f.xp.zeros_like(f.imp)
    for i in range(n):
        f.advance(commands[i:i+1])
        total+=f.imp
        alt+=f.imp*f.dtype(w[i])
    f.imp[...]=alt
    j=f.force()
    f.imp[...]=total*f.dtype(1./n)
    a=np.array([j[0],j[1],j[3]/c.nd])*(2./(c.nd*c.ul**2))
    if not np.isfinite(a).all():raise FloatingPointError('Nonfinite two-step projection')
    return dict(steps=n,CD_body=float(a[0]),CL=float(a[1]),CM=float(a[2]))

def run(path,c,*,end=240.,discard=60.,interval=.10,monitor=4.,mean_interval=.4,backend='cpu',
        threads=128,frames=None,checkpoint=0.,resume=False,ma_limit=.38,rho_limit=.15,log=True,
        max_wall=0.,sample_span=True,patch=None,span_seed=True,volumes=None,station_planes=False,
        wake_probe_D=None,even_bins=False,audit_parity=False,pair_fields=False):
    """Run a complete case. checkpoint and all times except max_wall are in D/U_inf.

    even_bins rounds the requested interval to an even number of fine steps.
    audit_parity also measures a signed, Hann-weighted lattice-Nyquist projection
    at monitor bins of uniform runs. This is not a physical standard deviation.
    pair_fields reads the previous time level of the uniform double buffer.
    It writes a separate phase_fields.npz at half-step shifted times. It does not
    modify the state, the impulse integration, or the original wall and mean data.
    All three options default to off for exact reproduction of existing work.
    """
    path=Path(path);path.mkdir(exist_ok=True,parents=True)
    if end<=discard or min(interval,mean_interval,monitor,discard)<=0 or checkpoint<0:raise ValueError('Sampling plan')
    if frames and (len(frames)!=3 or frames[2]<=0 or frames[0]>frames[1]):raise ValueError('Bad frame schedule')
    if volumes and (c.nz<=1 or len(volumes)!=3 or volumes[2]<=0 or volumes[0]>volumes[1]):
        raise ValueError('Volumes require 3D and [start,end,interval].')
    if (path/'spec.json').exists() and not resume:raise FileExistsError(str(path))
    if type(even_bins)!=bool or type(audit_parity)!=bool:raise ValueError('Expected boolean bin settings')
    if type(pair_fields)!=bool:raise ValueError('Expected boolean pair_fields')
    if pair_fields and patch is not None:raise ValueError('Previous time level only supported for a uniform lattice')
    even_bins=even_bins or audit_parity
    if even_bins and not c.integrate:raise ValueError('Even-bin sampling requires integrated impulses')
    if audit_parity and patch is not None:raise ValueError('Parity audit requires a uniform lattice')
    if c.model=='rr3-bulk' and patch is not None:raise ValueError('Bulk-relaxation comparison requires a uniform D2Q9 grid')
    pair=None; local=c
    if patch is None:
        f=c.flow(backend,threads)
        last=round(end/c.dt)
        gap=max(2,2*round(interval/(2*c.dt))) if even_bins else max(1,round(interval/c.dt))
    else:
        if patch.get('storage')=='templates':
            from .compact import TemplatePatch as Patch
        else:
            from .patch import Patch
        pair,local,patchinfo=Patch(**patch).build(c,backend,threads)
        f=pair.fine
        last=round(end/(2*c.dt))*2
        gap=max(2,round(interval/(2*c.dt))*2)
    if audit_parity and gap<4:raise ValueError('Parity audit needs at least four steps per bin')
    wall=Wall(local,f)
    act=gap*c.dt
    seed_at=round(c.ramp*.5/act)*gap
    if seed_at==0 or gap>last:raise ValueError('Increase sampling frequency')
    times=c.commands(last)
    case_record=asdict(c)
    if c.lateral=='slip':case_record.pop('lateral')  # keep earlier signatures stable
    plan=dict(case=case_record,end=end,discard=discard,interval=interval,actual_interval=act,
              monitor=monitor,mean_interval=mean_interval,frames=frames,checkpoint=checkpoint,
              dt=c.dt,steps=last,seed_step=seed_at,n=f.n,fluid=f.n-c.nz*5*c.nd**2,tau=c.tau,grid=c.dims,
              geometry=f.geom['meta'],backend=backend,threads=threads,kernel_fingerprint=f._fingerprint,
              ma_limit=ma_limit,rho_limit=rho_limit,sample_span=sample_span)
    signed=json.dumps([f._fingerprint,case_record,discard,act,mean_interval,frames,sample_span],sort_keys=True)
    if even_bins:
        plan['sampling']=dict(even_bins=True,steps_per_bin=gap,audit_parity=audit_parity,
                    incomplete_tail_steps=last%gap,projection='alternating Hann, half-cell, first sign positive' if audit_parity else None)
        signed+='!paired_bins_v1'+str(audit_parity)
    if pair_fields:
        signed+='!phase_fields_v1'
        plan['phase_fields']=dict(file='phase_fields.npz',pair_times='t - dt/2',
            samples='one pair of adjacent steps per original snapshot',
            surface_prior='same order and units as surface.npz at t - dt',
            mean_order=['Cp','u/U','v/U','w/U'],mean_stride=gap*max(1,round(mean_interval/act)),
            note='The raw impulse, mean, probes, station planes and surface files are unchanged.')
    if wake_probe_D is not None:
        if not np.isfinite(wake_probe_D) or wake_probe_D<=0:
            raise ValueError('Use a downstream probe')
        px=local.center[0]+(2.5+wake_probe_D)*local.nd
        py=local.center[1]
        if not float(px).is_integer() or px<1 or px>=f.nx-1:
            raise ValueError('Wake probe must be on a cell face inside the domain')
        ix=int(px)
        if pair is not None:
            # The four probe sites must be inside the resolved fine region,
            # away from the interface band used for interpolation and restriction.
            margin=2*(patchinfo['overlap']+patchinfo['feedback_width'])+patchinfo['rim']
            if min(ix,py,f.nx-ix,f.ny-py)<=margin:raise ValueError('Wake probe intersects interface support')
        wake_sel=np.s_[:,py-1:py+1,ix-1:ix+1]
        if np.any(f.geom['solid'][wake_sel[1:]]):raise ValueError('Wake probe touching solid')
        signed+='!wake_probe_v1'+str(float(wake_probe_D))
        plan['wake_probe']=dict(distance_from_TE_D=float(wake_probe_D),x_D=ix/c.nd,y_D=py/c.nd,
                                field='wake_v',units='Uinf',location='four-neighbor and span mean at t')
        if pair is not None:
            plan['wake_probe'].update(x_D=c.xc+2.5+wake_probe_D,y_D=c.ly*.5,grid='fine',
                 local_x_D=ix/local.nd,local_y_D=py/local.nd,interface_margin_sites=margin)
    if pair is not None:
        plan['patch']=patchinfo
        plan['n']=patchinfo['sites_stored']
        plan['fluid']=plan['n']-5*(c.nd**2*c.nz+(c.nd//2)**2*max(c.nz//2,1))
        plan['equivalent_uniform_n']=int(np.prod(c.dims))
        signed+=json.dumps(patchinfo,sort_keys=True)
    if backend=='cpu':plan['workers']=f.workers
    if not span_seed:
        plan['span_seed']=False
        signed+='!z_invariant_seed'
    if volumes:
        plan['volumes']=volumes
        signed+='!V'+json.dumps(volumes)
        (path/'volumes').mkdir(exist_ok=True)
        vstep=max(1,round(volumes[2]/act))
    if station_planes:
        if c.nz<3:raise ValueError('Station planes require a 3D case')
        (path/'stations').mkdir(exist_ok=True)
        plan['stations']={'x_from_LE':[1.5,2.5,3.5,4.5],'y_abs':(.5+(np.arange(c.nd)+.5)/c.nd).tolist(),
                          'axes':['side','station','uvw','y_abs','z'],'side':['top','bottom'],
                          'velocity_units':'Uinf, global Cartesian components','x_interpolation':'two-point mean'}
        signed+='!planes_v1'
    plan['signature']=hashlib.sha256(signed.encode()).hexdigest()
    cutoff=path/'state.npz'
    hist=path/'force.csv'
    pmean=np.zeros((4,4*c.nd,8*c.nd),float)
    if pair_fields:prior_sum=np.zeros_like(pmean);prior_surf=[];prior_times=[]
    count=0
    records=[];surf=[];span=[];checks=[];elapsed=0.;samples=[]
    tick=round(monitor/act) or 1
    avgstep=round(mean_interval/act) or 1
    ck=max(1,round(checkpoint/act))
    fstep=max(1,round(frames[2]/act)) if frames else 0
    if resume:
        prior=json.loads((path/'spec.json').read_text(encoding='utf8'))
        if prior['signature']!=plan['signature']:raise ValueError('Checkpoint settings changed')
        f.restore(cutoff)
        if pair is not None:
            pair.coarse.restore(path/'coarse.npz')
            if pair.coarse.step*2!=f.step:raise ValueError('Mismatched refinement checkpoint')
        with np.load(path/'partial.npz',allow_pickle=False) as a:
            for name,target in [('surf',surf),('span',span),('samples',samples)]:target.extend(a[name])
            count=int(a['count']);pmean=a['pmean'];elapsed=float(a['elapsed'])
            if pair_fields:
                prior_sum=a['prior_sum'];prior_surf.extend(a['prior_surf']);prior_times.extend(a['prior_times'])
                if (len(prior_surf)!=len(samples) or count!=len(prior_times) or
                    prior_sum.shape!=pmean.shape or not np.isfinite(prior_sum).all()):
                    raise ValueError('Mismatched phase-field checkpoint')
            checks=json.loads(str(a['checks']))
            if int(a['step'])!=f.step or f.step%gap or f.step>=last:raise ValueError('Incompatible checkpoint')
        with hist.open(newline='') as stream:
            for row in csv.DictReader(stream):
                parsed={k:float(v) for k,v in row.items()}
                if (parsed['step']!=(len(records)+1)*gap or not np.isfinite(list(parsed.values())).all()
                    or abs(parsed['t']-parsed['step']*c.dt)>1.e-9):
                    raise ValueError('Missing or invalid pre-checkpoint force sample')
                records.append(parsed)
                # A crash can leave an incomplete CSV line after the last committed sample.
                if parsed['step']==f.step:break
        if (not records or records[-1]['step']!=f.step or len(surf)!=len(records)
                or len(samples)!=len(records) or (sample_span and len(span)!=len(records))
                or not np.allclose(samples,np.arange(1,len(records)+1)*act,rtol=0,atol=1.e-9)):
            raise ValueError('Load history and checkpoint differ')
    if frames:(path/'frames').mkdir(exist_ok=True)
    savejson(path/'spec.json',plan)
    f.sync();start=time.perf_counter()
    def now():return elapsed+time.perf_counter()-start
    def status(reason):
        effective=f.n if pair is None else patchinfo['updates_per_fine_step']
        return dict(step=f.step,wall_s=now(),MLUPS=(effective*f.step*1e-6/max(now(),1e-9)),reason=reason,checks=checks)
    def save_restart():
        tmp=path/'temp.partial.npz'
        optional=dict(prior_sum=prior_sum,prior_surf=prior_surf,prior_times=prior_times) if pair_fields else {}
        np.savez(tmp,step=f.step,surf=surf,span=span,samples=samples,pmean=pmean,count=count,elapsed=now(),checks=json.dumps(checks),**optional)
        f.save(cutoff)
        if pair is not None:pair.coarse.save(path/'coarse.npz')
        os.replace(tmp,path/'partial.npz')
    stopped=False
    user_pause=False
    with hist.open('w',newline='') as stream:
        writer=None
        if records:
            writer=csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader();writer.writerows(records)
        while f.step<last:
            step0=f.step
            cmd=times[f.step:min(f.step+gap,last)]
            parity=None
            if audit_parity and len(cmd)==gap and (step0==0 or (step0//gap+1)%tick==0 or step0+gap==last):
                parity=parity_advance(f,c,cmd)
            else:
                (pair or f).advance(cmd)
            if f.step==seed_at:add_seed(f,local,spanwise=span_seed)
            t=f.step*c.dt
            i=f.step//gap
            acc=float(times[f.step-1,1])*c.nd/c.ul**2
            acc_mean=float(times[step0:f.step,1].mean(dtype='f8'))*c.nd/c.ul**2 if c.integrate else acc
            val,pu,perz=wall.sample(acc,acc_mean)
            t_me=(.5*(step0+f.step) if c.integrate else f.step-.5)*c.dt
            record=dict(step=f.step,t=t,t_me=t_me,U=float(times[f.step-1].sum())/c.ul,acc=acc,**val)
            if wake_probe_D is not None:
                record['wake_v']=float(host(f.fields(wake_sel)[2]).mean(dtype='f8'))/c.ul
            if not np.isfinite(list(record.values())).all():
                savejson(path/'progress.json',status('nonfinite'))
                raise FloatingPointError(f'Nonfinite forces at {f.step}')
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=record.keys());writer.writeheader()
            records.append(record);writer.writerow(record)
            if f.step%gap==0:
                if pair_fields:
                    prior=wall.surface_values(f.b)
                    if not np.isfinite(prior).all():raise FloatingPointError('Nonfinite prior wall data')
                    prior_surf.append(prior.astype('f'))
                if t>=discard and i%avgstep==0:
                    file=path/'stations'/f'{f.step:010d}.npz' if station_planes else None
                    pmean+=wall.mean_roi(file,t);count+=1
                    if pair_fields:
                        prior_sum+=wall.mean_roi(previous=True)
                        prior_times.append(t-.5*c.dt)
                if sample_span:span.append(perz.astype('f'))
                samples.append(t);surf.append(pu.astype('f'))
                if frames and frames[0]<=t<=frames[1] and i%fstep==0:
                    np.savez_compressed(path/'frames'/f'{f.step:010d}.npz',t=t,raw=wall.render_roi())
                if volumes and volumes[0]<=t<=volumes[1] and i%vstep==0:
                    wall.volume(path/'volumes'/f'{f.step:010d}.npz',t)
            if i%tick==0 or i==1 or f.step==last:
                try:
                    state=f.summary()
                    if pair is not None:
                        outer=pair.coarse.summary()
                        state['coarse']=outer
                        for attr in ('drho_max','Ma_max'):
                            state['inner_'+attr]=state[attr]
                            state[attr]=max(state[attr],outer[attr])
                except FloatingPointError:
                    savejson(path/'progress.json',status('invalid state'));raise
                state.update(t=t)
                if parity is not None:state['two_step_projection']=parity
                checks.append(state)
                stream.flush()
                if log:print(path.name,f't*={t:.2f} CD={record["CD_body"]:.3f} CL={record["CL"]:.3f} Ma={state["Ma_max"]:.4f} |d|={state["drho_max"]:.4f} {now():.1f}s',flush=True)
                if state['Ma_max']>=ma_limit or state['drho_max']>=rho_limit:
                    savejson(path/'progress.json',status('monitor stop'))
                    raise FloatingPointError(f'Monitor exceeded at step {f.step}')
                savejson(path/'progress.json',status('running'))
                # File-based voluntary stop at a complete load bin, checked only
                # at monitoring instants. Keep the tested max-wall behaviour.
                user_pause=(path/'PAUSE_REQUESTED').is_file() and f.step<last and f.step%gap==0
                if user_pause or (max_wall and time.perf_counter()-start>=max_wall and f.step<last):
                    stopped=True;stream.flush()
                    if checkpoint or user_pause:save_restart()
                    break
            if checkpoint and i%ck==0 and f.step%gap==0 and f.step<last:
                stream.flush();save_restart()
    f.sync()
    if count:
        m=pmean/count
        np.savez_compressed(path/'mean.npz',cp=m[0]*2/(3*c.ul**2),u=m[1]/c.ul,v=m[2]/c.ul,
            w=m[3]/c.ul,nsamples=count,x=(np.arange(8*c.nd)+.5)/c.nd-4,y=(np.arange(4*c.nd)+.5)/c.nd-2,
            mask=f.geom['solid'][wall.take[1:]])
    np.savez_compressed(path/'surface.npz',values=np.asarray(surf),times=samples,xy=wall.r,normals=wall.n,
                        span=np.asarray(span),labels=['Cp_first','Cp_second','u_first','u_second'])
    if pair_fields:
        # Endpoints t and t-dt form a symmetric pair around t-dt/2, not t_me.
        extra={}
        if count:
            scale=np.array([2/(3*c.ul**2),1/c.ul,1/c.ul,1/c.ul])[:,None,None]/(2*count)
            extra=dict(mean_pair=(pmean+prior_sum)*scale,mean_half_difference=(pmean-prior_sum)*scale)
            if not np.isfinite(extra['mean_pair']).all():raise FloatingPointError('Nonfinite paired mean')
        np.savez_compressed(path/'phase_fields.npz',surface_prior=np.asarray(prior_surf),
            surface_mid_t=np.asarray(samples)-.5*c.dt,mean_mid_t=np.asarray(prior_times),
            mean_count=count,labels=['Cp','u/U','v/U','w/U'],**extra)
    result=status('paused' if user_pause else 'budget' if stopped else 'complete')
    savejson(path/'progress.json',result)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--backend',choices=['cpu','cuda','cuda-split'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf8'))
    run(a.folder,BARC(**cfg['case']),backend=a.backend,resume=a.resume,**cfg['run'])
