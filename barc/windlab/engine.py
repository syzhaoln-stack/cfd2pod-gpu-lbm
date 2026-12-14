"""Fixed-grid wind and channel engine. Populations are [q, z, y, x]."""
from dataclasses import asdict
import hashlib,json,os
from pathlib import Path
import numpy as np
from . import codegen,lattice,geometry
from .codegen import Options

def host(a):
    return a.get() if hasattr(a,'get') else np.asarray(a)

def as_ptr(x):return x.ctypes.data if isinstance(x,np.ndarray) else x

class Flow:
    def __init__(self, geom, tau, *, nz=1, options=Options(), backend='cpu', cs=0.,
                 magic=3/16, sponge=0., profile=0, threads=128, beta=0., filter_every=16):
        self.o=o=options
        self.st=s=lattice.lattice(o.q)
        self.geom=geom
        self.ny,self.nx=ny,nx=geom['index'].shape
        self.nz=nz
        if not isinstance(nz,(int,np.integer)) or min(nx,ny)<3 or nz<1 or (o.q==9 and nz!=1):
            raise ValueError('Require nx,ny>=3, nz>=1 and nz=1 for Q9')
        if o.q==19 and nz<3:raise ValueError('D3Q19 needs at least 3 spanwise cells')
        if nx*ny*nz>2**31-1:raise MemoryError('Use a smaller subdomain. Offsets must fit int32.')
        self.n=nx*ny*nz
        self.shape=(nz,ny,nx)
        self.nw=nw=len(geom['cuts'])
        self.tau=tau
        self.cs=cs
        self.magic=magic
        self.sponge=sponge
        self.profile=profile
        self.threads=threads
        self.beta=beta
        self.filter_every=filter_every
        if not 0<=beta<=1 or not isinstance(filter_every,int) or filter_every<1:
            raise ValueError('Bad filter strength or interval')
        self.dtype=dtype=o.dtype_np
        if (not np.isfinite(tau+cs+magic+sponge) or dtype(tau)<=.5 or magic<=0 or cs<0 or o.les!=(cs>0)
            or o.sponge!=(sponge>0) or sponge<0 or sponge>=nx or profile not in (0,1,2)
            or profile==2 and (nz<3 or o.z!='wall') or threads not in (32,64,128,256,512)):
            raise ValueError("Check tau, mode flags, profile, sponge and launch size")
        ids=np.ascontiguousarray(geom['index'],np.int32).copy()
        ids[geom['solid']!=0]=-2
        if o.x.startswith('nee-') and (nx<5 or np.any(ids[:,[0,1,nx-2,nx-1]]!=-1)):
            raise ValueError('NEE needs two clear boundary layers on both open planes')
        if o.y=='uniform' and (profile!=0 or beta):
            raise ValueError('Uniform far field requires uniform inlet and no filter')
        if o.y=='open-pressure' and (profile!=0 or beta or nz!=1 or ny<5 or np.any(ids[[0,1,ny-2,ny-1]]!=-1)):
            raise ValueError('Pressure side planes need uniform inflow, D2Q9, no filter and clear boundary strips')
        cut=np.require(geom['cuts'],np.float32,['C','A'])
        if (cut.shape!=(nw,9) or np.any((cut<0)|(cut>1)|~np.isfinite(cut))
            or (ids>=nw).any() or not np.array_equal(np.sort(ids[ids>=0]),np.arange(nw))):
            raise ValueError('Bad wall geometry')
        if nw and ((ids[[0,-1]]!=-1).any() or (ids[:,[0,-1]]!=-1).any()):
            raise ValueError("Leave two fluid sites at each boundary for interpolation")
        self.backend=backend
        if backend in ('cuda','cuda-split'):
            import cupy as xp
            self.fn=codegen.gpu(o,xp.cuda.Device().id,backend=='cuda-split')
            if backend=='cuda-split':
                if max(ny-2,nz)>65535:raise ValueError('Split-grid launch limit')
                edge=ids>=0
                edge[[0,-1],:]=True
                edge[:,[0,-1]]=True
                self.rim=xp.asarray(np.flatnonzero(edge).astype(np.int32))
                self.rim_count=self.rim.size*(nz-2)+2*nx*ny if o.z=='wall' else self.rim.size*nz
                if self.rim_count>2**31-1:raise ValueError('Too many rim sites')
            free,_=xp.cuda.runtime.memGetInfo()
            need=2*o.q*self.n*np.dtype(dtype).itemsize+ids.nbytes+cut.nbytes+o.q*nz*nw*np.dtype(dtype).itemsize
            if need>free*.88:raise MemoryError(f'Core state {need/1e9:.2f} GB > 88% of available VRAM. Reduce cells.')
        elif backend=='cpu':
            xp=np
            self.fn=codegen.cpu(o)
            self.runs=geometry.cpu_runs(ids)
            workers=int(os.environ.get('WINDLAB_WORKERS','1'))
            if not 1<=workers<=64:raise ValueError('WINDLAB_WORKERS must be in [1,64]')
            self.set_workers(workers)
        else: raise ValueError(backend)
        self.xp=xp
        if beta:
            if geom['meta'].get('nd') is None and nw:
                raise ValueError('Directional filter tested for empty or aligned rectangular grids only')
            if nw and ('ratio' not in geom['meta'] or geom['meta'].get('angle')!=0):
                raise ValueError('Filter currently requires aligned rectangles')
            self.tmp=xp.empty((2 if o.q==9 else 3,*self.shape),dtype)
            self.gf=codegen.cpu(o,True) if backend=='cpu' else codegen.gpu_filter(o,xp.cuda.Device().id)
        self.a=xp.zeros((o.q,*self.shape),dtype)
        self.b=xp.zeros_like(self.a)
        self.ids=xp.asarray(ids)
        self.cut=xp.asarray(cut if nw else np.zeros((1,9),np.float32))
        self.imp=xp.zeros((nz,max(1,nw),o.q),dtype)
        self.args=(self.ids,self.cut,self.imp,*map(np.int32,[nx,ny,nz,nw]),*map(dtype,[tau,cs,magic,sponge]),np.int32(profile))
        if backend=='cpu':self.ptrs=tuple(map(as_ptr,self.args))
        self.step=0
        self._fingerprint=hashlib.sha256((json.dumps([asdict(o),self.shape,*map(float,[tau,cs,magic,sponge,profile])],sort_keys=True)
            +hashlib.sha256(ids).hexdigest()+hashlib.sha256(cut.tobytes()).hexdigest()
            +hashlib.sha256(codegen.source(o).encode()).hexdigest()).encode()).hexdigest()
        if beta:
            self._fingerprint=hashlib.sha256((self._fingerprint+str((beta,filter_every))+codegen.guard_source(o)).encode()).hexdigest()
    def filter_pass(self):
        if not self.beta:raise ValueError('Filter not enabled')
        if self.backend=='cpu':
            self.gf(self.a.ctypes.data,self.tmp.ctypes.data,self.ids.ctypes.data,self.nx,self.ny,self.nz,self.beta)
        else:
            launch=((self.n+self.threads-1)//self.threads,);block=(self.threads,)
            self.gf[0](launch,block,(self.a,self.tmp,np.int32(self.n)))
            self.gf[1](launch,block,(self.a,self.tmp,self.ids,np.int32(self.nx),np.int32(self.ny),np.int32(self.nz),self.dtype(self.beta)))
    def set_equilibrium(self,u=0.,v=0.,w=0.,d=0.):
        if self.o.q==9 and np.any(np.asarray(w)!=0):raise ValueError('D2Q9 has no spanwise velocity')
        f=lattice.eq(self.st,[u,v,w],d,self.dtype,third=self.o.model in ('rr3','rr3-bulk'))
        f=f.reshape((self.o.q,)+(1,)*(4-f.ndim)+f.shape[1:])
        self.a[...] = self.xp.asarray(f)
        if self.nw:self.a[:,:,self.ids==-2]=0
        self.b.fill(0)
        self.imp.fill(0)
        self.step=0
    def advance(self,commands):
        """commands[:,0] = inlet u before increment, [:,1] = uniform velocity increment."""
        c=np.ascontiguousarray(commands,dtype=self.dtype)
        if c.ndim!=2 or c.shape[1]!=2 or not np.isfinite(c).all():raise ValueError('commands need shape (n,2), all finite')
        if not self.o.source and np.any(c[:,1]!=0):raise ValueError('enable source for velocity increments')
        if self.o.x!='periodic' and np.any(abs(c[:,0])>=1/(1.,1.5,2.25)[self.profile]):raise ValueError('supersonic input')
        nt=len(c)
        if nt and self.o.integrate:self.imp.fill(0)
        if self.backend=='cpu':
            ks=0
            while ks<nt:
                chunk=min(nt-ks,self.filter_every-self.step%self.filter_every) if self.beta else nt-ks
                self._advance_cpu(c[ks:ks+chunk])
                self.step+=chunk
                if self.beta and self.step%self.filter_every==0:self.filter_pass()
                ks+=chunk
        else:
            self._advance_gpu(c)
            self.step+=nt
        if nt and self.o.integrate:self.imp*=self.dtype(1/nt)

    def set_workers(self,workers):
        """Parallel pull-streaming with one barrier per step. Pin each output run to one writer."""
        if not isinstance(workers,int) or not 1<=workers<=64:raise ValueError('Bad thread count')
        if hasattr(self,'_pool') and self._pool is not None:self._pool.shutdown()
        self._pool=None
        self.workers=min(workers,len(self.runs)*self.nz)
        if self.workers>1:
            from concurrent.futures import ThreadPoolExecutor
            self._pool=ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix='wl')
            bounds=np.linspace(0,len(self.runs)*self.nz,self.workers+1,dtype=int)
            self._slabs=list(zip(bounds[:-1].tolist(),bounds[1:].tolist()))
    def _advance_cpu(self,c):
        nt=len(c)
        if nt and self._pool is None:
            self.fn(self.a.ctypes.data,self.b.ctypes.data,*self.ptrs,c.ctypes.data,nt,
                    self.runs.ctypes.data,len(self.runs),0,len(self.runs)*self.nz)
            if nt%2:self.a,self.b=self.b,self.a
        elif nt:
            # ctypes.CDLL releases the GIL. Neither populations nor the impulse
            # array have a second writer at any site. Operators read only the old state.
            for row in c:
                args=(self.a.ctypes.data,self.b.ctypes.data,*self.ptrs,row.ctypes.data,1,
                      self.runs.ctypes.data,len(self.runs))
                futures=[self._pool.submit(self.fn,*args,lo,hi) for lo,hi in self._slabs]
                for work in futures:work.result()
                self.a,self.b=self.b,self.a
    def _advance_gpu(self,c):
            nt=len(c)
            grid=((self.n+self.threads-1)//self.threads,)
            block=(self.threads,)
            data=(*self.args,self.xp.asarray(c))
            aa=(self.a,self.b,*data)
            bb=(self.b,self.a,*data)
            if self.backend=='cuda-split':
                core,boundary=self.fn
                gc=((self.nx+self.threads-1)//self.threads,self.ny-2,self.nz)
                gr=((self.rim_count+self.threads-1)//self.threads,)
                extra=(self.rim,np.int32(self.rim.size))
                for i in range(nt):
                    arg=(*(aa if i%2==0 else bb),np.int32(i))
                    core(gc,block,arg)
                    boundary(gr,block,(*arg,*extra))
                    if self.beta and (self.step+i+1)%self.filter_every==0:self._filter_buffer(i)
            else:
                for i in range(nt):
                    self.fn(grid,block,(*(aa if i%2==0 else bb),np.int32(i)))
                    if self.beta and (self.step+i+1)%self.filter_every==0:self._filter_buffer(i)
            if nt%2:self.a,self.b=self.b,self.a
    def _filter_buffer(self,i):
        if i%2==0:self.a,self.b=self.b,self.a
        self.filter_pass()
        if i%2==0:self.a,self.b=self.b,self.a
    def sync(self):
        if self.backend!='cpu':self.xp.cuda.get_current_stream().synchronize()
    def fields(self,sl=None):
        return lattice.fields(self.st,self.a if sl is None else self.a[(slice(None),)+sl],self.xp)
    def summary(self,chunk=300000):
        """Bound temporary allocations. Sampled extrema, not full time maxima."""
        xp=self.xp
        sums=xp.zeros(4,dtype=xp.float64)
        vel2=dm=0.
        pop=self.a.reshape((self.o.q,-1))
        for k in range(0,self.n,chunk):
            d,u,v,w=lattice.fields(self.st,pop[:,k:k+chunk],xp)
            vel2=xp.maximum(vel2,xp.max(u*u+v*v+w*w))
            dm=xp.maximum(dm,xp.max(xp.abs(d)))
            for j,t in enumerate((d,u,v,w)):sums[j]+=t.sum(dtype=xp.float64)
        nfl=self.n-self.geom['meta']['n_solid']*self.nz
        avg=host(sums)/nfl
        result=dict(step=self.step,Ma_max=float(xp.sqrt(3*vel2)),drho_max=float(dm),
                    drho_mean=float(avg[0]),ux_mean=float(avg[1]),uy_mean=float(avg[2]),uz_mean=float(avg[3]))
        if not np.isfinite(list(result.values())).all() or result['drho_max']>=1:
            raise FloatingPointError(f'Invalid state at step {self.step}')
        return result
    def force(self):
        """Momentum exchange per slice. With integrate=True this is averaged over the last advance call."""
        if not self.o.force or not self.nw:raise RuntimeError('Require an obstacle and force sampling')
        if not hasattr(self,'_arm'):
            r=geometry.nodes(self.geom)+.5-self.geom['center']
            self._arm=r[:,1,None]*self.st.c[:,0]-r[:,0,None]*self.st.c[:,1]
        acc=host(self.imp.sum(axis=0,dtype=self.xp.float64))/self.nz
        return np.r_[-acc.sum(0)@self.st.c,(acc*self._arm).sum()]
    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp.npz')
        with tmp.open('wb') as stream:
            np.savez(stream,fingerprint=self._fingerprint,step=self.step,pop=host(self.a),imp=host(self.imp))
        os.replace(tmp,path)
    def restore(self,path):
        with np.load(path,allow_pickle=False) as state:
            if str(state['fingerprint'])!=self._fingerprint:raise ValueError('Incompatible mesh, options or kernel')
            self.a[...] = self.xp.asarray(state['pop'])
            self.imp[...] = self.xp.asarray(state['imp'])
            self.step=int(state['step'])
            self.b.fill(0)
