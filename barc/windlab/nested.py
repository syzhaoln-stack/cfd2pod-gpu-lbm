"""Experimental cell-centred 2:1 overlap. Fine patch spans z periodically.
Two fine time steps per coarse step. This prototype is not a conservative flux
register. Test acoustic, grid-aligned and oblique vortex transmission separately.
"""
from functools import lru_cache
import numpy as np
from . import codegen
from .engine import Flow
from .geometry import empty

def weights(coord,degree):
    a=np.floor(coord).astype('i')
    s=coord-a
    if degree==1:return np.column_stack([a,a+1]),np.column_stack([1-s,s])
    if degree!=3:raise ValueError('Select polynomial degree 1 or 3')
    nodes=np.column_stack([a-1,a,a+1,a+2])
    return nodes,np.column_stack([-s*(s-1)*(s-2)/6,(s+1)*(s-1)*(s-2)/2,-(s+1)*s*(s-2)/2,(s+1)*s*(s-1)/6])

def grid3(points,nz):
    x,y=points
    return np.tile(x,nz),np.tile(y,nz),np.repeat(np.arange(nz,dtype='i'),len(x))
def tensor(points,shape,degree,periodic_y=False,box=False):
    xx,yy,zz=points
    nz,ny,nx=shape
    def weigh(t):
        if box:return np.column_stack([np.floor(t),np.ceil(t)]).astype('i'),np.full((len(t),2),.5)
        return weights(t,degree)
    k,a=weigh(xx);l,b=weigh(yy)
    if periodic_y:l%=ny
    if k.min()<0 or k.max()>=nx or l.min()<0 or l.max()>=ny:raise ValueError('Interpolation crosses outer boundary')
    cells=(k[:,None,:]+nx*l[:,:,None]).reshape(len(k),-1)
    wt=(a[:,None,:]*b[:,:,None]).reshape(len(k),-1)
    if nz>1:
        m,c=weigh(zz);m%=nz
        cells=(cells[:,None,:]+nx*ny*m[:,:,None]).reshape(len(k),-1)
        wt=(wt[:,None,:]*c[:,:,None]).reshape(len(k),-1)
    return cells,wt

@lru_cache(maxsize=8)
def cuda_transfer(q,dtype,device,model='rlb'):
    import cupy as cp
    src=codegen.transfer_source(codegen.Options(q=q,dtype=dtype,model=model))
    return cp.RawKernel(src,'wl_transfer',options=('--std=c++14','--fmad=false'))

class Map:
    def __init__(self,src,dst,target,origin,weight,factor):
        if not np.isfinite(factor) or src.backend!=dst.backend or src.o.dtype!=dst.o.dtype or src.o.q!=dst.o.q:
            raise ValueError('Incompatible grids')
        if src.o.model!=dst.o.model:raise ValueError('Keep the same collision at both resolutions')
        model='rr3' if src.o.model=='rr3' else 'rlb'
        self.src=src;self.dst=dst
        xp=src.xp
        if (not np.allclose(weight.sum(1),1,atol=1.e-10) or origin.min()<0 or origin.max()>=src.n
            or target.min()<0 or target.max()>=dst.n or len(np.unique(target))!=len(target)
            or origin.size>=2**31 or weight.shape!=origin.shape):raise ValueError("Invalid coupling map")
        if np.any(src.geom['solid'].ravel()[origin%(src.nx*src.ny)]) or np.any(dst.geom['solid'].ravel()[target%(dst.nx*dst.ny)]):
            raise ValueError('The interface stencil must not intersect a solid')
        self.sites=len(target)
        self.factor=src.dtype(factor)
        self.idx=(xp.asarray(target,dtype='i',order='C'),xp.asarray(origin,dtype='i',order='C'),xp.asarray(weight,dtype=src.dtype,order='C'))
        self.meta=tuple(map(np.int32,(src.n,dst.n,origin.shape[1],len(target))))
        if src.backend=='cpu':
            self.fn=codegen.cpu(codegen.Options(q=src.o.q,dtype=src.o.dtype,model=model),transfer=True)
            self.ptr=tuple(a.ctypes.data for a in self.idx)
        else:self.fn=cuda_transfer(src.o.q,src.o.dtype,xp.cuda.Device().id,model)
    def apply(self,a,b,t,alpha=0.):
        if self.src.backend=='cpu':
            self.fn(a.ctypes.data,b.ctypes.data,t.ctypes.data,*self.ptr,*self.meta,alpha,self.factor)
        else:self.fn(((self.sites+127)//128,),(128,),(a,b,t,*self.idx,*self.meta,self.src.dtype(alpha),self.factor))

class Pair:
    def __init__(self,coarse,fine,x0,y0,degree=3,rescale=True,rim=2,overlap=3,feedback_width=3,full_y=False):
        c=self.coarse=coarse;f=self.fine=fine
        if (f.beta or not all(isinstance(a,int) for a in (x0,y0,degree,rim,overlap,feedback_width))
           or f.nx%2 or f.ny%2 or (c.nz==1 and f.nz!=1) or (c.nz>1 and f.nz!=2*c.nz)
           or c.o.z!='periodic' or f.o.z!='periodic'
           or f.o.x!='periodic' or f.o.y!='periodic'
           or (full_y and (c.o.y!='periodic' or f.ny!=2*c.ny or y0!=0))
           or abs((f.tau-.5)-2*(c.tau-.5))>1e-10
           or min(abs(f.tau-1),abs(c.tau-1))<.01
           or rim<1 or overlap<(rim+2)//2 or feedback_width<2):
            raise ValueError('Inconsistent 2:1 geometry, time scaling or near-unit relaxation time')
        self.x0=x0;self.y0=y0;self.full_y=full_y
        self.overlap=overlap;self.rim=rim;self.feedback_width=feedback_width
        self.ratio=(f.tau-1)/(2*(c.tau-1)) if rescale else 1.
        # Prolong from the coarse grid onto a fine halo. Cell centres are offset by a quarter coarse spacing.
        y,x=np.mgrid[:f.ny,:f.nx]
        band=(x<rim)|(x>=f.nx-rim)
        if not full_y:band|=(y<rim)|(y>=f.ny-rim)
        x,y,z=grid3((x[band],y[band]),f.nz)
        dest=(z*f.ny+y)*f.nx+x
        coords=(x0+(x+.5)*.5-.5,y0+(y+.5)*.5-.5,(z+.5)*.5-.5)
        src,wt=tensor(coords,c.shape,degree,full_y)
        self.prolong=Map(c,f,dest,src,wt,self.ratio)
        # Restrict via a volume average over 4 or 8 children. The underlying coarse
        # state lies inside an overlap; only the interior ring is fed back.
        h,w=f.ny//2,f.nx//2
        y,x=np.mgrid[:h,:w]
        dist=np.minimum(x,w-1-x)
        if not full_y:dist=np.minimum(dist,np.minimum(y,h-1-y))
        ring=(dist>=overlap)&(dist<overlap+feedback_width)
        x,y,z=grid3((x[ring],y[ring]),c.nz)
        dest=(z*c.ny+(y+y0))*c.nx+(x+x0)
        src,wt=tensor((2*x+.5,2*y+.5,2*z+.5),f.shape,1,full_y,True)
        self.restrict=Map(f,c,dest,src,wt,1/self.ratio)
        self.lo=(x0+overlap,y0+(0 if full_y else overlap))
        self.hi=(x0+w-overlap,y0+h-(0 if full_y else overlap))
    def sync(self):
        c=self.coarse;f=self.fine
        self.restrict.apply(f.a,f.a,c.a)
        self.prolong.apply(c.a,c.a,f.a)
    def advance(self,cmdfine):
        """cmdfine has 2 rows per coarse step. Fine impulse is averaged over this call."""
        c=self.coarse;f=self.fine;xp=f.xp
        cmdfine=np.ascontiguousarray(cmdfine,dtype=f.dtype)
        if cmdfine.ndim!=2 or cmdfine.shape[1]!=2 or len(cmdfine)%2 or not len(cmdfine):raise ValueError('Even number of fine commands required')
        commands=cmdfine[::2].copy()
        commands[:,1]+=cmdfine[1::2,1]
        # Accumulate all fine impulses with one reset instead of averaging per half step.
        integrate=f.o.integrate
        if integrate:f.imp.fill(0)
        for j in range(len(commands)):
            c.advance(commands[j:j+1])
            if f.backend=='cpu':
                if f.beta or not integrate:f.advance(cmdfine[2*j:2*j+1])
                else:f._advance_cpu(cmdfine[2*j:2*j+1]);f.step+=1
            else:
                if f.beta or not integrate:f.advance(cmdfine[2*j:2*j+1])
                else:f._advance_gpu(cmdfine[2*j:2*j+1]);f.step+=1
            self.prolong.apply(c.b,c.a,f.a,.5)
            if f.backend=='cpu':
                if f.beta or not integrate:f.advance(cmdfine[2*j+1:2*j+2])
                else:f._advance_cpu(cmdfine[2*j+1:2*j+2]);f.step+=1
            else:
                if f.beta or not integrate:f.advance(cmdfine[2*j+1:2*j+2])
                else:f._advance_gpu(cmdfine[2*j+1:2*j+2]);f.step+=1
            self.sync()
        if integrate:f.imp*=f.dtype(1/len(cmdfine))
    def composite(self):
        """Replace covered cells by averages of active fine-level populations for diagnostics."""
        c=self.coarse;f=self.fine
        q=c.o.q
        avg=f.a.reshape((q,c.nz,f.nz//c.nz,f.ny//2,2,f.nx//2,2)).mean(axis=(2,4,6))
        x,y=self.lo;u,v=self.hi
        a=c.a.copy()
        a[:,:,y:v,x:u]=avg[:,:,y-self.y0:v-self.y0,x-self.x0:u-self.x0]
        return a
