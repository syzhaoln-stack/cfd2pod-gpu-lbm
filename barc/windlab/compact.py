"""Opt-in, exact stencil sharing for the experimental two-level interface.

A target row stores three int32s: destination, its first source, and a template
offset. The displacements and real weights of every distinct tensor stencil
are shared. Factorize x-y from z BEFORE building the map. Only the lookup
changes; the sequence of interpolation and population reconstruction is intact.
"""
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from pathlib import Path
import hashlib,numpy as np
from .nested import Pair,Map,tensor,weights
from .patch import Patch
from .rectangle import rectangle
from .engine import Flow,Options
from . import codegen

def template_kernel(src):
    """Use the original post-collision transfer code with a different address layout."""
    edits=[
        ('int width,int row,real alpha,real factor) {','int width,int row,int rows,real alpha,real factor) {'),
        ('int v=row*width+k;', 'int v=destination[2*rows+row]+k;'),
        ('wide idx=from_n*l+origin[v];','wide idx=from_n*l+destination[rows+row]+origin[v];'),
        ('to_n,width,j,alpha,factor);','to_n,width,j,rows,alpha,factor);')]
    for a,b in edits:
        if a not in src:raise RuntimeError('Transfer source changed at '+a)
        src=src.replace(a,b)
    return src

def _templates(index,weight):
    """Group displacements and weights in one or two dimensions. Exact dyadic fractions."""
    n=index.shape[1]
    key=np.concatenate([index-index[:,:1],weight],axis=1)
    table,inv=np.unique(key,axis=0,return_inverse=True)
    lut=table[:,:n].astype('i')
    w=table[:,n:]
    if not np.allclose(w.sum(1),1,rtol=0,atol=1e-13):raise ValueError('Invalid weights')
    return lut,w,inv.reshape(-1).astype('i')

def lookup(src_shape,dst_shape,x,y,x0,y0,degree=3,periodic_y=False,box=False,src_solid=None,dst_solid=None):
    """x,y are 2-D target coordinates relative to their local footprint. z is generated internally."""
    sn,sy,sx=src_shape;dn,dy,dx=dst_shape
    x=np.asarray(x,dtype=np.int64);y=np.asarray(y,dtype=np.int64)
    if (x.ndim!=1 or x.shape!=y.shape or len(x)==0 or min(*src_shape,*dst_shape)<1
        or max(sn*sy*sx,dn*dy*dx)>=2**31 or len(x)*dn*3>=2**31 or degree not in (1,3)):
        raise ValueError('Invalid dimensions')
    if sn==1 and dn!=1 or sn>1 and ((sn!=2*dn if box else dn!=2*sn) or dn<=1):
        raise ValueError('Incompatible spans')
    if box:
        xx,yy=x+x0,y+y0
        a,b=2*x+.5,2*y+.5
    else:
        xx,yy=x,y
        a,b=x0+x*.5-.25,y0+y*.5-.25
    tgt=xx+dx*yy
    if (not (np.all((xx>=0)&(xx<dx)) and np.all((yy>=0)&(yy<dy))) or np.unique(tgt).size!=tgt.size):
        raise ValueError('Invalid target plane')
    xy,wxy=tensor((a,b,None),(1,sy,sx),degree,periodic_y,box)
    if src_solid is not None and np.any(np.asarray(src_solid).ravel()[xy]):raise ValueError('Source in solid')
    if dst_solid is not None and np.any(np.asarray(dst_solid).ravel()[tgt]):raise ValueError('Target in solid')
    if sn==1:
        zz,wz=np.zeros((1,1),dtype='i'),np.ones((1,1))
    else:
        z=np.arange(dn)
        zz,wz=weights(2*z+.5 if box else z*.5-.25,1 if box else degree)
        zz=(zz%sn)*(sx*sy)
    ij,wij,it=_templates(xy,wxy)
    iz,wiz,kt=_templates(zz,wz)
    width=ij.shape[1]*iz.shape[1]
    offsets=(iz[:,None,:,None]+ij[None,:,None,:]).reshape(-1,width)
    factors=(wiz[:,None,:,None]*wij[None,:,None,:]).reshape(-1,width)
    if offsets.size>=2**31:raise OverflowError('Template table too large')
    desc=np.empty((3,dn,len(x)),dtype='i')
    desc[0]=tgt[None]+np.arange(dn)[:,None]*(dx*dy)
    desc[1]=xy[None,:,0]+zz[:,:1]
    desc[2]=(kt[:,None]*len(ij)+it[None])*width
    return desc.reshape(3,-1),np.ascontiguousarray(offsets,dtype='i'),np.ascontiguousarray(factors)

@lru_cache(maxsize=8)
def cuda(q,dtype,device,model):
    import cupy as cp
    src=template_kernel(codegen.transfer_source(Options(q=q,model=model,dtype=dtype)))
    with cp.cuda.Device(device):
        return cp.RawKernel(src,'wl_transfer',options=('--std=c++14','--fmad=false'))

class TemplateMap(Map):
    def __init__(self,src,dst,data,factor):
        if (not np.isfinite(factor) or src.backend!=dst.backend or src.o.dtype!=dst.o.dtype or src.o.q!=dst.o.q or
            src.o.model!=dst.o.model):raise ValueError('Incompatible levels')
        model='rr3' if src.o.model=='rr3' else 'rlb'
        self.src=src;self.dst=dst
        xp=src.xp
        desc,idx,w=data
        self.sites=desc.shape[1];self.factor=src.dtype(factor)
        self.idx=(xp.asarray(desc,dtype='i',order='C'),xp.asarray(idx,dtype='i',order='C'),xp.asarray(w,dtype=src.dtype,order='C'))
        self.meta=tuple(map(np.int32,(src.n,dst.n,idx.shape[1],self.sites)))
        if src.backend=='cpu':
            self.fn=codegen.cpu(Options(q=src.o.q,dtype=src.o.dtype,model=model),transfer='templates')
            self.ptr=tuple(a.ctypes.data for a in self.idx)
        else:self.fn=cuda(src.o.q,src.o.dtype,xp.cuda.Device().id,model)

class TemplatePair(Pair):
    """Same time integration and geometry as Pair. Separate builder keeps old restart signatures stable."""
    def __init__(self,coarse,fine,x0,y0,degree=3,rescale=True,rim=2,overlap=3,feedback_width=3,full_y=False):
        c=self.coarse=coarse;f=self.fine=fine
        if (f.beta or not all(isinstance(a,int) for a in (x0,y0,degree,rim,overlap,feedback_width))
            or f.nx%2 or f.ny%2 or (c.nz==1 and f.nz!=1) or (c.nz>1 and f.nz!=2*c.nz)
            or c.o.z!='periodic' or f.o.z!='periodic' or f.o.x!='periodic' or f.o.y!='periodic'
            or (full_y and (c.o.y!='periodic' or f.ny!=2*c.ny or y0!=0))
            or abs((f.tau-.5)-2*(c.tau-.5))>1e-10 or min(abs(f.tau-1),abs(c.tau-1))<.01
            or rim<1 or overlap<(rim+2)//2 or feedback_width<2):
            raise ValueError('Inconsistent 2:1 geometry, time scaling or relaxation')
        self.x0=x0;self.y0=y0;self.full_y=full_y
        self.overlap=overlap;self.rim=rim;self.feedback_width=feedback_width
        self.ratio=(f.tau-1)/(2*(c.tau-1)) if rescale else 1.
        for box in [False,True]:
            src,dst=(f,c) if box else (c,f)
            h,w=(f.ny//2,f.nx//2) if box else (f.ny,f.nx)
            yy,xx=np.ogrid[:h,:w]
            dist=np.minimum(xx,w-1-xx)+yy*0
            if not full_y:dist=np.minimum(dist,np.minimum(yy,h-1-yy))
            band=(dist>=overlap)&(dist<overlap+feedback_width) if box else (dist<rim)
            y,x=np.nonzero(band)
            data=lookup(src.shape,dst.shape,x,y,x0,y0,degree,full_y,box,src.geom['solid'],dst.geom['solid'])
            mapper=TemplateMap(src,dst,data,1/self.ratio if box else self.ratio)
            if box:self.restrict=mapper
            else:self.prolong=mapper
        self.lo=(x0+overlap,y0+(0 if full_y else overlap))
        self.hi=(x0+f.nx//2-overlap,y0+f.ny//2-(0 if full_y else overlap))

@dataclass(frozen=True)
class TemplatePatch(Patch):
    storage:str='templates'
    def build(self,c,backend,threads):
        if (self.storage!='templates' or c.nd%4 or c.nd<12 or (c.nz!=1 and (c.nz<6 or c.nz%2))
            or c.beta or not c.integrate or self.ly<8 or self.xc<6 or self.lx-self.xc<8):
            raise ValueError('Unsupported patch')
        base=replace(c,nd=c.nd//2,nz=max(1,c.nz//2),integrate=False)
        local=replace(c,lx=self.lx,ly=self.ly,xc=self.xc,sponge=0.)
        a=base.flow(backend,threads)
        nx,ny,nz=local.dims
        g=rectangle(local.nd,nx,ny,*local.center,vertex=local.vertex)
        opt=Options(a.o.q,model=c.model,dtype=c.dtype,les=c.cs>0,integrate=True)
        b=Flow(g,local.tau,nz=nz,options=opt,backend=backend,magic=c.magic,cs=c.cs,threads=threads)
        x0=base.center[0]-local.center[0]//2;y0=base.center[1]-local.center[1]//2
        if local.center[0]%2 or local.center[1]%2 or x0+nx//2>=a.nx-base.nd*c.sponge-3:
            raise ValueError("Interface centres or sponge overlap")
        m=TemplatePair(a,b,x0,y0,self.degree,self.rescale,self.rim,self.overlap,self.feedback_width)
        m.sync()
        src=[(codegen.HERE/j).read_bytes() for j in ('nested.py','transfer.in','patch.py','compact.py')]
        model='rr3' if c.model=='rr3' else 'rlb'
        src.append(template_kernel(codegen.transfer_source(Options(q=a.o.q,model=model,dtype=c.dtype))).encode('utf8'))
        return m,local,dict(**asdict(self),ratio=m.ratio,coarse=base.dims,coarse_tau=base.tau,
                  patch=local.dims,origin_coarse=(x0,y0),coarse_signature=a._fingerprint,
                  interface_sha256=hashlib.sha256(b''.join(src)).hexdigest(),
                  sites_stored=a.n+b.n,updates_per_fine_step=a.n/2+b.n,
                  bound_D=[-self.xc,self.lx-self.xc,-self.ly/2,self.ly/2],
                  prolong_sites=m.prolong.sites,restrict_sites=m.restrict.sites,
                  map_bytes=sum(v.nbytes for pm in (m.prolong,m.restrict) for v in pm.idx))

