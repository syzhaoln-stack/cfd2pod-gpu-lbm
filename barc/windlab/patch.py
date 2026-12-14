"""Experimental two-level cylindrical-section case builder.
Half-resolution extended grid outside a refined patch. No spanwise end plates.
"""
from dataclasses import replace,dataclass,asdict
from .engine import Flow,Options
from .rectangle import rectangle
from .nested import Pair
from . import codegen
import hashlib
@dataclass(frozen=True)
class Patch:
    lx:float=24.
    ly:int=12
    xc:float=8.
    degree:int=3
    rescale:bool=True
    rim:int=2
    overlap:int=3
    feedback_width:int=3
    def build(self,c,backend,threads):
        if c.nd%4 or c.nd<12 or (c.nz!=1 and (c.nz<6 or c.nz%2)) or c.beta or not c.integrate:
            raise ValueError('Refinement needs D/dx a multiple of 4 (>=12), paired z, impulse integration, no filter.')
        if self.ly<8 or self.xc<6 or self.lx-self.xc<8:raise ValueError('Patch too small')
        base=replace(c,nd=c.nd//2,nz=max(1,c.nz//2),integrate=False)
        local=replace(c,lx=self.lx,ly=self.ly,xc=self.xc,sponge=0.)
        a=base.flow(backend,threads)
        nx,ny,nz=local.dims
        g=rectangle(local.nd,nx,ny,*local.center,vertex=local.vertex)
        opt=Options(a.o.q,model=c.model,dtype=c.dtype,les=c.cs>0,integrate=True)
        b=Flow(g,local.tau,nz=nz,options=opt,backend=backend,magic=c.magic,cs=c.cs,threads=threads)
        x0=base.center[0]-local.center[0]//2
        y0=base.center[1]-local.center[1]//2
        if local.center[0]%2 or local.center[1]%2 or x0+nx//2>=a.nx-base.nd*c.sponge-3:
            raise ValueError("Interface centres or sponge overlap")
        m=Pair(a,b,x0,y0,self.degree,self.rescale,self.rim,self.overlap,self.feedback_width)
        m.sync()
        # Include the transfer implementation in any restart fingerprint.
        src=[(codegen.HERE/j).read_bytes() for j in ('nested.py','transfer.in','patch.py')]
        model='rr3' if c.model=='rr3' else 'rlb'
        src.append(codegen.transfer_source(Options(q=a.o.q,model=model,dtype=c.dtype)).encode('utf8'))
        meta=dict(**asdict(self),ratio=m.ratio,coarse=base.dims,coarse_tau=base.tau,
                  patch=local.dims,origin_coarse=(x0,y0),coarse_signature=a._fingerprint,
                  interface_sha256=hashlib.sha256(b''.join(src)).hexdigest(),
                  sites_stored=a.n+b.n,updates_per_fine_step=a.n/2+b.n,
                  bound_D=[-self.xc,self.lx-self.xc,-self.ly/2,self.ly/2],
                  prolong_sites=m.prolong.sites,restrict_sites=m.restrict.sites)
        return m,local,meta
