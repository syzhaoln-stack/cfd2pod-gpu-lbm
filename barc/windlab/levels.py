"""Experimental block refinement for the aligned, two-dimensional 5:1 cylinder.

A coarse collision is followed by two substeps of each child. Both restriction
and interpolation use the existing RR3 post-collision convention. This implements
overlap coupling, NOT an exact conservative flux register. The only force owner
is the innermost level. Separate from the original restart/checkpoint paths.
"""
from dataclasses import dataclass,replace,asdict
import hashlib
from pathlib import Path
import numpy as np
from .barc import BARC,add_seed,Wall
from .rectangle import rectangle
from .engine import Flow,Options,host
from .compact import TemplatePair
from .nested import Pair

@dataclass(frozen=True)
class Block:
    nd:int
    x0:float
    x1:float
    half_y:float
    @property
    def center(self):return round(-self.x0*self.nd),round(self.half_y*self.nd)
    @property
    def shape(self):return round((self.x1-self.x0)*self.nd),2*self.center[1]
    def describe(self,case,i):
        nx,ny=self.shape;d=self.nd
        return dict(level=i,nd=d,x0=self.x0,x1=self.x1,half_y=self.half_y,nx=nx,ny=ny,
                    sites=nx*ny,dx=1/d,dt=case.ul/d,tau=.5+3*case.ul*d/case.Re,
                    min_clearance_D=min(-self.x0-2.5,self.x1-2.5,self.half_y-.5),
                    updates_per_leaf=nx*ny*d/case.nd)

DEFAULT=(Block(6,-25.5,44.5,10),Block(12,-6,14,4),Block(24,-4.,7.,2.),Block(48,-3.25,5.5,1.25))
def layout(count=4):
    if count not in (2,3,4):raise ValueError('Use 2, 3 or 4 levels')
    return DEFAULT[:count]

def reference(nd,vertex='closed',dtype='f4'):
    return BARC(nd=nd,Re=400,ul=.024,cs=0,lx=70,ly=20,xc=25.5,integrate=True,
                seed_amp=.002,model='rr3',sponge=0,outlet='nee-pressure',
                lateral='open-pressure',vertex=vertex,dtype=dtype)

@dataclass(frozen=True)
class View:
    case:BARC
    box:Block
    @property
    def center(self):return self.box.center
    @property
    def nd(self):return self.box.nd
    def __getattr__(self,key):return getattr(self.case,key)

def validate(boxes,c):
    if (not 2<=len(boxes)<=6 or c.cs or c.model!='rr3' or c.nz!=1 or c.beta or
        c.sponge or c.signal!='steady' or not c.integrate or c.nd!=boxes[-1].nd):
        raise ValueError('Only 2D steady-input RR3 without SGS, sponge or filter')
    if boxes[0]!=Block(boxes[0].nd,-c.xc,c.lx-c.xc,c.ly/2):raise ValueError('Outer box differs from domain')
    for i,b in enumerate(boxes):
        if not isinstance(b.nd,int) or b.nd<6 or b.nd%2:raise ValueError('Even resolution required')
        for k in (-b.x0,b.x1,b.half_y):
            if not float(k*b.nd).is_integer():raise ValueError('Block alignment')
        if min(-b.x0-2.5,b.x1-2.5,b.half_y-.5)*b.nd<16:raise ValueError('Transfer too close to solid')
        if i:
            p=boxes[i-1]
            m=[(b.x0-p.x0)*p.nd,(p.x1-b.x1)*p.nd,(p.half_y-b.half_y)*p.nd]
            if 2*p.nd!=b.nd or min(m)<9 or not all(float(k).is_integer() for k in m):
                raise ValueError('Require aligned 2:1 and non-intersecting transfer stencils')
    b=boxes[-1]
    if c.seed_amp and (b.x1<5 or b.half_y<1):raise ValueError('Entire compact seed must lie on leaf grid')

class Nested:
    def __init__(self,boxes,case=None,backend='cpu',threads=128,storage='templates',periodic_empty=False):
        c=self.case=case or reference(boxes[-1].nd)
        self.boxes=tuple(boxes);validate(self.boxes,c)
        if storage not in ('templates','dense'):raise ValueError('Unknown transfer storage')
        self.storage=storage;self.periodic_empty=periodic_empty
        self.flows=[];self.links=[]
        self.view=View(c,boxes[-1])
        for i,b in enumerate(boxes):
            if i==0 and not periodic_empty:
                f=replace(c,nd=b.nd,integrate=False).flow(backend,threads)
            else:
                g=rectangle(b.nd,*b.shape,*b.center,vertex=c.vertex,void=periodic_empty)
                opts=Options(9,model=c.model,dtype=c.dtype,integrate=(i==len(boxes)-1))
                f=Flow(g,.5+3*c.ul*b.nd/c.Re,nz=1,options=opts,backend=backend,
                       magic=c.magic,cs=c.cs,threads=threads)
            if i:
                p=boxes[i-1]
                x=round((b.x0-p.x0)*p.nd);y=round((p.half_y-b.half_y)*p.nd)
                factory=TemplatePair if storage=='templates' else Pair
                self.links.append(factory(self.flows[-1],f,x,y))
            self.flows.append(f)
        self.leaf=self.flows[-1];self.ratio=2**len(self.links)
        self.wall=None if periodic_empty else Wall(self.view,self.leaf)
        self.sync()
    def sync(self):
        for a in self.links[::-1]:a.restrict.apply(a.fine.a,a.fine.a,a.coarse.a)
        for a in self.links:a.prolong.apply(a.coarse.a,a.coarse.a,a.fine.a)
    def description(self):
        rows=[b.describe(self.case,i) for i,b in enumerate(self.boxes)]
        impl=hashlib.sha256()
        for k in ('levels.py','nested.py','compact.py','transfer.in','barc.py','engine.py'):
            impl.update(Path(__file__).with_name(k).read_bytes())
        for f in self.flows:impl.update(str(f._fingerprint).encode('ascii'))
        return dict(case=asdict(self.case),blocks=rows,storage=self.storage,backend=self.leaf.backend,
                    kernel_hash=impl.hexdigest(),ratio=self.ratio,sites=sum(a['sites'] for a in rows),
                    updates_per_leaf=sum(a['updates_per_leaf'] for a in rows),step_dt=self.case.dt,
                    finest_first_center=.5/self.case.nd,full_fine_sites=int(np.prod(self.case.dims)),
                    interface='overlap_without_reflux',interpolation_degree=3,
                    transfer=[dict(ratio=p.ratio,prolong=p.prolong.sites,restrict=p.restrict.sites,
                        rim=p.rim,overlap=p.overlap,feedback_width=p.feedback_width) for p in self.links])
    def _step(self,i,idx,cmd):
        f=self.flows[i];a=cmd[i][idx:idx+1]
        if i==len(self.links):
            if f.backend=='cpu':f._advance_cpu(a)
            else:f._advance_gpu(a)
            f.step+=1
            return
        f.advance(a)
        p=self.links[i]
        self._step(i+1,2*idx,cmd)
        p.prolong.apply(f.b,f.a,p.fine.a,.5)
        self._step(i+1,2*idx+1,cmd)
        p.sync()
    def advance(self,commands):
        x=np.ascontiguousarray(commands,dtype=self.leaf.dtype)
        if x.ndim!=2 or x.shape[1]!=2 or not len(x) or len(x)%self.ratio or not np.isfinite(x).all():
            raise ValueError('Need complete outer steps')
        cmd=[x]
        for _ in self.links:
            prev=cmd[0]
            a=prev[::2].copy();a[:,1]+=prev[1::2,1]
            cmd.insert(0,a)
        self.leaf.imp.fill(0)
        for j in range(len(cmd[0])):self._step(0,j,cmd)
        self.leaf.imp*=self.leaf.dtype(1./len(x))
        if any(f.step*(self.ratio>>i)!=self.leaf.step for i,f in enumerate(self.flows)):
            raise RuntimeError('Lost level synchronisation')
    def seed(self):
        if self.periodic_empty:raise ValueError('No obstacle')
        add_seed(self.leaf,self.view)
    def probe(self,x=9.5,y=0.):
        # Matched 2x2 cell mean, at common cell boundaries only.
        for i in reversed(range(len(self.flows))):
            b=self.boxes[i];f=self.flows[i]
            ix=(x-b.x0)*b.nd;iy=(y+b.half_y)*b.nd
            if min(ix,iy,f.nx-ix,f.ny-iy)<(10 if i else 2):continue
            if not float(ix).is_integer() or not float(iy).is_integer():raise ValueError('Off-grid probe')
            ix=int(ix);iy=int(iy)
            if f.geom['solid'][iy-1:iy+1,ix-1:ix+1].any():raise ValueError('Solid probe')
            v=f.fields(np.s_[:,iy-1:iy+1,ix-1:ix+1])[2]
            return float(host(v).mean(dtype='d'))/self.case.ul,i
        raise ValueError('No probe owner')
    def integral(self):
        """Volume integral of shifted density and momentum, unique composite ownership."""
        total=np.zeros(4)
        for i,f in enumerate(self.flows):
            b=self.boxes[i];m=np.asarray(f.geom['solid'])==0
            if i:
                h=self.links[i-1].overlap*2
                m[:h]=False;m[-h:]=False;m[:,:h]=False;m[:,-h:]=False
            if i<len(self.links):
                p=self.links[i];x,y=p.lo;x1,y1=p.hi;m[y:y1,x:x1]=False
            a=host(f.a)[:,0,m].sum(1,dtype='d')
            total+=np.r_[m.sum(),a.sum(),a@f.st.c[:,:2]]/b.nd**2
        return total
