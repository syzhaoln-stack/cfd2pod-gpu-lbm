"""CPU-only research branch for checking multilevel balance, not production.

The parent prediction is the original post-collision step. At each coarse
interval compare kinetic flux through the four interfaces with the sum over
the two child intervals. Return the mismatch of mass and momentum to the
exterior parent cells. Same geometric ownership as Nested.integral().
The forced ramp runs unmodified, so source impulses are never double-counted.
"""
from pathlib import Path
import hashlib
import numpy as np
from .levels import Nested
from bench.flux_register import geometry,Faces

class Register:
    def __init__(self,pair):
        a=pair.coarse;b=pair.fine
        if a.backend!='cpu' or b.backend!='cpu' or a.o.q!=9 or a.nz!=1:raise ValueError('CPU D2Q9 only')
        addr,x,y,n=geometry(pair)
        self.idx=addr
        if a.geom['solid'].reshape(-1)[addr].any():raise ValueError('Interface touches wall')
        self.fc=Faces(a,x,n);self.ff=Faces(b,y,n)
        for flow,faces in ((a,self.fc),(b,self.ff)):
            m=flow.geom['solid'].reshape(-1)
            if m[faces.a].any() or m[faces.b].any():raise ValueError('Solid in the transfer stencil')
        self.project=a.st.w[:,None]*(1.+3.*(a.st.c@a.st.c.T))
        self.peak=0.
    def return_flux(self,parent,amount):
        r=self.project@amount
        self.peak=max(float(abs(r).max()),self.peak)
        parent.a.reshape(9,-1)[:,self.idx]+=r.astype(parent.dtype)

class Reflux(Nested):
    """Synchronized hierarchy, correction only for unforced advances."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.regs=[Register(p) for p in self.links]
        self.correct=False
    def description(self):
        d=super().description()
        from bench import flux_register
        code=Path(__file__).read_bytes()+Path(flux_register.__file__).read_bytes()
        d.update(interface='single_cell_face_moment_reflux_unforced_only',
                 reflux_hash=hashlib.sha256(code).hexdigest())
        return d
    def advance(self,commands):
        self.correct=not np.any(np.asarray(commands)[:,1])
        return super().advance(commands)
    def _step(self,i,idx,cmd):
        if i==len(self.links) or not self.correct:return super()._step(i,idx,cmd)
        p=self.links[i];r=self.regs[i]
        a,b=p.coarse,p.fine
        amount=.5*r.ff.flux(b)-r.fc.flux(a)
        a.advance(cmd[i][idx:idx+1])
        self._step(i+1,2*idx,cmd)
        p.prolong.apply(a.b,a.a,b.a,.5)
        amount+=.5*r.ff.flux(b)
        self._step(i+1,2*idx+1,cmd)
        r.return_flux(a,amount)
        p.sync()
