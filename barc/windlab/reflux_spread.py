"""Optional conservative smoothed register for a two-dimensional, static grid.

The mismatch is smoothed on each face (symmetric tangential triplet, reflected
endpoints), then distributed over three exterior parent-cell bands. This operation
does not filter the flow field or the recorded force. Prototype for CPU tests.
"""
from pathlib import Path
import hashlib
import numpy as np
from bench.flux_register import geometry,sites
from .reflux import Reflux,Register

class SpreadRegister(Register):
    def __init__(self,pair):
        super().__init__(pair)
        c=pair.coarse
        addr,x,_,normals=geometry(pair)
        outside=x[0]+np.minimum(normals,0)
        self.idx3=[]
        for j in range(3):
            pos=outside+j*normals
            if np.any(pos<0) or np.any(pos>=[c.nx,c.ny,c.nz]):raise ValueError('No room for correction')
            b=sites(pos,c.shape)
            if c.geom['solid'].reshape(-1)[b].any():raise ValueError('Recipient inside solid')
            self.idx3.append(b)
        if len(np.unique(self.idx3))!=len(addr)*3:raise ValueError('Multiple assignments')
        a=0;before=[];after=[]
        for axis in range(2):
            width=pair.hi[1-axis]-pair.lo[1-axis]
            for side in (-1,1):
                index=np.arange(a,a+width)
                before.extend(np.maximum(index-1,a))
                after.extend(np.minimum(index+1,a+width-1))
                a+=width
        self.left=np.asarray(before);self.right=np.asarray(after)
        if a!=len(addr):raise ValueError('Unknown face layout')
    def return_flux(self,parent,amount):
        v=self.project@amount
        v=.5*v+.25*(v[:,self.left]+v[:,self.right])
        self.peak=max(float(abs(v).max()),self.peak)
        p=parent.a.reshape(9,-1)
        for ix,w in zip(self.idx3,(.25,.5,.25)):
            p[:,ix]+=(v*w).astype(parent.dtype)

class Spread(Reflux):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.regs=[SpreadRegister(p) for p in self.links]
    def description(self):
        m=super().description()
        m.update(interface='three_band_face_moment_reflux_unforced_only',
                 spread_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return m
