"""Independent discrete control volumes for an aligned 5:1 D2Q9 cylinder.

Use post-collision populations only, node coordinates and box dimensions to obtain
the force from transport across two closed contours and the change of stored
linear and angular momentum. No wall masks or link impulses enter that calculation.
A separate classification of the solver's link impulses explains their support.
Operate only on a restored copy of a converged or diagnostic CPU checkpoint.
"""
from pathlib import Path
import argparse,hashlib
import numpy as np
from windlab.barc import BARC
from windlab.geometry import nodes

def components(x,y,u,v):
    return np.column_stack((u,v,x*v-y*u))

class Contour:
    """Static, cell-centered control volume. Momentum leaving the solid is internal."""
    def __init__(self,c,f,margin):
        assert f.nz==1 and f.st.q==9 and not f.beta
        d=c.nd;xc,yc=c.center
        x1,y1=5*d//2+margin,d//2+margin
        assert min(xc-x1,yc-y1,f.nx-xc-x1,f.ny-yc-y1)>3
        j,i=np.mgrid[-y1-1:y1+1,-x1-1:x1+1].reshape(2,-1)
        r=(i+.5)/d;s=(j+.5)/d
        linear=(j+yc)*f.nx+(i+xc)
        inside=(abs(i+.5)<x1)&(abs(j+.5)<y1)
        fluid=inside&((abs(i+.5)>5*d/2)|(abs(j+.5)>d/2))
        assert fluid.sum()==4*x1*y1-5*d*d
        self.ii=linear[fluid]
        self.r=r[fluid];self.s=s[fluid]
        idx=[];coef=[];self.c=f.st.c[:,:2].astype(np.float64)
        for q,(u,v) in enumerate(f.st.c[:,:2]):
            if q==0:continue
            # Crossing sign counts both orientations. A corner step is counted once.
            arriving=(abs(i+u+.5)<x1)&(abs(j+v+.5)<y1)
            selected=arriving!=inside
            sign=np.where(arriving[selected],1.,-1.)
            idx.append(q*f.nx*f.ny+linear[selected])
            coef.append(components(r[selected],s[selected],u*sign,v*sign))
        self.idx=np.concatenate(idx);self.coef=np.ascontiguousarray(np.concatenate(coef).T)
        self.fac=2/(d*c.ul**2)
    def stored(self,a):
        m=self.c.T@a.reshape(9,-1)[:,self.ii].astype('d')
        return np.array([m[0].sum(),m[1].sum(),self.r@m[1]-self.s@m[0]])
    def inward(self,a):
        return self.coef@a.ravel()[self.idx]

class Links:
    names=('front','base','long','corner_in','corner_touch')
    def __init__(self,c,f):
        d=c.nd
        self.i,self.q=np.nonzero(f.geom['cuts'])
        np.testing.assert_allclose(f.geom['cuts'][self.i,self.q],.5,atol=0,rtol=0)
        xy=nodes(f.geom)[self.i]+.5-np.asarray(c.center)
        co=f.st.c[self.q,:2]
        x,y=xy.T;u,v=co.T
        self.mat=components(x/d,y/d,-u,-v)*(2/(d*c.ul**2))
        mid=xy-.5*co
        front=mid[:,0]==-2.5*d
        base=mid[:,0]==2.5*d
        long=np.abs(mid[:,1])==.5*d
        vertex=long&(front|base)
        dest=xy-co
        into=(np.abs(dest[:,0])<2.5*d)&(np.abs(dest[:,1])<.5*d)
        masks=np.array([front&~vertex,base&~vertex,long&~vertex,vertex&into,vertex&~into])
        assert (masks.sum(axis=0)==1).all() and masks[3].sum()==4
        assert masks[4].sum()==(8 if c.vertex=='closed' else 0)
        self.masks=masks.astype(float);self.counts=masks.sum(axis=1)
    def flux(self,f):
        w=f.imp[0,self.i,self.q].astype(float)
        return self.masks@(self.mat*w[:,None])
