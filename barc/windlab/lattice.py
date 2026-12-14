"""D2Q9 or D3Q19. Storage is (q,z,y,x); physical coordinates and velocities are x,y,z."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from . import shape

@dataclass(frozen=True)
class Stencil:
    q: int
    c: np.ndarray
    w: np.ndarray
    opp: np.ndarray
    mirror: np.ndarray
    planar: np.ndarray

@lru_cache(maxsize=2)
def lattice(q):
    if q not in (9,19):
        raise ValueError("Select 9 (planar) or 19 (3D)")
    c=[(*v,0) for v in shape.C.tolist()]
    if q==19:
        for z in (1,-1): c.extend((i,j,z) for i,j in shape.C[:5].tolist())
    opp=np.array([c.index((-x,-y,-z)) for x,y,z in c],np.int32)
    mir=np.array([c.index((x,-y,z)) for x,y,z in c],np.int32)
    planar=np.array([c.index((x,y,0)) for x,y,z in c],np.int32)
    c=np.asarray(c,dtype=np.int32)
    w=np.array([4/9,1/9,1/36] if q==9 else [1/3,1/18,1/36])[np.sum(c*c,axis=1)]
    for a in (c,w,opp,mir,planar): a.flags.writeable=False
    return Stencil(q,c,w,opp,mir,planar)

def eq(s,velocity,dr=0.,dtype='f',third=False):
    """Return f_eq-w, using broadcastable fields. Leading component order x,y,z."""
    u,v,w,d=np.broadcast_arrays(*velocity,dr)
    rho=1.+d
    vsq=u*u+v*v+w*w
    out=np.empty((s.q,)+u.shape,dtype=dtype)
    for i,(x,y,z) in enumerate(s.c):
        cu=x*u+y*v+z*w
        out[i]=s.w[i]*(d+rho*(3.*cu+4.5*cu*cu-1.5*vsq))
    if third:
        vel=[u,v,w]
        dim=2 if s.q==9 else 3
        for i,vec in enumerate(s.c):
            axes=np.flatnonzero(vec)
            if len(axes)==1:
                b=axes[0]
                out[i]-=.5*vec[b]*rho*vel[b]*sum(vel[a]**2 for a in range(dim) if a!=b)
            elif len(axes)==2:
                a,b=axes
                out[i]+=.25*rho*(vec[a]*vel[a]*vel[b]**2+vec[b]*vel[b]*vel[a]**2)
    return out

def fields(s,a,xp=np):
    d=a.sum(axis=0)
    vel=[]
    for col in s.c.T:
        if not np.any(col):
            vel.append(xp.zeros_like(d));continue
        x=None
        for k in np.flatnonzero(col==1):
            part=a[k]-a[s.opp[k]]
            x=part if x is None else x+part
        vel.append(x/(1+d))
    return d,*vel
