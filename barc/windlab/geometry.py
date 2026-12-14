"""Circular and empty cross-sections for windlab."""
import numpy as np
from .shape import C, OPP

def empty(nx,ny):
    return dict(solid=np.zeros((ny,nx),np.uint8),index=np.full((ny,nx),-1,np.int32),
                cuts=np.empty((0,9),np.float32),meta={'n_solid':0,'n_wall':0,
                'n_links':0,'fallback':0,'fluid_to_fluid':0})

def circular(nd,nx,ny,cx,cy):
    """Cylinder through the span. nd and centre are in lattice spacings."""
    rad=nd*0.5
    if not (nd>=3 and rad+2<min(cx,cy,nx-cx,ny-cy)):
        raise ValueError("The cylinder needs a diameter >=3 and a 2-cell clear halo")
    g=empty(nx,ny)
    g.update(center=np.array((cx,cy),float),radius=rad)
    ly,lx=max(0,int(cy-rad)-3),max(0,int(cx-rad)-3)
    hy,hx=min(ny,int(cy+rad)+4),min(nx,int(cx+rad)+4)
    y,x=np.mgrid[ly:hy,lx:hx]
    p=np.stack([x+.5-cx,y+.5-cy],axis=-1)
    sq=(p*p).sum(axis=-1)
    tol=5e-13*rad*rad
    solid=sq<=rad*rad+tol
    g['solid'][ly:hy,lx:hx]=solid
    near=(~solid)&(sq<=(rad+np.sqrt(2))**2+tol)
    p=p[near]
    x,y=x[near],y[near]
    a=(C[1:]**2).sum(axis=1)
    b=p@C[1:].T
    c=(sq[near]-rad*rad)[:,None]
    disc=b*b-a*c
    t=(b-np.sqrt(np.maximum(disc,0)))/a
    cuts=np.zeros((len(p),9),float)
    cuts[:,1:]=np.where((disc>=-tol)&(t>0)&(t<=1+1e-11),np.minimum(1.,t),0.)
    keep=cuts.any(1)
    x,y,cuts=x[keep],y[keep],cuts[keep]
    g['index'][y,x]=np.arange(len(x))
    i,q=np.nonzero(cuts)
    away=g['solid'][y[i]+C[q,1],x[i]+C[q,0]]>0
    fallback=(away|(cuts[i,OPP[q]]>0))&(cuts[i,q]<.5)
    cuts[i[fallback],q[fallback]]=.5
    hits=g['solid'][y[i]-C[q,1],x[i]-C[q,0]]==0
    g.update(cuts=cuts.astype(np.float32))
    g['meta'].update(n_solid=int(solid.sum()),n_wall=len(x),n_links=len(i),
                     fluid_to_fluid=int(hits.sum()),fallback=int(fallback.sum()))
    return g

def nodes(g):
    """Coordinates indexed in the same order as g['cuts']."""
    iy,ix=np.nonzero(g['index']>=0)
    k=np.argsort(g['index'][iy,ix])
    return np.stack([ix[k],iy[k]],axis=1).astype(np.int32,copy=False)

def wall_rule(g,rule='bfl'):
    """Return geometry with BFL or halfway bounce-back. Intersection metadata retained."""
    if rule not in ('bfl','halfway'): raise ValueError(rule)
    if rule=='bfl':return g
    return dict(g,cuts=np.where(g['cuts']>0,.5,0).astype('f'),true_cuts=g['cuts'])

def cpu_runs(ids):
    """Compress runs of regular nodes. Negative length means use the boundary routine."""
    safe=(ids==-1)
    safe[[0,-1],:]=False
    safe[:,[0,-1]]=False
    j=np.nonzero(safe[:,1:]!=safe[:,:-1])
    nx=ids.shape[1]
    cuts=np.unique(np.r_[np.arange(0,ids.size+1,nx,dtype=np.int64),j[0]*nx+j[1]+1])
    left=cuts[:-1]
    return np.ascontiguousarray(np.stack([left,np.diff(cuts)*np.where(safe.ravel()[left],1,-1)],axis=1),np.int32)
