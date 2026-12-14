"""Sharp rectangular cylinder, B/D=5 for BARC. x,y are wind axes in lattice units."""
import numpy as np
from .geometry import empty
from .shape import C,OPP,_clip
def rectangle(nd,nx,ny,cx,cy,ratio=5.,angle=0.,vertex='closed',void=False):
    """Exact intersection of p - t c_i, t in (0,1]. 'pass' ignores tangent-only links."""
    if not np.isfinite([nd,ratio,cx,cy,angle]).all() or min(nd,nd*ratio)<3:raise ValueError('Resolution')
    if vertex not in ('closed','pass'):raise ValueError('Choose closed or pass')
    g=empty(nx,ny)
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    R=np.array([[c,-s],[s,c]])
    local=nd*np.array([[-ratio,-1],[ratio,-1],[ratio,1],[-ratio,1]])/2@R
    center=np.array([cx,cy])
    vert=local+center
    if vert.min()<4 or (np.array([nx,ny])-vert).min()<4:raise ValueError('Insufficient grid clearance')
    g.update(center=center,vertices=vert)
    g['meta'].update(nd=nd,ratio=ratio,angle=angle,vertex=vertex)
    if void:return g
    left,bottom=np.floor(vert.min(0)-2).astype(int)
    right,top=np.ceil(vert.max(0)+2).astype(int)
    y,x=np.mgrid[bottom:top,left:right]
    coord=np.stack([x+.5-cx,y+.5-cy],-1)
    axes=np.array([[0,-1],[1,0],[0,1],[-1,0]])@R
    dis=coord@axes.T-np.array([1,ratio,1,ratio])*nd*.5
    eps=64*np.finfo(float).eps*nd*ratio
    outside=dis.max(axis=2)
    inside=outside<=eps
    g['solid'][bottom:top,left:right]=inside
    leaf=(~inside)&(outside<=np.sqrt(2.)+eps)
    x,y,dis=x[leaf],y[leaf],dis[leaf]
    cuts=_clip(dis,axes,eps)
    if vertex=='pass':
        for q in range(1,9):
            hit=cuts[:,q]>0
            speed=axes@C[q]
            # Keep if the ray enters the solid. Treat a solid endpoint as blocked.
            crossing=(dis[hit]-(cuts[hit,q,None]+1.e-7)*speed).max(1)<0
            solid_end=g['solid'][y[hit]-C[q,1],x[hit]-C[q,0]]>0
            cuts[hit,q]*=(crossing|solid_end)
    keep=cuts.any(1)
    x,y,cuts=x[keep],y[keep],cuts[keep]
    g['index'][y,x]=np.arange(len(x))
    i,q=np.nonzero(cuts)
    dx,dy=C[q].T
    hits=g['solid'][y[i]-dy,x[i]-dx]==0
    behind=g['solid'][y[i]+dy,x[i]+dx]>0
    fallback=(behind|(cuts[i,OPP[q]]>0))&(cuts[i,q]<.5)
    cuts[i[fallback],q[fallback]]=.5
    g.update(cuts=cuts.astype(np.float32))
    g['meta'].update(n_solid=int(inside.sum()),n_wall=len(x),n_links=len(q),fallback=int(fallback.sum()),
                     fluid_to_fluid=int(hits.sum()),fraction_min=float(cuts[i,q].min()),
                     fraction_max=float(cuts[i,q].max()))
    return g
