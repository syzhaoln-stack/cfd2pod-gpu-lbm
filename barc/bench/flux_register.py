"""Prototype only: face flux matching on empty periodic, 2:1 lattices.
A method comparison, not the algorithm used in the BARC histories. No body, inlet,
source, integrated impulse, filtering or wall model allowed. CPU only.
"""
import numpy as np

def sites(point,shape):
    # Positions are (x,y,z), array offsets are ordered (z,y,x).
    x,y,z=np.moveaxis(np.asarray(point,dtype='i8'),-1,0)
    nz,ny,nx=shape
    return ((z%nz)*ny+(y%ny))*nx+(x%nx)

def geometry(pair):
    c=pair.coarse;f=pair.fine
    parts=[]
    for axis in (0,1):
        if axis==1 and pair.full_y:continue
        other=1-axis
        t,z=np.meshgrid(np.arange(pair.lo[other],pair.hi[other]),np.arange(c.nz))
        for outward,plane in [(-1,pair.lo[axis]),(1,pair.hi[axis])]:
            p=np.zeros((t.size,3),dtype='i8')
            p[:,axis]=plane;p[:,other]=t.ravel();p[:,2]=z.ravel()
            normal=np.zeros_like(p);normal[:,axis]=outward
            parts.append((p,normal))
    pos,normal=map(np.concatenate,zip(*parts))
    outer=pos+np.minimum(normal,0)
    addr=sites(outer,c.shape)
    if len(np.unique(addr))!=len(addr):raise ValueError('Extraneous face at corner')
    foot=2*(pos-[pair.x0,pair.y0,0])
    dim=3 if f.nz>1 else 2
    children=[]
    offset=np.abs(normal[:,[1,0,2]])
    for iz in range(2 if dim==3 else 1):
        for it in range(2):children.append(foot+it*offset+[0,0,iz])
    return addr,pos[None,:,:],np.stack(children),normal

class Faces:
    """Face-centred streaming fluxes from shifted populations before the pull.
    A diagonal flux is shared equally between the two axis-order paths. The net
    flux divergence of one kinetic component exactly recovers its translation.
    """
    def __init__(self,flow,pos,normals):
        vel=flow.st.c.astype('i8')
        if (np.abs(vel).sum(1)>2).any():raise ValueError('D2Q9 or D3Q19')
        dot=vel@normals.T
        # All integer positions, oriented face between plane - 1 and plane.
        forward=np.maximum(vel[:,None,:]*np.abs(normals),0)
        tangent=vel[:,None,:]*(1-np.abs(normals))
        origin=pos[:,None,:,:]-forward
        idx0=sites(origin,flow.shape)
        idx1=sites(origin-tangent,flow.shape)
        q,x=np.where(dot!=0)
        self.q=q;self.x=x;self.n=dot.shape
        self.sign=dot[q,x].astype('d')*.5/pos.shape[0]
        self.a=idx0[:,q,x];self.b=idx1[:,q,x]
    def flux(self,flow):
        a=flow.a.reshape(self.n[0],-1)
        z=np.zeros(self.n)
        z[self.q,self.x]=(a[self.q,self.a].sum(0,dtype='d')+a[self.q,self.b].sum(0,dtype='d'))*self.sign
        return z

class PeriodicCorrection:
    """Assemble the mismatch over one coarse interval, inject its moments into exterior cells.
    The static q-by-q projector leaves mass and first moments unchanged while discarding higher
    moments of the correction. No adjustment to later force or field statistics.
    """
    def __init__(self,pair,distribution='one'):
        self.pair=pair;c=pair.coarse;f=pair.fine
        if any(v.backend!='cpu' or v.o.integrate or v.o.source or v.o.force or v.o.sponge or
              v.o.x!='periodic' or v.o.y!='periodic' or v.o.z!='periodic' or v.beta or v.nw
              for v in (c,f)):raise ValueError('Periodic, empty, unforced pairs only')
        addr,x,y,n=geometry(pair)
        self.idx=addr
        self.distribution=distribution
        if distribution not in ('one','spread','normal','tangent'):raise ValueError('Unknown distribution')
        # The tangential three-point stencil reflects at the ends of each face.
        # Each face sum is invariant. Fully periodic tangents wrap around.
        self.neighbors=[]
        if distribution in ('tangent','spread'):
            left=[];right=[];lower=[];upper=[];start=0
            for axis in (0,1):
                if axis==1 and pair.full_y:continue
                length=pair.hi[1-axis]-pair.lo[1-axis]
                for side in (-1,1):
                    index=np.arange(start,start+length*c.nz).reshape(c.nz,length)
                    a=np.roll(index,1,1);b=np.roll(index,-1,1)
                    if not pair.full_y:a[:,0]=index[:,0];b[:,-1]=index[:,-1]
                    left.append(a.ravel());right.append(b.ravel())
                    lower.append(np.roll(index,1,0).ravel());upper.append(np.roll(index,-1,0).ravel())
                    start+=index.size
            assert start==len(addr)
            self.neighbors=[(np.concatenate(left),np.concatenate(right))]
            if c.nz>1:self.neighbors.append((np.concatenate(lower),np.concatenate(upper)))
        self.weights=(.25,.5,.25) if distribution in ('spread','normal') else (1.,)
        outer=x[0]+np.minimum(n,0)
        self.bands=[]
        for layer in range(len(self.weights)):
            at=outer+layer*n
            if np.any(at<0) or np.any(at>=np.array([c.nx,c.ny,c.nz])):
                raise ValueError('No room to distribute on coarse exterior')
            self.bands.append(sites(at,c.shape))
        if np.unique(np.concatenate(self.bands)).size!=len(self.weights)*len(addr):
            raise ValueError('Repeated recipient')
        self.fc=Faces(c,x,n);self.ff=Faces(f,y,n)
        m=c.st
        self.project=m.w[:,None]*(1.+3.*(m.c@m.c.T))
        self.z=np.zeros((1,2),dtype=c.dtype)
        self.last=None
    def step(self):
        p=self.pair;c=p.coarse;f=p.fine
        amount=self.ff.flux(f)*.5-self.fc.flux(c)
        c.advance(self.z);f.advance(self.z)
        p.prolong.apply(c.b,c.a,f.a,.5)
        amount+=.5*self.ff.flux(f)
        f.advance(self.z)
        residual=self.project@amount
        for l,r in self.neighbors:
            residual=.5*residual+.25*(residual[:,l]+residual[:,r])
        for at,weight in zip(self.bands,self.weights):
            c.a.reshape(c.o.q,-1)[:,at]+=(weight*residual).astype(c.dtype)
        self.last=residual
        p.sync()

def totals(comp,st):
    q=comp.sum(axis=(1,2,3),dtype='d')
    return np.r_[q.sum(),st.c.T@q]
