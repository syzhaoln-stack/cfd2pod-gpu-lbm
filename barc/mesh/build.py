"""A conforming body-fitted family for the rectangular Re1000 cross-check.
Geometry, finite-volume face stencils and polynomial checks only, no Navier-Stokes solve.
All coordinates are in units of the structural thickness D.
"""
import json,hashlib
from pathlib import Path
import numpy as np
import csv
def write(name, rows):
    with (FVM/(name+'.csv')).open('w',newline='',encoding='utf-8') as fp:
        output=csv.DictWriter(fp,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
def savejson(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')

FVM=Path('runs/mesh')
SCALES={'G1':1.,'G2':1.5,'G3':2.25,'G2wide':1.5}
def sequence(label):
    k=SCALES[label]
    # (edge, base count, derivative ratio). Base counts divisible by four.
    # Exponential mapping is sampled at each level; it does not change shape.
    X=[(-25.5,-2.5,104,1/64),(-2.5,0.,88,3.),(0.,2.5,88,1/3),
       (2.5,9.5,200,4.),(9.5,44.5,88,20.)]
    Y=[(-10.,-.5,68,1/32),(-.5,.5,64,1.),(.5,10.,68,32.)]
    if label.endswith('wide'):
        # Matched interior points. Add outer strips only outside of original box.
        X+=[(44.5,52.5,8,.60)]
        Y=[(-25.,-10.,20,.5)]+Y+[(10.,25.,20,2.)]
    def scale(z):return [(a,b,round(n*k),r) for a,b,n,r in z]
    return scale(X),scale(Y)
def coords(segs):
    pts=[]
    for a,b,n,r in segs:
        u=np.arange(n)/n
        pts.extend(a+(b-a)*(u if r==1 else np.expm1(u*np.log(r))/(r-1)))
    x=np.array(pts+[segs[-1][1]])
    assert np.diff(x).min()>0
    return x
def grid(label):
    sx,sy=sequence(label);x=coords(sx);y=coords(sy)
    u=.5*(x[1:]+x[:-1]);v=.5*(y[1:]+y[:-1])
    m=(np.abs(u[None,:])>2.5)|(np.abs(v[:,None])>.5)
    return x,y,m
def cells(x,y,m):
    # Unit span; masked cells never receive an index.
    dx=np.diff(x);dy=np.diff(y)
    n=int(m.sum());idx=np.full(m.shape,-1,'i4')
    idx[m]=np.arange(n,dtype='i4')
    c0,c1=np.nonzero(m)
    return idx,((x[1:]+x[:-1])*.5)[c1],((y[1:]+y[:-1])*.5)[c0],dx[c1]*dy[c0]
def faces(x,y,idx):
    """Emit each face once. Owner-positive normal for interior, outward at boundary."""
    for ax in (0,1):
        loc=idx if ax==0 else idx.T
        near,far=(x,y) if ax==0 else (y,x)
        w=np.pad(loc,((0,0),(1,1)),constant_values=-1)
        A=w[:,:-1];B=w[:,1:]
        ii,jj=np.nonzero((A>=0)|(B>=0))
        l=A[ii,jj];r=B[ii,jj]
        sign=np.where(l>=0,1.,-1.)
        own=np.where(l>=0,l,r);nbr=np.where(l>=0,r,l)
        fc=near[jj];tc=.5*(far[ii]+far[ii+1]);area=far[ii+1]-far[ii]
        exterior=(jj==0)|(jj==loc.shape[1])
        wall=(nbr<0)&~exterior
        yield ax,own,nbr,sign,fc,tc,area,wall
def operators(x,y,m):
    idx,xc,yc,vol=cells(x,y,m);N=len(xc)
    vel=xc-.5*yc
    div=np.zeros(N);const=np.zeros(N);lap=np.zeros(N);dots=np.zeros(N)
    wd=np.zeros(3);we=np.zeros(3);nf=0;nw=0;nb=0;cond=1.e100;adj=1.;orth=0.;plen=0.;pos=0.
    def scatter(t,a,b,q,internal):
        t+=np.bincount(a,weights=q,minlength=N)
        t-=np.bincount(b[internal],weights=q[internal],minlength=N)
    for axis,a,b,n,f,t,A,w in faces(x,y,idx):
        use=b>=0;bd=~use
        nf+=len(a);nw+=int(w.sum());nb+=int(bd.sum())
        C,T=(xc,yc) if axis==0 else (yc,xc)
        da=n*(f-C[a]);db=np.where(use,n*(C[b]-f),0.)
        assert da.min()>0 and db[use].min()>0 and A.min()>0
        G=A/(da+db);cond=min(cond,float(G.min()))
        orth=max(orth,float(abs(T[a[use]]-T[b[use]]).max()))
        rat=db[use]/da[use];adj=max(adj,float(max(rat.max(),1/rat.min())))
        # Manufactured face fields, uniform vector (1,-0.25) and (x,y).
        scatter(div,a,b,n*f*A,use)
        scatter(const,a,b,n*A*(1 if axis==0 else -.25),use)
        # Linear scalar phi=x-0.5y, Neumann flux on its true boundaries.
        jump=np.where(use,vel[b]-vel[a],n*da*(1. if axis==0 else -.5))
        scatter(lap,a,b,G*jump,use)
        # Symmetric positive semidefinite graph Laplacian, no pressure anchor.
        diff=np.where(use,vel[a]-vel[b],0.)
        scatter(dots,a,b,G*diff,use);pos+=np.dot(G,diff*diff)
        if axis==0:xf,yf=f[w],t[w]
        else:xf,yf=t[w],f[w]
        wn=n[w]*A[w]
        coef=np.zeros((3,len(wn)));coef[axis]=wn
        coef[2]=wn*(-yf if axis==0 else xf)
        wd+=coef@np.ones(len(wn));we+=coef@(2.+.3*xf-.7*yf)
        plen+=A[w].sum()
    np.testing.assert_allclose(plen,12.,rtol=0,atol=5.e-12)
    np.testing.assert_allclose(wd,[0,0,0],atol=3.e-12)
    np.testing.assert_allclose(we,[-1.5,3.5,0],atol=3.e-12)
    assert 2*nf-nb==4*N and orth==0 and cond>0 and pos>0
    residual=float(abs(np.dot(vel,dots)-pos)/pos)
    d1=float(abs(const/vol).max());d2=float(abs(div/vol-2.).max());d3=float(abs(lap/vol).max())
    assert max(d1,d2)<1.e-9 and d3<1.e-8 and residual<1.e-11
    return dict(faces=nf,interior=nf-nb,boundary=nb,wall_faces=nw,wall_length=float(plen),
        max_nonorth_deg=0. if orth==0 else None,min_conductance=cond,max_adjacent_ratio=adj,
        div_constant=d1,div_linear_error=d2,lap_linear=d3,energy_identity_relative=residual,
        uniform_p_net=float(abs(wd).max()),linear_p_net_error=float(abs(we-[-1.5,3.5,0]).max()))
def header(name):
    return '// WindLab | Re_D 1000 | geometric FVM preflight only\nFoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object '+name+';\n}\n\n'
def foam(label,x,y,mask):
    sx,sy=sequence(label);xr=[t[0] for t in sx]+[sx[-1][1]];yr=[t[0] for t in sy]+[sy[-1][1]]
    a=len(xr);b=len(yr);t=a*b
    pts=[(u,v,z) for z in (-.05,.05) for v in yr for u in xr]
    face=[(0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2),(0,3,2,1),(4,5,6,7)]
    normal=[(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
    patches={k:[] for k in ('inlet','outlet','lower','upper','cylinder','frontAndBack')}
    def active(i,j):return 0<=i<a-1 and 0<=j<b-1 and (abs((xr[i]+xr[i+1])*.5)>2.5 or abs((yr[j]+yr[j+1])*.5)>.5)
    def string(u):return '('+' '.join(str(v) for v in u)+')'
    def grade(n,r):return r**((n-1)/n)
    def check(edge,n,R):
        xx=coords([edge]);d=np.power(R,np.arange(n)/(n-1))
        np.testing.assert_allclose(np.diff(xx),d*(edge[1]-edge[0])/np.sum(d),rtol=5.e-12,atol=5.e-14)
    n=0;blocks=[];allfaces={}
    for j,yy in enumerate(sy):
        for i,xx in enumerate(sx):
            if not active(i,j):continue
            h=j*a+i;ids=np.array([h,h+1,h+a+1,h+a,h+t,h+t+1,h+t+a+1,h+t+a])
            ns=[xx[2],yy[2],1];rs=[grade(*xx[2:]),grade(*yy[2:]),1]
            check(xx,ns[0],rs[0]);check(yy,ns[1],rs[1])
            n+=ns[0]*ns[1]
            blocks.append('    hex '+string(ids)+' '+string(ns)+' simpleGrading '+string(rs))
            for k,z in enumerate(face):
                v=ids[list(z)];pts4=np.asarray(pts)[v]
                S=np.cross(pts4[1]-pts4[0],pts4[-1]-pts4[0])
                assert np.allclose(S/np.linalg.norm(S),normal[k])
                ab=tuple(sorted(v));allfaces.setdefault(ab,[]).append(S)
                di,dj,_=normal[k]
                if k>=4:name='frontAndBack'
                elif active(i+di,j+dj):continue
                elif 0<=i+di<a-1 and 0<=j+dj<b-1:name='cylinder'
                else:name=['inlet','outlet','lower','upper'][k]
                patches[name].append('            '+string(v))
    for r in allfaces.values():
        if len(r)==2:assert np.allclose(r[0],-r[1])
        else:assert len(r)==1
    assert n==mask.sum()
    lines=[header('blockMeshDict'),'convertToMeters 1;','','vertices','(']+['    '+string(u) for u in pts]+[');','','blocks','(']+blocks+[');','','edges ();','boundary','(']
    for name,arr in patches.items():
        kind='wall' if name=='cylinder' else 'empty' if name=='frontAndBack' else 'patch'
        lines+=['    '+name,'    {','        type '+kind+';','        faces','        (']+arr+['        );','    }']
    lines+=[');','mergePatchPairs ();','']
    base=FVM/label/'system';base.mkdir(parents=True,exist_ok=True)
    f=base/'blockMeshDict';f.write_text('\n'.join(lines),encoding='ascii',newline='\n')
    (base/'controlDict').write_text(header('controlDict')+'application blockMesh;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 1;\nwriteFormat ascii;\nwritePrecision 14;\nrunTimeModifiable false;\n',encoding='ascii',newline='\n')
    (base.parent/'constant').mkdir(exist_ok=True)
    (base.parent/'constant'/'README.txt').write_text('Geometry only. No transport model, boundary values or physical simulation supplied.\n',encoding='ascii')
    return len(blocks),hashlib.sha256(f.read_bytes()).hexdigest()

def metrics(label):
    x,y,m=grid(label)
    _,xc,yc,V=cells(x,y,m)
    a=np.diff(x);b=np.diff(y)
    I=np.searchsorted(x,-2.5);J=np.searchsorted(x,2.5);K=np.searchsorted(y,.5)
    at=np.searchsorted(x,9.5)
    np.testing.assert_allclose([x[I],x[J],y[K],x[at]],[-2.5,2.5,.5,9.5],rtol=0,atol=1.e-13)
    np.testing.assert_allclose(V.sum(),np.ptp(x)*np.ptp(y)-5,rtol=0,atol=1.e-10)
    aspect=(a[None,:]/b[:,None])[m];aspect=np.maximum(aspect,1/aspect)
    zone=(np.abs(xc)<3.)&(np.abs(yc)<1.)
    row=dict(label=label,scale=SCALES[label],lx=np.ptp(x),ly=np.ptp(y),nx=len(a),ny=len(b),cells=int(m.sum()),area=V.sum(),
        first_y=b[K],center_y=.5*b[K],LE_normal=a[I-1],TE_normal=a[J],LE_tangent=a[I],mid_tangent=a[np.searchsorted(x,0.)],
        dx_near_probe=a[at-1],dy_probe=b[np.searchsorted(y,0.)],n_inside_halfD=int(np.sum((y[K+1:]-.5)<=.5+1.e-12)),
        aspect_max=aspect.max(),aspect_p95=np.percentile(aspect,95),aspect_near_max=aspect[zone].max(),**operators(x,y,m))
    row['blocks'],row['foam_sha256']=foam(label,x,y,m)
    np.savez_compressed(FVM/label/'axes.npz',x=x,y=y,fluid=m)
    print(label,'cells',row['cells'],'wall',row['first_y'],'growth',row['max_adjacent_ratio'],'lap',row['lap_linear'],flush=True)
    return row
def main():
    rows=[metrics(l) for l in SCALES]
    for i in (1,2):
        assert rows[i]['cells']/rows[i-1]['cells']==2.25
    for q,z in zip(grid('G2')[:2],grid('G2wide')[:2]):
        np.testing.assert_array_equal(z[(z>=q[0])&(z<=q[-1])],q)
    write('fvm_grid',rows)
    savejson(FVM/'grid.json',dict(description='No OpenFOAM or CFD results. Geometry and algebraic tests per unit span only.',probe=[9.5,0.],
            physical_stamp='BARC D=1 Re_D=1000, alpha=0',rows=rows))
if __name__=='__main__':main()
