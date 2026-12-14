"""Dimensionless design and resource estimates for standard on-lattice LBM.
All limits except positivity and integer layout are screening criteria.
"""
from dataclasses import dataclass,asdict,replace
from math import ceil,sqrt,pi,sin,isfinite
from pathlib import Path
import csv,json
@dataclass(frozen=True)
class Design:
    nd:int=16
    Re:float=3000.
    ul:float=.035
    lz:float=0.
    lx:float=62.5
    ly:float=42.
    ratio:float=5.
    diameter_m:float=.025
    nu:float=1.50e-5
    speedup:float=2.6  # local U_max / U_ref, NOT solver speedup
    gust_max:float=1.
    Ma_screen:float=.10
    tau_margin:float=.0005
    st:float=.1274
    target_end:float=300.
    discard:float=80.
    beta:float=0.
    bytes_per_real:int=4
    sample_dt:float=.1
    MLUPS:float=0.
    vram_GiB:float=15.
    bandwidth_GBs:float=0.
    reattachment_D:float=3.955
    Cf_hint:float=.005
    def __post_init__(self):
        if not all(isfinite(v) for v in asdict(self).values()):raise ValueError('Finite inputs required')
        if (min(self.Re,self.ul,self.lx,self.ly,self.ratio,self.diameter_m,self.nu,self.Ma_screen,
                self.tau_margin,self.st,self.target_end,self.sample_dt,self.vram_GiB,self.Cf_hint)<=0
            or self.gust_max<1 or self.speedup<1 or self.nd<2 or not isinstance(self.nd,int)
            or min(self.discard,self.MLUPS,self.lz,self.bandwidth_GBs)<0 or self.discard>=self.target_end
            or self.bytes_per_real not in (4,8) or not 0<=self.beta<=1):raise ValueError('Invalid plan')
    def estimate(self):
        d=self.nd;dim=2 if self.lz==0 else 3
        q=9 if dim==2 else 19
        nx,ny,nz=ceil(self.lx*d),ceil(self.ly*d),max(1,ceil(self.lz*d))
        slab=nx*ny;n=slab*nz
        stop=round(self.target_end*d/self.ul)
        steps=stop*n
        ulmax=self.Ma_screen/(sqrt(3)*self.speedup*self.gust_max)
        ulmin=self.Re*self.tau_margin/(3*d)
        min_d=ceil(self.Re*self.tau_margin*self.speedup*self.gust_max/(sqrt(3)*self.Ma_screen))
        tau=.5+3*self.ul*d/self.Re
        Ma=sqrt(3)*self.ul*self.speedup*self.gust_max
        velocity=self.nu*self.Re/self.diameter_m
        dx=self.diameter_m/d
        dt=self.ul*dx/velocity
        # The wall area estimate is for a straight rectangle aligned with the lattice.
        nw=2*(round(d*self.ratio)+d)+4
        sr=self.bytes_per_real
        pop=2*q*n*sr
        state=pop+4*slab+9*nw*4+nw*nz*q*sr+(dim*sr*n if self.beta else 0)
        peak=state/.78  # headroom for reductions, runtime allocations and temporary arrays
        minimum=steps*(2*q*sr)
        et=self.sample_dt
        stride=max(1,round(et*d/self.ul))
        inlet_distance=self.lx*sqrt(3)*self.ul
        gap=abs(tau-.5)
        warnings=[]
        if Ma>self.Ma_screen:warnings.append('CHECK_LOCAL_MACH')
        if gap<self.tau_margin:warnings.append('CHECK_LOW_TAU')
        if ulmin>ulmax:warnings.append('NO_FEASIBLE_SPEED_AT_REQUESTED_MARGINS')
        if peak>self.vram_GiB*2**30:warnings.append('OVER_MEMORY_BUDGET')
        if n>2**31-1:warnings.append('EXCEEDS_THIS_SOLVER_INDEX_LIMIT')
        if dim==3 and nz<3:warnings.append('TOO_FEW_SPAN_PLANES')
        if 0<self.lz<5:warnings.append('SPAN_SHORTER_THAN_REFERENCE')
        if (self.target_end-self.discard)*self.st<30:warnings.append('SHORT_FOR_SPECTRUM')
        if self.ul*stride/d*self.st>1/20:warnings.append('COARSE_OUTPUT')
        if self.bytes_per_real==4 and gap<1.e-6:warnings.append('FP32_TAU_ROUNDING')
        if self.nd<6 or self.nd%2:warnings.append('NOT_ALIGNED_FOR_BARC')
        if self.ul>.1:warnings.append('ABOVE_SOLVER_INPUT_RANGE')
        if self.Re*sqrt(.5*self.Cf_hint)/d*.5>1:warnings.append('CHECK_NEAR_WALL')
        if n>2**31-1: warnings.append('DOMAIN_TILING_NOT_IMPLEMENTED')
        return dict(nd=d,dim=dim,q=q,nx=nx,ny=ny,nz=nz,span_D=(nz/d if dim==3 else 0.),
             cells=n,dx_D=1/d,dx_mm=1000*dx,U_m_s=velocity,dt_us=dt*1e6,Re_D=self.Re,
             Re_B=self.Re*self.ratio,ul=self.ul,Ma_free=sqrt(3)*self.ul,Ma_plan=Ma,
             tau=tau,tau_margin=gap,min_ul=ulmin,max_ul=ulmax,min_nd_at_margins=min_d,
             Re_D_max_at_margins=3*d*ulmax/self.tau_margin,
             first_sensor_D=.5/d,nominal_yp_half=self.Re*sqrt(.5*self.Cf_hint)/d*.5,
             acoustic_time_Lx_DU=inlet_distance,spacings_per_Shedding_wave=d/self.st,
             transverse_blockage_pct=100*d/ny,steps=stop,physical_time_s=stop*dt,
             output_stride=stride,output_dt_star=self.ul*stride/d,retained_cycles=(self.target_end-self.discard)*self.st,
             spectral_resolution=1/(self.target_end-self.discard),
             mean_bubble_sites=self.reattachment_D*d,populations_GiB=pop/2**30,state_GiB=state/2**30,
             min_budget_GiB=peak/2**30,updates_G=steps/1e9,minimum_traffic_TB=minimum/1e12,
             memory_bound_floor_s=minimum/(self.bandwidth_GBs*1e9) if self.bandwidth_GBs else None,
             elapsed_est_s=steps/(self.MLUPS*1e6) if self.MLUPS else None,flags=','.join(warnings))
def hierarchy(d,boxes,dim=2,lz=5,ul=.035,end=300,real_bytes=4):
    """Planning only. Boxes listed coarse to fine, overlapping levels fully allocated."""
    levels=len(boxes)
    if levels<1 or d%(2**(levels-1)) or dim not in (2,3) or min(ul,end,lz,d)<=0 or real_bytes not in (4,8):raise ValueError('Bad hierarchy')
    counts=[];updates=0
    for i,(w,h) in enumerate(boxes):
        di=d//(2**(levels-i-1))
        n=ceil(di*w)*ceil(di*h)*(ceil(di*lz) if dim==3 else 1)
        counts.append(n);updates+=n*ceil(end*di/ul)
    q=9 if dim==2 else 19
    whole=ceil(boxes[0][0]*d)*ceil(boxes[0][1]*d)*(ceil(lz*d) if dim==3 else 1)
    return dict(nd=d,dimension=dim,levels=levels,cells=counts,uniform=whole,updates_G=updates/1e9,
       pop_GiB=sum(counts)*2*q*real_bytes/2**30,uniform_pop_GiB=whole*2*q*real_bytes/2**30,
       update_ratio=whole*ceil(end*d/ul)/updates,cell_ratio=whole/sum(counts),estimated_only=True)
def interface_budget(nx,ny,nz,degree=3,rim=2,overlap=3,feedback_width=3,real_bytes=4):
    """Storage and logical gather volume of the default 2:1 perimeter transfer.
    Access counts omit cache hits, map indices/weights, halo writes and kernel launch costs.
    """
    if nx%2 or ny%2 or (nz!=1 and nz%2) or degree not in (1,3) or min(nx,ny,nz)<1:
        raise ValueError('Invalid nested lattice')
    if real_bytes not in (4,8) or rim<1 or feedback_width<2 or overlap<(rim+2)//2:
        raise ValueError('Overlap, feedback or precision')
    def inner(w,h,r):return max(0,w-2*r)*max(0,h-2*r)
    dim=2 if nz==1 else 3
    q=9 if dim==2 else 19
    fine=(nx*ny-inner(nx,ny,rim))*nz
    coarse=(inner(nx//2,ny//2,overlap)-inner(nx//2,ny//2,overlap+feedback_width))*max(1,nz//2)
    n_f=(degree+1)**dim
    n_c=2**dim
    map_bytes=(fine+coarse)*4+(fine*n_f+coarse*n_c)*(4+real_bytes)
    # Standard four-sided fine rim has all four lateral interpolation phases.
    # In z count distinct relative offsets, retaining the phase at periodic wraps.
    # Non-periodic x/y. The fine-to-coarse average always has one stencil.
    variants=4
    if nz>1:
        spans=set()
        for j in range(min(nz,16)):
            # The offset of the last sites depends on wrapping. Test at both ends.
            for z in (j,nz-1-j):
                first=(2*z-1)//4-(degree-1)//2
                net=tuple((first+k)%(nz//2)-first%(nz//2) for k in range(degree+1))
                spans.add((z%2,net))
        variants*=len(spans)
    template_bytes=(fine+coarse)*12+(variants*n_f+n_c)*(4+real_bytes)
    # Each coarse step uses the two-state predictor once and the one-state corrector once.
    loads=(3*fine*n_f+coarse*n_c)*q*real_bytes
    return dict(prolong_sites=fine,restrict_sites=coarse,prolong_stencil=n_f,restrict_stencil=n_c,
            map_GiB=map_bytes/2**30,template_GiB=template_bytes/2**30,prolong_patterns=variants,
            logical_population_reads_GiB_per_coarse_step=loads/2**30)
def write_all(target):
    a=Path(target);a.mkdir(exist_ok=True,parents=True)
    design=Design()
    items=[replace(design,nd=k,lz=l).estimate() for l in [0.,2.,5.] for k in [8,12,16,20,24,32,40,48,64,80,96,128,256]]
    with (a/'budget.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=items[0]);writer.writeheader();writer.writerows(items)
    rows=[]
    for dim in [2,3]:
        for d in [16,24,32,48,64,96]:
            for boxes in [[(62.5,42),(24,12)],[(62.5,42),(32,18),(17,8)],[(62.5,42),(32,18),(19,10),(12,6)]]:
                rows.append(dict(**hierarchy(d,boxes,dim),boxes=boxes))
    (a/'multilevel_costs.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path)
    for k,v in asdict(Design()).items():p.add_argument('--'+k.replace('_','-'),dest=k,type=type(v),default=v)
    conf=vars(p.parse_args());dest=conf.pop('export')
    if dest:write_all(dest)
    print(json.dumps(Design(**conf).estimate(),indent=2))
