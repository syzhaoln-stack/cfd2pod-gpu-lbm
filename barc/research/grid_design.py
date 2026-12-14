"""Discretisation-first plan. Enumerate discrete subcycling strides before any CFD run."""
from pathlib import Path
from dataclasses import replace
import math,json
from windlab.levels import Block,layout,reference,validate
from windlab.planner import Design

def select(n0=8,levels=3,Re=1000.,kappa=2.6,cf=.005):
    if n0<6 or n0%2 or levels not in (2,3,4):raise ValueError('Coarse D must be even and at least six')
    proto=layout(levels)
    boxes=tuple(replace(q,nd=n0*2**i) for i,q in enumerate(proto))
    final=boxes[-1].nd
    # Require the prescribed 0.1 force bin to contain exactly an integer number of coarse steps.
    lim=Design()
    low=Re*lim.tau_margin/(3*n0)
    high=lim.Ma_screen/(math.sqrt(3)*kappa)
    kmin=math.ceil(.1*n0/high)
    kmax=math.floor(.1*n0/low)
    choices=[.1*n0/k for k in range(kmin,kmax+1)]
    if not choices:
        return dict(D0=n0,Dwall=final,interval=[low,high],choices=[],status='no_speed_in_project_screen')
    ul=max(choices)
    c=replace(reference(final),Re=Re,ul=ul)
    validate(boxes,c)
    rows=[q.describe(c,i) for i,q in enumerate(boxes)]
    NT=round(300/c.dt)
    if NT!=3000*kmin*2**(levels-1):raise ArithmeticError('clock')
    layers=round((boxes[-1].half_y-.5)*final)
    d=dict(D0=n0,Dwall=final,interval=[low,high],choices=choices,nlevels=levels,Re=Re,status='candidate',
        decision='fastest clock satisfying both screening margins; no comparison with drag used',
        ul=ul,kappa_guess=kappa,Ma_est=math.sqrt(3)*kappa*ul,cf_assumed=cf,
        yplus_hint=.5/final*Re*math.sqrt(.5*cf),first_center=.5/final,top_cells_inside_return=layers-12,
        tau_outer=rows[0]['tau'],tau_leaf=rows[-1]['tau'],dt=c.dt,
        stride_outer=kmin,stride_leaf=kmin*2**(levels-1),steps=NT,blocks=rows,
        updates_G=NT*sum(v['updates_per_leaf'] for v in rows)*1.e-9,sites=sum(v['sites'] for v in rows),
        frequencies_in_220=.117*220,df=1./220)
    if d['top_cells_inside_return']<=0:raise ValueError('Overlap consumes wall layer')
    return d
def config():
    d=select()
    c=replace(reference(d['Dwall']),Re=d['Re'],ul=d['ul'])
    boxes=tuple(Block(a['nd'],a['x0'],a['x1'],a['half_y']) for a in d['blocks'])
    return boxes,c
def main():
    a=[select(n,l) for n in (6,8,10,12) for l in (2,3,4)]
    p=Path('evidence/re1000');p.mkdir(exist_ok=True,parents=True)
    (p/'grid_candidates.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    for d in a:
        print(d['D0'],d['Dwall'],d['status'],*[round(d[k],8) for k in ('ul','tau_outer','Ma_est','updates_G') if k in d])
if __name__=='__main__':main()
