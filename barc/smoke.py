"""Minimal regenerated start, independent of archived solver states. CPU only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import numpy as np
from mesh.build import grid
from research.re1000 import run
from research.grid_design import config
from research.compare_reflux import make
from windlab.levels import layout, reference
from windlab.rectangle import rectangle


def main():
    for name, n in [('G1',102336),('G2',230256),('G3',518076),('G2wide',285696)]:
        x,y,fluid=grid(name)
        assert fluid.sum()==n and np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
        assert np.all(fluid == ((np.abs(.5*(x[:-1]+x[1:]))[None,:] > 2.5) |
                                (np.abs(.5*(y[:-1]+y[1:]))[:,None] > .5)))
    for count in (3,4):
        b=layout(count)[-1]
        nd=b.nd
        c=replace(reference(nd),Re=1000.)
        assert c.Re==1000 and c.cs==0 and c.model=='rr3'
        left,right=[rectangle(nd,*b.shape,*b.center,vertex=v) for v in ('closed','pass')]
        np.testing.assert_array_equal(left['solid'], right['solid'])
        assert left['meta']['n_links'] - right['meta']['n_links']==8
    assert config()[1].nd==32
    assert make(3,'wider')[1].ly==50
    # A 0.2 D/U start checks native compilation, coupling and clocking, not a force target.
    with TemporaryDirectory() as tmp:
        for n in (3,4):
            out=Path(tmp)/str(n)
            if run(out,n=n,end=.2,budget=120.)!='complete':
                raise RuntimeError('Short start did not finish')
            t=np.genfromtxt(out/'force.csv',names=True,delimiter=',')
            np.testing.assert_allclose(t['t_me'],[.05,.15],atol=1e-12,rtol=0)
            assert np.all(np.isfinite(t['CD']))
    print('Mesh, tangent links and short CPU runs verified.')


if __name__=='__main__':
    main()
