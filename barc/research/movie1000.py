"""Force record reader shared by continuation drivers."""
from .re1000 import OUT
from pathlib import Path
import io,json
import numpy as np

def loads(p):
    z=(Path(p)/'force.csv').read_bytes().splitlines(keepends=True)
    if z and not z[-1].endswith(b'\n'):z.pop()
    a=np.atleast_1d(np.genfromtxt(io.BytesIO(b''.join(z)),delimiter=',',names=True))
    if len(a)<2 or not all(np.isfinite(a[k]).all() for k in a.dtype.names):raise ValueError('invalid loads')
    np.testing.assert_allclose(np.diff(a['t']),.1,rtol=0,atol=2.e-11)
    np.testing.assert_allclose(a['t']-a['t_me'],.05,rtol=0,atol=2.e-11)
    return a

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
