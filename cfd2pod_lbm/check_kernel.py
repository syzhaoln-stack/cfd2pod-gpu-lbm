"""GPU regression for cylinder wall links, TRT collision and the speed guard.

Run from the project root with python -m cfd2pod_lbm.check_kernel.
"""
import numpy as np

from .solver import CX19, CY19, CZ19, OPP19, Flow3D


def check_cylinder():
    d, u, re = 16, .05, 100
    f = Flow3D("cylinder", d, 1, 0, domain=(10, 6), center_x=3, re=re, u0=u,
               wall="bfl", smagorinsky_cs=0.)
    try:
        rng = np.random.default_rng(431)
        old = rng.uniform(-.001, .001, (19, f.ny, f.nx)).astype("f4")
        old[:, f.geom.mask] = 0.
        f.g_a[:, 0] = f.cp.asarray(old)
        f.step_ramp(0., 0.)
        new = f.g_b[:, 0].get()
        loads = np.zeros(3)
        c = np.stack((CX19, CY19, CZ19), axis=1)
        weights = np.array([1/3] + [1/18]*6 + [1/36]*12)
        tau = .5 + 3*u*d/re
        even, odd = 1/tau, 1/(.5 + (3/16)/(tau-.5))
        # Check one collision on every fluid cell in a box enclosing the surface.
        # Opposite-population decomposition and link formulas follow lbmpy.
        center = f.geom.center
        nshort = nlong = 0
        for y in range(int(center[1])-d//2-2, int(center[1])+d//2+2):
            for x in range(int(center[0])-d//2-2, int(center[0])+d//2+2):
                if f.geom.mask[y, x]:
                    continue
                pos = np.array([x+.5, y+.5]) - center
                g = np.empty(19)
                for q, (dx, dy, _) in enumerate(c):
                    if not f.geom.mask[y-dy, x-dx]:
                        g[q] = old[q, y-dy, x-dx]
                        continue
                    outward = -c[q, :2]
                    # Solve |pos + distance * outward| = radius, independently of the CUDA formula.
                    roots = np.roots([outward @ outward, 2*(pos @ outward), pos @ pos - (d/2)**2])
                    distance = min(t for t in roots if 0 < t <= 1)
                    incident = float(old[OPP19[q], y, x])
                    if distance < .5:
                        nshort += 1
                        g[q] = 2*distance*incident + (1-2*distance)*old[OPP19[q], y+dy, x+dx]
                    else:
                        nlong += 1
                        g[q] = (incident + (2*distance-1)*old[q, y, x])/(2*distance)
                    force = (incident + g[q])*outward
                    loads[:2] += force
                    loads[2] += (pos[1]*force[0] - pos[0]*force[1])/d
                rho = 1 + g.sum()
                vel = g @ c / rho
                cu = c @ vel
                eq = weights*((rho-1) + rho*(3*cu + 4.5*cu**2 - 1.5*(vel @ vel)))
                neq = g-eq
                ref = g - .5*(even*(neq+neq[OPP19]) + odd*(neq-neq[OPP19]))
                np.testing.assert_allclose(new[:, y, x], ref, atol=2e-8, rtol=2e-5)
        assert nshort > 0 and nlong > 0
        loads *= 2/(u*u*d)
        actual = np.array(f.sectional_loads(previous=True)).ravel()
        np.testing.assert_allclose(actual, loads, atol=1e-7, rtol=1e-6)
        print(f"Cylinder BFL: {nshort} short links, {nlong} long links, "
              f"maximum load coefficient error {np.max(np.abs(actual-loads)):.3g}")
    finally:
        f.close()


def check_guard():
    f = Flow3D(domain=(10, 6), center_x=3)
    try:
        f.step_ramp(0., 0.)
        np.testing.assert_equal(f.max_speed(), 0.)
        f.g_b[0, 0, 9, 19] = -1.25
        f.step_ramp(0., 0.)
        with np.testing.assert_raises(FloatingPointError):
            f.max_speed()
        print("Speed guard detected an interior negative density")
    finally:
        f.close()


if __name__ == "__main__":
    check_cylinder()
    check_guard()
