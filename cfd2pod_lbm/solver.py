"""Single-layer D3Q19 GPU cylinder solver, extracted from the CFD2POD research solver."""
import numpy as np

from .geometry import cylinder
from .cuda_runtime import load_cupy

# D3Q19 lattice directions (q = 0..18)
CX19 = np.array([0, 1,-1, 0, 0, 0, 0,  1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0], dtype=np.int32)
CY19 = np.array([0, 0, 0, 1,-1, 0, 0,  1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1], dtype=np.int32)
CZ19 = np.array([0, 0, 0, 0, 0, 1,-1,  0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1], dtype=np.int32)
OPP19 = np.array([0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15], dtype=np.int32)

_CUDA_D3Q19_SRC = r"""
__device__ __forceinline__ void record_peak(float* peak, long long idx, float rho, float speed2) {
    // One writer per lattice site. Preserve failures between output samples.
    float value = (!isfinite(rho) || rho <= 0.f || !isfinite(speed2))
        ? __int_as_float(0x7f800000) : speed2;
    if (value > peak[idx]) peak[idx] = value;
}

extern "C" __global__ void advance_d3q19(
    const float* __restrict__ old_g,
    float* __restrict__ out_g,
    const unsigned char* __restrict__ mask2d,
    float* __restrict__ peak,
    float speed, float accel) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long NXY = (long long)NX * (long long)NY;
    const long long N = NXY * (long long)NZ;
    if (idx >= N) return;

    const int z = (int)(idx / NXY);
    const int rem = (int)(idx - (long long)z * NXY);
    const int y = rem / NX;
    const int x = rem - y * NX;
    if (mask2d[rem]) return;

    const int cx[19]  = {0, 1,-1, 0, 0, 0, 0,  1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
    const int cy[19]  = {0, 0, 0, 1,-1, 0, 0,  1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
    const int cz[19]  = {0, 0, 0, 0, 0, 1,-1,  0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
    const int opp[19] = {0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14,13,12,11,18,17,16,15};
    const int mir[19] = {0, 1, 2, 4, 3, 5, 6,  9,10, 7, 8, 11,12,13,14,16,15,18,17};
    const float w[19] = {
        1.f/3.f,
        1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f,
        1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f,
        1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f,
        1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f
    };

    float g[19];
    const int tx = (x == NX - 1) ? (NX - 2) : x;
    #pragma unroll
    for (int q = 0; q < 19; q++) {
        int sx = tx - cx[q];
        if (sx < 0) sx = 0;
        if (sx >= NX) sx = NX - 1;
        int sy = y - cy[q];
        int slip = (sy < 0 || sy >= NY);
        if (sy < 0) sy = 0;
        if (sy >= NY) sy = NY - 1;
        int sz = z - cz[q];
        if (sz < 0) sz += NZ;
        if (sz >= NZ) sz -= NZ;
        int srem = sy * NX + sx;
        if (mask2d[srem]) {
            // Distance to the circular wall as a fraction of the fluid-to-solid link.
            float X = tx + .5f - BFL_X, Y = y + .5f - BFL_Y;
            float dot = X*cx[q] + Y*cy[q], norm = cx[q]*cx[q] + cy[q]*cy[q];
            float l = (dot - sqrtf(fmaxf(0.f, dot*dot - norm*(X*X + Y*Y - .25f*BFL_DIAM*BFL_DIAM)))) / norm;
            float go = old_g[opp[q]*N + idx];
            if (l < .5f) {
                g[q] = 2*l*go + (1-2*l)*old_g[opp[q]*N + idx + cy[q]*NX + cx[q]];
            } else {
                g[q] = (go + (2*l-1)*old_g[q*N + idx]) / (2*l);
            }
        } else {
            int dq = slip ? mir[q] : q;
            g[q] = old_g[(long long)dq * N + (long long)sz * NXY + (long long)srem];
        }
    }

    // Inlet equilibrium-corrected velocity boundary at x = 0
    if (x == 0) {
        float raw = speed - 0.5f * accel;
        #pragma unroll
        for (int q = 0; q < 19; q++) {
            if (cx[q] > 0) {
                float cu = (float)cx[q] * raw;
                g[q] = w[q] * (3.f * cu + 4.5f * cu * cu - 1.5f * raw * raw);
            }
        }
    }

    float d = 0.f;
    #pragma unroll
    for (int q = 0; q < 19; q++) d += g[q];
    float rho = 1.f + d;
    float ux = (g[1]-g[2]+g[7]-g[8]+g[9]-g[10]+g[11]-g[12]+g[13]-g[14]) / rho + 0.5f * accel;
    float uy = (g[3]-g[4]+g[7]+g[8]-g[9]-g[10]+g[15]-g[16]+g[17]-g[18]) / rho;
    float uz = (g[5]-g[6]+g[11]+g[12]-g[13]-g[14]+g[15]+g[16]-g[17]-g[18]) / rho;
    float uu = ux * ux + uy * uy + uz * uz;
    record_peak(peak, idx, rho, uu);

    float eq[19], src[19];
    #pragma unroll
    for (int q = 0; q < 19; q++) {
        float cu = cx[q] * ux + cy[q] * uy + cz[q] * uz;
        eq[q] = w[q] * (d + rho * (3.f * cu + 4.5f * cu * cu - 1.5f * uu));
        src[q] = w[q] * rho * accel * (3.f * (cx[q] - ux) + 9.f * cu * cx[q]);
    }

    // Graded inlet and outlet damping, measured as fractions of the domain length.
    float out_ramp = fmaxf(0.f, (x + 0.5f - 0.875f * NX) / (0.125f * NX));
    float in_ramp  = fmaxf(0.f, (0.04f * NX - (x + 0.5f)) / (0.04f * NX));
    float sponge = fmaxf(0.035f * out_ramp * out_ramp, 0.04f * in_ramp * in_ramp);

    float tau_eff = 1.f / EVEN;
    if (in_ramp > 0.f) {
        tau_eff = fmaxf(tau_eff, 0.5f + 0.08f * in_ramp * in_ramp);
    }
    float even_eff = 1.f / tau_eff;
    float odd_eff  = 1.f / (0.5f + 0.1875f / fmaxf(tau_eff - 0.5f, 1e-5f));
    #pragma unroll
    for (int q = 0; q < 19; q++) {
        int b = opp[q];
        float a0 = g[q] - eq[q], b0 = g[b] - eq[b];
        float post = g[q] - 0.5f * (even_eff * (a0 + b0) + odd_eff * (a0 - b0))
            + 0.5f * ((1.f - 0.5f * even_eff) * (src[q] + src[b])
                    + (1.f - 0.5f * odd_eff)  * (src[q] - src[b]));
        float cu = cx[q] * speed;
        float base = w[q] * (3.f * cu + 4.5f * cu * cu - 1.5f * speed * speed
                    + 0.5f * accel * (3.f * (cx[q] - speed) + 9.f * cu * cx[q]));
        out_g[(long long)q * N + idx] = post + sponge * (base - post);
    }
}
"""


class Flow3D:
    """Planar cylinder on the research solver's single-span-layer D3Q19 lattice."""

    def __init__(self, kind="cylinder", chord=16, nz=1, alpha_deg=0., *,
                 domain=(40, 30), center_x=10., re=100., u0=.05,
                 smagorinsky_cs=0., wall="bfl"):
        cp = load_cupy()

        if (kind, nz, alpha_deg, smagorinsky_cs, wall) != ("cylinder", 1, 0., 0., "bfl"):
            raise ValueError("This benchmark uses a stationary single-layer laminar BFL cylinder")
        if not (np.isfinite(re) and re > 0 and np.isfinite(u0) and u0 > 0):
            raise ValueError("Re and lattice velocity must be finite and positive")
        self.cp = cp
        self.geom = cylinder(chord, domain, center_x)
        self.ny, self.nx = self.geom.mask.shape
        self.nz = 1
        self.u0 = float(u0)
        self.tau = .5 + 3.0 * self.u0 * chord / re
        even = 1.0 / self.tau
        self.g_a = cp.zeros((19, 1, self.ny, self.nx), dtype=cp.float32)
        self.g_b = cp.zeros_like(self.g_a)
        self.mask2d_gpu = cp.asarray(self.geom.mask.astype(np.uint8).ravel())
        site_count = self.ny * self.nx
        self.peak_gpu = cp.zeros(site_count, dtype=cp.float32)

        options = (f"-DNX={self.nx}", f"-DNY={self.ny}", "-DNZ=1",
                   f"-DEVEN={even:.12e}f", f"-DBFL_DIAM={chord}",
                   f"-DBFL_X={self.geom.center[0]:.12e}f",
                   f"-DBFL_Y={self.geom.center[1]:.12e}f")
        self.kernel = cp.RawKernel(_CUDA_D3Q19_SRC, "advance_d3q19", options=options)
        self.block = 256
        self.grid = (site_count + self.block - 1) // self.block
        self.index = 0
        self.time = 0

        # Enumerate fluid-to-solid links, including the xz and yz directions.
        wall_offsets, wall_directions = [], []
        bfl_sources, bfl_weights = [], []
        for q, (a, b) in enumerate(zip(CX19, CY19)):
            if a == 0 and b == 0:
                continue
            adjacent_solid = np.roll(self.geom.mask, (-b, -a), axis=(0, 1))
            y, x = np.nonzero(~self.geom.mask & adjacent_solid)
            X = x + .5 - self.geom.center[0]
            Y = y + .5 - self.geom.center[1]
            dot = -(X*a + Y*b)
            norm = a*a + b*b
            fraction = (dot - np.sqrt(dot**2 - norm*(X**2 + Y**2 - .25*chord**2))) / norm
            if not ((fraction > 0) & (fraction <= 1+1e-10)).all() or self.geom.mask[y-b, x-a].any():
                raise ValueError("Invalid circle intersection or interpolation stencil")
            rx = (X + fraction*a).astype("f4").astype("f8")
            ry = (Y + fraction*b).astype("f4").astype("f8")
            pos = y.astype(np.int64)*self.nx + x
            wall_offsets.append(q*site_count + pos)
            moment = ry*a - rx*b
            wall_directions.append(np.column_stack((np.full(len(x), a), np.full(len(x), b), moment)))
            bfl_sources.append(np.where(fraction < .5, q*site_count + pos - b*self.nx - a,
                                        int(OPP19[q])*site_count + pos))
            bfl_weights.append(np.where(fraction < .5, 2*fraction, 1/(2*fraction)))
        directions = np.concatenate(wall_directions)
        directions[:, 2] /= chord
        directions *= 2 / (self.u0**2 * chord)
        self.bfl_force = (cp.asarray(np.concatenate(wall_offsets)),
                          cp.asarray(np.concatenate(bfl_sources)),
                          cp.asarray(np.concatenate(bfl_weights)), cp.asarray(directions))

    def step_ramp(self, ramp_u, ramp_a):
        src, dst = (self.g_a, self.g_b) if self.index == 0 else (self.g_b, self.g_a)
        self.kernel((self.grid,), (self.block,), (src, dst, self.mask2d_gpu, self.peak_gpu,
                                                np.float32(ramp_u), np.float32(ramp_a)))
        self.index ^= 1
        self.time += 1

    def sectional_loads(self, *, previous=False):
        """Return CD, CL and clockwise CM from the interpolated wall momentum exchange."""
        if previous and self.time < 1:
            raise ValueError("No previous time step")
        flat = (self.g_a if self.index == int(previous) else self.g_b).ravel()
        ids, other, w, directions = self.bfl_force
        exchange = (1+w)*flat[ids] + (1-w)*flat[other]
        return tuple(((exchange[:, None]*directions).sum(0).get())[:, None])

    def sampled_loads(self):
        """Return the two-step mean at n-1/2 and the raw current value, each shape (1,3)."""
        if self.time < 2:
            raise ValueError("Need two completed time steps")
        now = np.stack(self.sectional_loads(), axis=1)
        prev = np.stack(self.sectional_loads(previous=True), axis=1)
        return (prev.astype(np.float64) + now)*.5, now

    def max_speed(self):
        """Maximum fluid speed over all sites and steps since initialization (lattice units)."""
        self.cp.cuda.Stream.null.synchronize()
        val = float(np.sqrt(float(self.peak_gpu.max().get())))
        if not np.isfinite(val) or val >= 0.25:
            site = int(self.peak_gpu.argmax().get())
            z, y, x = np.unravel_index(site, (self.nz, self.ny, self.nx))
            raise FloatingPointError(f"Flow unstable at step {self.time}: max_speed={val}, "
                                     f"peak site (x,y,z)=({x},{y},{z})")
        return val

    def close(self):
        self.cp.cuda.Stream.null.synchronize()
        del self.g_a, self.g_b, self.mask2d_gpu, self.peak_gpu, self.bfl_force
        self.cp.get_default_memory_pool().free_all_blocks()
