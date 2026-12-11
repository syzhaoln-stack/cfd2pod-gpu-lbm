"""Run the fixed-grid, single-layer GPU cylinder benchmark."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .geometry import ramp
from .solver import Flow3D
from .validation import D_CELLS, U_LATTICE, N_STEPS, SAMPLE_STRIDE, REFERENCES, check_directory


def run_case(folder, reynolds):
    start = time.perf_counter()
    d, u = D_CELLS, U_LATTICE
    flow = Flow3D("cylinder", d, 1, 0, domain=(40, 30), center_x=10,
                  re=reynolds, u0=u, smagorinsky_cs=0, wall="bfl")
    rise = round(2.5 * d / u)
    trace = []
    try:
        for step in range(1, N_STEPS + 1):
            flow.step_ramp(*ramp(step, u, rise))
            if step == rise:
                # Seed the antisymmetric wake identically in all four benchmark cases.
                active = flow.g_b if flow.index else flow.g_a
                mid = flow.ny // 2
                box = (0, slice(mid-d//2, mid+d//2), slice(7*d, 8*d))
                active[3][box] += np.float32(.0005*u)
                active[4][box] -= np.float32(.0005*u)
            if step % SAMPLE_STRIDE == 0:
                pair, _ = flow.sampled_loads()
                trace.append([(step - .5)*u/d, *pair[0]])
            if step % (N_STEPS // 5) == 0:
                peak_ma = float(flow.max_speed() * np.sqrt(3))
                print(f"Re_D={reynolds}  {step}/{N_STEPS} steps  max Ma={peak_ma:.4f}",
                      flush=True)
        device = flow.cp.cuda.runtime.getDeviceProperties(flow.cp.cuda.Device().id)["name"]
        metadata = dict(Re_D=reynolds, cells_per_D=d, domain_D=[40, 30],
                        U_lattice=u, steps=N_STEPS, sample_stride=SAMPLE_STRIDE,
                        max_Ma=peak_ma, device=device.decode() if isinstance(device, bytes) else device,
                        cupy=flow.cp.__version__, numpy=np.__version__,
                        python=sys.version.split()[0], elapsed_seconds=time.perf_counter()-start)
    finally:
        flow.close()
    # Publish the complete trace only after the GPU has reached the requested end time.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as stream:
            tmp = Path(stream.name)
            np.savetxt(stream, trace, delimiter=",", header="t_star,CD,CL,CM", comments="")
        os.replace(tmp, folder / f"self_re{reynolds}.csv")
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    (folder / f"self_re{reynolds}.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                   encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--re", type=int, choices=REFERENCES, nargs="+", default=[100])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reynolds = list(dict.fromkeys(args.re))
    for re in reynolds:
        run_case(args.out, re)
    results = check_directory(args.out, reynolds)
    (args.out / "validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
