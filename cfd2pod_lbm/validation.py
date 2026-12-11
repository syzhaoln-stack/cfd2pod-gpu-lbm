"""Check complete canonical cylinder traces using NumPy on the CPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


# (mean drag, shedding St) from Karasuer & Sezer-Uzol, doi:10.5281/zenodo.11619627.
# Lift fluctuation RMS from Qu et al., Journal of Fluids and Structures 39 (2013), Table 3.
# See examples/traces/README.md for links and definitions.
REFERENCES = {
    20: (2.20, None, None),
    40: (1.62, None, None),
    100: (1.383, .1719, .2224),
    200: (1.389, .2024, .4678),
}
D_CELLS = 16
U_LATTICE = .05
N_STEPS = 80_000
SAMPLE_STRIDE = 80
WINDOW_START = 150.


def check_trace(path, reynolds):
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().strip().split(",") != ["t_star", "CD", "CL", "CM"]:
            raise ValueError(f"{path}: expected columns t_star,CD,CL,CM")
        data = np.loadtxt(stream, delimiter=",", ndmin=2)
    steps = np.arange(SAMPLE_STRIDE, N_STEPS + 1, SAMPLE_STRIDE)
    expected_time = (steps - .5) * U_LATTICE / D_CELLS
    if data.shape != (len(steps), 4) or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected {len(steps)} finite rows with four columns")
    if not np.allclose(data[:, 0], expected_time, rtol=0., atol=1e-7):
        raise ValueError(f"{path}: missing, duplicated or misaligned sample times")

    time, cd, cl, _ = data[data[:, 0] >= WINDOW_START].T
    cd_mean, cd_std = float(cd.mean()), float(cd.std())
    cl_mean = float(cl.mean())
    cl_prime = cl - cl_mean
    cl_rms = float(np.sqrt(np.mean(cl_prime**2)))
    ref_cd, ref_st, ref_rms = REFERENCES[reynolds]
    st = None
    checks = {"mean_drag_within_5pct": abs(cd_mean/ref_cd-1) <= .05,
              "abs_mean_lift_at_most_0.02": abs(cl_mean) <= .02}
    if ref_st is None:
        checks["steady_drag_std_at_most_0.005"] = cd_std <= .005
        checks["steady_lift_rms_at_most_0.005"] = cl_rms <= .005
    else:
        idx = np.flatnonzero((cl_prime[:-1] < 0) & (cl_prime[1:] >= 0))
        if len(idx) >= 5:
            crossings = time[idx] - cl_prime[idx] * np.diff(time)[idx] / np.diff(cl_prime)[idx]
            st = float(1/np.diff(crossings).mean())
        checks["shedding_St_within_5pct"] = st is not None and abs(st/ref_st-1) <= .05
        checks["lift_fluctuation_rms_within_10pct"] = abs(cl_rms/ref_rms-1) <= .10
    return {
        "Re_D": reynolds, "sample_count": len(data), "window_samples": len(time),
        "CD_mean": cd_mean, "CD_std": cd_std, "CL_mean": cl_mean,
        "CL_rms": cl_rms, "St": st,
        "reference": {"CD_mean": ref_cd, "CL_rms": ref_rms, "St": ref_st},
        "checks": checks, "passed": all(checks.values()),
    }


def check_directory(folder, reynolds):
    results = []
    for re in reynolds:
        result = check_trace(folder / f"self_re{re}.csv", re)
        status = "PASS" if result["passed"] else "FAIL"
        st = result["St"]
        frequency = "n/a" if st is None else f"{st:.5f}"
        print(f"{status} Re_D={re:3d}  CD_mean={result['CD_mean']:.5f}  "
              f"CL_rms={result['CL_rms']:.6g}  St={frequency}")
        for check, passed in result["checks"].items():
            if not passed:
                print(f"  failed {check}")
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="directory with self_re*.csv")
    parser.add_argument("--re", type=int, choices=REFERENCES, nargs="+", default=[100])
    parser.add_argument("--report", type=Path, help="optional JSON output file")
    args = parser.parse_args()
    try:
        results = check_directory(args.input, args.re)
        if args.report:
            args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"Validation error: {error}", file=sys.stderr)
        return 1
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
