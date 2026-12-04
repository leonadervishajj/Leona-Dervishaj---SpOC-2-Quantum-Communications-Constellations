"""V14 head polish: single-objective CMA-ES on J1 for one high-N candidate.

The head of the front (J2 1.21-1.40) is covered by a single point, so a high-N
constellation that gets below the current head J1 adds a whole strip of HV.
Such candidates are dominated today, so the population-based V10 drops them
before they can be polished.  This script polishes one of them on its own:
CMA-ES over (a, e, i, w) of both shells with eta = 1000, exact best-4 rover
selection, and the 50 km minimum-distance constraint.

Writes improvements to <out>/v13_worker{300+w}.jsonl for phase_search_v13 merge.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import udp
import struct_cma_v12 as v12

IDX = [0, 1, 2, 3, 5, 6, 7, 8]
SCALE = np.array([0.01, 0.004, 0.05, 0.3, 0.01, 0.01, 0.05, 0.3])


def j1(x):
    C, dmin = v12.rover_costs(x)
    if dmin < 50:
        return 9.0, None
    v, s = v12.best_rover_set(C)
    if s is None:
        return 9.0, None
    return v, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="json line file + line index, e.g. f.jsonl:12 or a json x list")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.15)
    args = ap.parse_args()
    x0 = json.loads(args.cand) if args.cand.startswith("[") else None
    if x0 is None:
        p, k = args.cand.rsplit(":", 1)
        x0 = json.loads(open(p).readlines()[int(k)])["x"]
    x0 = list(map(float, x0)); x0[4] = x0[9] = 1000.0
    lb, ub = map(np.array, udp.get_bounds())
    rng = np.random.default_rng(777 + args.worker)
    best_v, best_s = j1(x0)
    best_x = list(x0)
    N = x0[10] * x0[11] + x0[13] * x0[14]
    print(f"START N={N:.0f} J1={best_v:.8f}", flush=True)
    out = open(args.out / f"v13_worker{300 + args.worker}.jsonl", "a")
    t_end = time.time() + args.hours * 3600
    sigma = args.sigma
    while time.time() < t_end:
        cma = v12.CMAES(np.zeros(len(IDX)), sigma, rng, popsize=12)
        center = np.array(best_x)
        stall = 0
        while time.time() < t_end and stall < 25:
            Z = cma.ask()
            vals = []
            for z in Z:
                y = center.copy()
                y[IDX] = y[IDX] + z * SCALE
                y[[3, 8]] %= 2 * np.pi
                y[:10] = np.clip(y[:10], lb[:10], ub[:10])
                v, s = j1(y)
                vals.append(v)
                if v < best_v - 1e-10:
                    best_v, best_s, best_x = v, s, y.tolist()
                    stall = -1
                    xx = list(best_x); xx[16:20] = [float(t) for t in best_s]
                    out.write(json.dumps({"x": xx, "J1": float(v), "J2": N * 1000 / 1e5, "front": float(v)}) + "\n")
                    out.flush()
                    print(f"{time.strftime('%H:%M:%S')} J1={v:.8f}", flush=True)
            cma.tell(Z, np.array(vals))
            stall += 1
        sigma = args.sigma * (0.3 + rng.random())


if __name__ == "__main__":
    main()
