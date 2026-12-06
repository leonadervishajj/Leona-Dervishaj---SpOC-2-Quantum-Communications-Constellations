"""V15 tail CMA: CMA-ES on the tail geometry with the exact whole-curve HV score.

Small steps (phase-sensitive). The score is HV of best 100 of (front U curve(y)).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import udp
import struct_cma_v12 as v12
import curve_search_v14 as v14

IDX = [0, 1, 2, 3, 5, 6, 7, 8]
SC = np.array([2e-4, 2e-4, 2e-3, 5e-3, 5e-4, 5e-4, 2e-3, 5e-3])

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--worker", type=int, default=0); ap.add_argument("--hours", type=float, default=1)
ap.add_argument("--struct", default="")  # e.g. 4,2,6,5,2,2 ; default: largest geometry group
ap.add_argument("--sigma", type=float, default=1.0); ap.add_argument("--stride", type=int, default=3)
a = ap.parse_args()
rng = np.random.default_rng(55 + a.worker)
X = json.load(open(a.base))[0]["decisionVector"]
F = np.array([udp.fitness(x)[:2] for x in X]); base = v12.hv2d(F)
groups = {}
for x in X:
    groups.setdefault(tuple(int(t) for t in x[10:16]), []).append(x)
key = tuple(int(t) for t in a.struct.split(",")) if a.struct else max(groups, key=lambda k: len(groups[k]))
x0 = np.array(groups[key][0], float); x0[4] = x0[9] = 1000.0
# remove this geometry's own points from the reference so the curve is scored as a replacement
mask = np.array([tuple(int(t) for t in x[10:16]) != key or abs(x[0] - x0[0]) > 1e-6 for x in X])
Fref = F[mask]
def sc(y):
    s, _ = v14.score(Fref, v14.curve(y, a.stride)); return s
s0 = sc(x0)
print(f"BASE {base:.12f} struct {key} own-curve score {s0:.12f} (pts {(s0-base)*1e4:+.4f})", flush=True)
best, bx = s0, x0.copy()
out = open(a.out / f"v13_worker{450 + a.worker}.jsonl", "a")
cma = v12.CMAES(np.zeros(8), a.sigma, rng, popsize=10)
t_end = time.time() + a.hours * 3600; gen = 0
lb, ub = map(np.array, udp.get_bounds())
while time.time() < t_end:
    gen += 1
    Z = cma.ask(); vals = []
    for z in Z:
        y = x0.copy(); y[IDX] += z * SC; y[[3, 8]] %= 2 * np.pi; y[:10] = np.clip(y[:10], lb[:10], ub[:10])
        s = sc(y); vals.append(-s)
        if s > best + 1e-11:
            best, bx = s, y.copy()
            print(f"gen={gen} best={best:.12f} vs base {(best-base)*1e4:+.4f} pts", flush=True)
            if best > base + 1e-9:
                full = v14.curve(bx.tolist(), 1); s2, used = v14.score(Fref, full)
                for i in used:
                    p = full[i]
                    out.write(json.dumps({"x": v14.make_x(bx.tolist(), p), "J1": float(p[0]), "J2": float(p[1]), "front": float(p[0])}) + "\n")
                out.flush()
    cma.tell(Z, np.array(vals))
    if gen % 20 == 0:
        print(f"gen={gen} sigma={cma.sigma:.3g} best_pts={(best-base)*1e4:+.4f}", flush=True)
