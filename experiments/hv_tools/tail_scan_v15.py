"""V15 tail scan: new small-constellation families for the shared tail geometry.

About 60 of the 100 front points share one small geometry (4x2 + 5x2 satellites)
and differ only in eta.  Lowering that whole curve by 0.001 in J1 is worth about
2.4 points, so this script looks for a different small geometry whose whole
eta1 x eta2 curve adds HV.  Each trial: structure from the small list, random
or perturbed orbit elements, global phase optimum (phase_search_v13), then the
exact V14 curve score against the current front.

Writes improving curve points to <out>/v13_worker{400+w}.jsonl.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import udp
import struct_cma_v12 as v12
import phase_search_v13 as v13
import curve_search_v14 as v14

STRUCTS = [(4, 2, 4, 2), (4, 2, 5, 2), (5, 2, 4, 2), (4, 2, 6, 2), (6, 2, 4, 2),
           (4, 2, 4, 3), (4, 3, 4, 2), (5, 2, 5, 2), (4, 2, 7, 2), (4, 2, 4, 4),
           (8, 2, 5, 2), (4, 4, 5, 2), (6, 2, 5, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--near", type=float, default=0.5, help="share of trials near the current tail")
    args = ap.parse_args()
    rng = np.random.default_rng(31337 + args.worker)
    X = json.load(open(args.base))[0]["decisionVector"]
    F = np.array([udp.fitness(x)[:2] for x in X])
    base = v12.hv2d(F)
    tail = min(X, key=lambda x: x[10] * x[11] + x[13] * x[14] + (0 if x[4] == 1000 else 0.5))
    tail = list(map(float, tail)); tail[4] = tail[9] = 1000.0
    lb, ub = map(np.array, udp.get_bounds())
    out = open(args.out / f"v13_worker{400 + args.worker}.jsonl", "a")
    print(f"BASE {base:.12f} tail struct {tail[10:16]}", flush=True)
    t_end = time.time() + args.hours * 3600
    it = 0
    while time.time() < t_end:
        it += 1
        S1, P1, S2, P2 = STRUCTS[rng.integers(len(STRUCTS))]
        x = np.array(tail)
        x[10], x[11], x[13], x[14] = S1, P1, S2, P2
        x[12], x[15] = rng.integers(0, 10), rng.integers(0, 10)
        if rng.random() < args.near:
            x[[0, 5]] += rng.normal(0, [0.03, 0.08])
            x[[2, 7]] += rng.normal(0, 0.15, 2)
            x[[3, 8]] = (x[[3, 8]] + rng.normal(0, 0.5, 2)) % (2 * np.pi)
            x[[1, 6]] = np.abs(x[[1, 6]] + rng.normal(0, [0.004, 0.02]))
        else:
            x[0] = rng.uniform(1.06, 1.8); x[5] = rng.uniform(2.0, 3.5)
            x[2], x[7] = rng.uniform(0, np.pi, 2)
            x[3], x[8] = rng.uniform(0, 2 * np.pi, 2)
            x[1], x[6] = rng.uniform(0, 0.02), rng.uniform(0, 0.1)
        x[:10] = np.clip(x[:10], lb[:10], ub[:10])
        try:
            j, y, _ = v13.phase_optimum(x, 16, 192, 6, rng)
        except Exception as e:
            continue
        if y is None or not np.isfinite(j):
            continue
        y = list(map(float, y))
        pts = v14.curve(y, 3)
        s, used = v14.score(F, pts)
        g = s - base
        print(f"it={it} {S1}x{P1}/{int(x[12])}+{S2}x{P2}/{int(x[15])} J1@1000={j:.5f} curve_gain={g*1e4:+.4f} pts", flush=True)
        if g > 1e-9:
            full = v14.curve(y, 1)
            s2, used2 = v14.score(F, full)
            for i in used2:
                p = full[i]
                out.write(json.dumps({"x": v14.make_x(y, p), "J1": float(p[0]), "J2": float(p[1]), "front": float(p[0])}) + "\n")
            out.flush()
            P = np.vstack([F, np.array([[full[i][0], full[i][1]] for i in used2])])
            F = P[v12.best_subset_2d(P, 100)]
            base = v12.hv2d(F)
            print(f"   NEW base={base:.12f} (+{g*1e4:.4f} pts)", flush=True)


if __name__ == "__main__":
    main()
