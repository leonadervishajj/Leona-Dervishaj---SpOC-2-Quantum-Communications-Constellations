"""
V13b: global geometry scan (original method, uses the V13 phase map).

Stage 1  random coarse geometry (structure, a, e, i, w for both shells,
         eta1 = eta2 = 1000), cheap phase map (grid G1) -> lattice optimum.
Stage 2  if within --keep of the current front at the same J2: fine phase
         map (grid G2) + real-evaluation refinement (phase_optimum).
Stage 3  if within --tune of the front: local lottery/hill-climb with real
         evaluations (random small changes of a (phase), w, e, i).
Every stage-2/3 result is appended in the V13 JSONL format, so
`phase_search_v13.py merge` verifies it with the ORIGINAL udp.fitness.

  python experiments/hv_tools/geometry_scan_v13b.py --base BASE.json --out C:\\esa_runs\\v13 --worker 0 --hours 6
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import phase_search_v13 as v13
from phase_search_v13 import udp, v12, LB, UB, ORB, phase_map, scan, phase_optimum, real_j1


def lattice_best(x, G, M):
    C, dmin, per = phase_map(x, G)
    u1, u2, tot, ok = scan(C, dmin, per, M)
    s = np.where(ok, np.sort(tot, axis=2)[:, :, :4].mean(axis=2), 9.0)
    best = 9.0
    for idx in np.argsort(s, axis=None)[:20]:
        a, b = np.unravel_index(idx, s.shape)
        if s[a, b] >= best:
            break
        j, rs = v12.best_rover_set(tot[a, b])
        if rs is not None:
            best = min(best, j)
    return best


def tune(x, j0, evals, rng):
    """Hill-climb with real evaluations: phase jumps via a, small w/e/i moves."""
    best_x, best_j = x.copy(), j0
    for _ in range(evals):
        y = best_x.copy()
        r = rng.random()
        if r < 0.5:
            sh = int(rng.integers(2))
            y[5 * sh] += rng.normal(0, rng.choice([2e-7, 1e-6, 5e-6, 3e-5]))
        elif r < 0.8:
            j = int(rng.choice([1, 2, 3, 6, 7, 8]))
            y[j] += rng.normal(0, rng.choice([0.0005, 0.002, 0.008])) * (UB[j] - LB[j])
        else:
            for sh in (0, 1):
                y[5 * sh] += rng.normal(0, 2e-6)
            j = int(rng.choice([2, 3, 7, 8]))
            y[j] += rng.normal(0, 0.002) * (UB[j] - LB[j])
        y[:10] = np.clip(y[:10], LB[:10], UB[:10])
        jj, rs = real_j1(y)
        if jj < best_j:
            best_j = jj
            best_x = y.copy()
            best_x[16:20] = sorted(int(t) for t in rs)
    return best_j, best_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--nmin", type=int, default=16)
    ap.add_argument("--nmax", type=int, default=139)
    ap.add_argument("--g1", type=int, default=14)
    ap.add_argument("--g2", type=int, default=32)
    ap.add_argument("--keep", type=float, default=0.006)
    ap.add_argument("--tune", type=float, default=0.004)
    ap.add_argument("--ibias", type=float, default=0.0,
                    help="probability of sampling low/retrograde inclinations")
    ap.add_argument("--tune-evals", type=int, default=600)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed * 7919 + args.worker)
    args.out.mkdir(parents=True, exist_ok=True)
    _, X = v13.load_front(args.base)
    cache = args.out / f"base_front_F_w{args.worker}.npy"
    if cache.exists():
        F = np.load(cache)
    else:
        F = np.asarray([udp.fitness(x.tolist())[:2] for x in X])
        np.save(cache, F)

    def h(J2):
        m = F[:, 1] <= J2 + 1e-12
        return F[m, 0].min() if m.any() else 1.2

    log = open(args.out / f"v13_worker{100 + args.worker}.jsonl", "a", encoding="utf-8")
    stats = open(args.out / f"v13b_stats{args.worker}.jsonl", "a", encoding="utf-8")
    t_end = time.time() + args.hours * 3600
    n = 0
    while time.time() < t_end:
        while True:
            S1, P1, S2, P2 = (int(rng.integers(4, 11)), int(rng.integers(2, 11)),
                              int(rng.integers(4, 11)), int(rng.integers(2, 11)))
            N = S1 * P1 + S2 * P2
            if args.nmin <= N <= args.nmax:
                break
        x = LB + rng.random(20) * (UB - LB)
        if rng.random() < args.ibias:
            # inclinations of the best geometries found so far: low or retrograde
            for j in (2, 7):
                x[j] = rng.uniform(0.0, 0.8) if rng.random() < 0.5 else rng.uniform(2.3, np.pi)
        x[4] = x[9] = 1000.0
        x[10:16] = [S1, P1, int(rng.integers(0, 10)), S2, P2, int(rng.integers(0, 10))]
        x[16:20] = [0, 1, 2, 3]
        J2 = 0.01 * N
        n += 1
        try:
            j1 = lattice_best(x, args.g1, 12 * args.g1)
        except Exception:
            continue
        rec = {"n": n, "N": N, "s1": float(j1), "front": float(h(J2)), "x": x[:16].tolist()}
        if j1 - h(J2) < args.keep:
            j2, y, _ = phase_optimum(x, args.g2, 12 * args.g2, 6, rng)
            rec["s2"] = float(j2)
            if y is not None:
                log.write(json.dumps({"x": y.tolist(), "J1": float(j2), "J2": J2,
                                      "front": float(h(J2)), "stage": 2}) + "\n")
                log.flush()
                if j2 - h(J2) < args.tune:
                    j3, y3 = tune(y, j2, args.tune_evals, rng)
                    rec["s3"] = float(j3)
                    log.write(json.dumps({"x": y3.tolist(), "J1": float(j3), "J2": J2,
                                          "front": float(h(J2)), "stage": 3}) + "\n")
                    log.flush()
                    print(f"TUNED | N={N} struct={[S1,P1,int(x[12]),S2,P2,int(x[15])]} | "
                          f"s1={j1:.5f} s2={j2:.5f} s3={j3:.5f} front={h(J2):.5f}", flush=True)
        stats.write(json.dumps(rec) + "\n")
        stats.flush()


if __name__ == "__main__":
    main()
