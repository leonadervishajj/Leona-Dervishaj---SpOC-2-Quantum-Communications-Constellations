"""V14: whole-curve geometry search.

Insight: on the current front ~60 of the 100 points share ONE geometry and
differ only in (eta1, eta2).  Point-wise local search (V10) cannot swap that
geometry for a better one, because every single point would have to move at
once.  V14 scores a geometry by the hypervolume of the best 100 points of
(front U curve(geometry)), where curve(geometry) is the full eta1 x eta2
trade-off of that geometry, evaluated fast: the geometry graph is built once
per epoch with eta = 1 and the -ln(eta) terms are added per edge class.

Usage:
  python curve_search_v14.py --base best.json --out /tmp/gs/pool --worker 0 --hours 2
Writes v13_worker{200+w}.jsonl (candidates for phase_search_v13.py merge).
"""
import argparse, json, sys, time, itertools
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import udp
from experiments.esa_numba_geometry import _geometry_graph
import struct_cma_v12 as v12

NM, NR = v12.NM, v12.NR_ALL
ROV = v12.ROVER_POS_ALL
LOG_E = np.log(np.geomspace(1000.0, 1.0, 46))     # eta grid per shell


TOPK = 18
COMB = np.array(list(itertools.combinations(range(TOPK), 4)))
CPAIRS = list(itertools.combinations(range(4), 2))


def best_sets(C):
    """Vectorised exact best feasible 4-rover set among the TOPK cheapest, per row."""
    order = np.argsort(C, axis=1)[:, :TOPK]                  # (B,K)
    idx = order[:, COMB]                                     # (B,M,4)
    ok = np.ones(idx.shape[:2], bool)
    for a, b in CPAIRS:
        ok &= v12.PAIR_OK[idx[:, :, a], idx[:, :, b]]
    val = np.take_along_axis(C, idx.reshape(len(C), -1), 1).reshape(idx.shape).mean(2)
    val[~ok] = np.inf
    j = val.argmin(1)
    r = np.arange(len(C))
    return val[r, j], idx[r, j]


def geometry(x):
    """Per epoch: base weights (eta=1), shell-1 mask; plus d_min."""
    x = np.asarray(x, float)
    w1, w2 = udp.construct_walkers(x.tolist())
    pos = udp.construct_pos(w1, w2, ROV)
    N1 = int(x[10] * x[11])
    n = pos.shape[0]
    core = n - NR
    eps, dmin = [], np.inf
    jj = np.arange(n)[None, :].repeat(n, 0)
    lower = np.minimum(jj, jj.T)
    m1 = lower < N1
    for ep in range(1, udp.n_epochs):
        xyz = np.ascontiguousarray(pos[:, ep, :], dtype=np.float64)
        adj, d = _geometry_graph(xyz, N1, 1.0, 1.0, float(udp.LOS), float(udp.eps_z), NR)
        dmin = min(dmin, d)
        eps.append((adj, adj > 0))
    return eps, m1, core, dmin


def costs_for(eps, m1, core, le1, le2):
    src = np.arange(core - NM, core)
    C = np.zeros(NR)
    for adj, E in eps:
        A = np.where(E, adj - np.where(m1, le1, le2), 0.0)
        D = dijkstra(A[:core, :core], directed=False, indices=src)
        W = np.where(E[:core, core:], A[:core, core:], np.inf)
        c = (D[:, :, None] + W[None, :, :]).min(axis=1)
        c[~np.isfinite(c)] = 1e4
        C += c.mean(axis=0)
    return C / len(eps) / 34.0


def curve(x, stride=1):
    """Non-dominated (J1, J2, eta1, eta2, rovers) over the eta grid (batched)."""
    eps, m1, core, dmin = geometry(x)
    if dmin < 50:
        return []
    N1 = x[10] * x[11]; N2 = x[13] * x[14]
    g = LOG_E[::stride]
    L1, L2 = np.meshgrid(g, g, indexing="ij"); L1 = L1.ravel(); L2 = L2.ravel()
    B = len(L1)
    m1c = m1[:core, :core]; m1r = m1[:core, core:]
    shift_c = np.where(m1c[None], L1[:, None, None], L2[:, None, None])   # (B,c,c)
    shift_r = np.where(m1r[None], L1[:, None, None], L2[:, None, None])   # (B,c,R)
    C = np.zeros((B, NR))
    for adj, E in eps:
        Ec = E[:core, :core]
        A = np.where(Ec[None], adj[None, :core, :core] - shift_c, np.inf)
        idx = np.arange(core); A[:, idx, idx] = 0.0
        for k in range(core):
            np.minimum(A, A[:, :, k:k + 1] + A[:, k:k + 1, :], out=A)
        D = A[:, core - NM:core, :]                                      # (B,NM,c)
        W = np.where(E[None, :core, core:], adj[None, :core, core:] - shift_r, np.inf)
        c = (D[:, :, :, None] + W[:, None, :, :]).min(axis=2)            # (B,NM,R)
        c[~np.isfinite(c)] = 1e4
        C += c.mean(axis=1)
    C /= len(eps) * 34.0
    pts = []
    V, S = best_sets(C)
    for b in range(B):
        v, s = V[b], tuple(S[b])
        if not np.isfinite(v):
            continue
        e1, e2 = np.exp(L1[b]), np.exp(L2[b])
        pts.append((v, (e1 * N1 + e2 * N2) / 1e5, e1, e2, s))
    if not pts:
        return []
    F = np.array([[p[0], p[1]] for p in pts])
    return [pts[i] for i in v12.nondominated(F)]


def score(Ffront, pts):
    if not pts:
        return 0.0, []
    P = np.vstack([Ffront, np.array([[p[0], p[1]] for p in pts])])
    sel = v12.best_subset_2d(P, 100)
    used = [i - len(Ffront) for i in sel if i >= len(Ffront)]
    return v12.hv2d(P[sel]), used


def make_x(x, p):
    y = list(map(float, x))
    y[4], y[9] = float(p[2]), float(p[3])
    y[16:20] = [float(r) for r in p[4]]
    return y


def mutate(x, rng, big):
    y = np.array(x, float)
    lb, ub = map(np.array, udp.get_bounds())
    s = 4.0 if big else 1.0
    k = rng.integers(1, 4)
    for _ in range(k):
        r = rng.random()
        if r < 0.25:   # semi-major axes (phase-sensitive: small)
            i = rng.choice([0, 5]); y[i] += rng.normal(0, 0.004 * s)
        elif r < 0.45:
            i = rng.choice([2, 7]); y[i] += rng.normal(0, 0.03 * s)
        elif r < 0.6:
            i = rng.choice([3, 8]); y[i] = (y[i] + rng.normal(0, 0.15 * s)) % (2 * np.pi)
        elif r < 0.7:
            i = rng.choice([1, 6]); y[i] += rng.normal(0, 0.003 * s)
        elif r < 0.8:
            i = rng.choice([12, 15]); y[i] = rng.integers(0, 10)
        else:          # structure S/P
            i = rng.choice([10, 11, 13, 14]); y[i] += rng.choice([-1, 1])
    y[:16] = np.clip(y[:16], lb[:16], ub[:16])
    for i in (10, 11, 12, 13, 14, 15):
        y[i] = float(round(y[i]))
    y[12] = min(y[12], 9); y[15] = min(y[15], 9)
    return y.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed if args.seed is not None else 9000 + args.worker)
    d = json.load(open(args.base))
    X = d[0]["decisionVector"]
    F = np.array([udp.fitness(x)[:2] for x in X], float)
    base = v12.hv2d(F[v12.best_subset_2d(F, 100)])
    print(f"BASE {base:.12f}", flush=True)
    # distinct geometries in the front (ignore eta + rovers)
    geos = {}
    for x in X:
        k = tuple(np.round(x[:4], 9)) + tuple(np.round(x[5:9], 9)) + tuple(x[10:16])
        geos.setdefault(k, x)
    geos = list(geos.values())
    print(f"{len(geos)} distinct geometries", flush=True)
    out = args.out / f"v13_worker{200 + args.worker}.jsonl"
    t_end = time.time() + args.hours * 3600
    # elites: (score, x)
    el = []
    for g in geos:
        s, _ = score(F, curve(g, 3))
        el.append((s, g))
    el.sort(key=lambda t: -t[0])
    print("seed scores", [f"{s - base:+.2e}" for s, _ in el[:8]], flush=True)
    it = 0
    while time.time() < t_end:
        it += 1
        idx = min(int(rng.exponential(2.0)), len(el) - 1)
        s0, x0 = el[idx]
        y = mutate(x0, rng, rng.random() < 0.2)
        pts = curve(y, 3)
        s, used = score(F, pts)
        if s > s0 + 1e-10 or s > base + 1e-9:
            el.append((s, y)); el.sort(key=lambda t: -t[0]); el = el[:30]
        if s > base + 1e-8:
            full = curve(y, 1)
            s2, used2 = score(F, full)
            with open(out, "a") as fh:
                for i in used2:
                    p = full[i]
                    fh.write(json.dumps({"x": make_x(y, p), "J1": float(p[0]), "J2": float(p[1]),
                                         "front": float(p[0])}) + "\n")
            # absorb into the reference front so later geometries must add more
            P = np.vstack([F, np.array([[full[i][0], full[i][1]] for i in used2])]) if used2 else F
            F = P[v12.best_subset_2d(P, 100)]
            base = v12.hv2d(F)
            print(f"it={it} NEW base={base:.12f} geo N={y[10]*y[11]:.0f}/{y[13]*y[14]:.0f} used={len(used2)}", flush=True)
        if it % 50 == 0:
            print(f"it={it} best_el={el[0][0]-base:+.2e} base={base:.12f}", flush=True)


if __name__ == "__main__":
    main()
