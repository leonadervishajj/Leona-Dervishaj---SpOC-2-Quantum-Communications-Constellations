"""
ESA SpOC 2 - V13: phase-aware structural search (original method).

Key observation
---------------
J1 is evaluated at only 10 yearly epochs. A tiny change of the semi-major
axis a (~1e-6 Earth radii) changes each satellite's along-track phase at
epoch k by ~k*u (u = phase drift per year) while leaving the orbit shape
unchanged. Hence for a fixed "coarse" geometry (S,P,F, a, e, i, w) the
fine choice of a1/a2 is a 2-D lottery over phases (u1, u2) in
[0, 2pi/S1) x [0, 2pi/S2). V10 samples this lottery at random.

V13 instead:
  1. builds a phase map: per epoch k and per rover r, the cost
     C[k, psi1, psi2, r] for a G x G grid of along-track offsets
     (2G SGP4 propagations + 10 G^2 small graphs),
  2. scans the full (u1, u2) lattice (epoch k uses phase k*u mod p),
     picks the best lattice points with exact rover selection,
  3. converts u back to a (delta a) and refines with real evaluations.
This gives (nearly) the best phase of a coarse geometry in seconds, so an
outer CMA-ES can search the coarse parameters (8 orbital values) of a
structure on a much smoother objective.

Modes
-----
  worker : run the search, append every evaluated candidate to a JSONL file
  merge  : verify promising candidates with the ORIGINAL udp.fitness,
           build an unbounded non-dominated archive with the base front and
           select the exact HV-optimal 100 (2D DP). Never overwrites files.

Usage (repository root):
  python experiments/hv_tools/phase_search_v13.py worker --base BASE.json \
      --out C:\\esa_runs\\v13 --worker 0 --hours 6 --seed 1
  python experiments/hv_tools/phase_search_v13.py merge --base BASE.json \
      --out C:\\esa_runs\\v13
"""

import argparse
import copy
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pykep as pk
from scipy.sparse.csgraph import dijkstra
from sgp4.api import Satrec, SatrecArray, WGS72

from common import udp
from experiments.map_elites_esa import REF, hv as project_hv
from experiments.esa_numba_geometry import _geometry_graph
import struct_cma_v12 as v12

NR = v12.NR_ALL
NM = udp.n_motherships
K = udp.n_epochs - 1
YEAR_S = 365.25 * 86400.0
ORB = v12.ORB
LB, UB = [np.asarray(b, dtype=float) for b in udp.get_bounds()]


# ----------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------

def walker_pos(S, P, F, a, e, inc, w, psi):
    """Positions (N, epochs, 3) of a Walker shell with extra along-track offset psi."""
    n = np.sqrt(pk.MU_EARTH / a ** 3 / pk.EARTH_RADIUS ** 3)
    sats = []
    for i in range(P):
        for j in range(S):
            s = Satrec()
            s.sgp4init(WGS72, 'i', j + i * S, udp._t0 - udp.ep_ref.mjd2000,
                       0.0, 0.0, 0.0, e, w, inc,
                       2 * np.pi / P / S * F * i + 2.0 * np.pi / S * j + psi,
                       n * 60, 2.0 * np.pi / P * i)
            sats.append(s)
    err, pos, _ = SatrecArray(sats).sgp4(udp.jds, udp.frs)
    if not np.all(err == 0):
        raise ValueError("propagation failed")
    return pos


def epoch_costs(pos, N1, eta1, eta2):
    """Per-epoch per-rover cost (K, NR) and d_min for a full position stack."""
    n = pos.shape[0]
    core = n - NR
    src = np.arange(core - NM, core)
    out = np.empty((K, NR))
    dmin = np.inf
    for ep in range(1, udp.n_epochs):
        adj, d = _geometry_graph(np.ascontiguousarray(pos[:, ep, :]), N1,
                                 eta1, eta2, float(udp.LOS),
                                 float(udp.eps_z), NR)
        dmin = min(dmin, d)
        D = dijkstra(adj[:core, :core], directed=False, indices=src)
        W = adj[:core, core:]
        W = np.where(W > 0, W, np.inf)
        c = (D[:, :, None] + W[None]).min(axis=1)
        c[~np.isfinite(c)] = 1e4
        out[ep - 1] = c.mean(axis=0) / 34.0
    return out, dmin


def phase_map(x, G):
    S1, P1, F1, S2, P2, F2 = [int(t) for t in x[10:16]]
    p1, p2 = 2 * np.pi / S1, 2 * np.pi / S2
    W1 = [walker_pos(S1, P1, F1, x[0], x[1], x[2], x[3], g * p1 / G) for g in range(G)]
    W2 = [walker_pos(S2, P2, F2, x[5], x[6], x[7], x[8], g * p2 / G) for g in range(G)]
    N1 = S1 * P1
    C = np.empty((K, G, G, NR))
    dmin = np.empty((G, G))
    for a in range(G):
        for b in range(G):
            pos = np.concatenate((W1[a], W2[b], udp.pos_m, v12.ROVER_POS_ALL))
            c, d = epoch_costs(pos, N1, float(x[4]), float(x[9]))
            C[:, a, b] = c
            dmin[a, b] = d
    return C, dmin, (p1, p2)


def scan(C, dmin, periods, M):
    G = C.shape[1]
    p1, p2 = periods
    u1 = np.arange(M) * p1 / M
    u2 = np.arange(M) * p2 / M
    ks = np.arange(1, K + 1)
    i1 = np.rint(((ks[:, None] * u1[None]) % p1) / p1 * G).astype(int) % G
    i2 = np.rint(((ks[:, None] * u2[None]) % p2) / p2 * G).astype(int) % G
    tot = np.zeros((M, M, NR))
    ok = np.ones((M, M), bool)
    for k in range(K):
        tot += C[k][i1[k][:, None], i2[k][None, :]]
        ok &= dmin[i1[k][:, None], i2[k][None, :]] >= udp._min_sat_dist
    return u1, u2, tot / K, ok


def da_for_phase(a, u, period):
    """delta a giving a yearly along-track drift of u (wrapped to +-period/2)."""
    u = (u + period / 2) % period - period / 2
    n = np.sqrt(pk.MU_EARTH / a ** 3 / pk.EARTH_RADIUS ** 3)
    return a * (n / (n + u / YEAR_S)) ** (2.0 / 3.0) - a


def real_j1(x):
    """J1 with exact rover selection for an actual vector (fast engine)."""
    try:
        C, dmin = v12.rover_costs(x)
    except Exception:
        return np.inf, None
    if dmin < udp._min_sat_dist:
        return np.inf, None
    j, rs = v12.best_rover_set(C)
    if rs is None:
        return np.inf, None
    return j, rs


def phase_optimum(x, G, M, top, rng):
    """Best (J1, x) over the phases of coarse geometry x. ~ (G^2 + ~40) evals."""
    C, dmin, per = phase_map(x, G)
    u1, u2, tot, ok = scan(C, dmin, per, M)
    lowb = np.sort(tot, axis=2)[:, :, :4].mean(axis=2)
    lowb = np.where(ok, lowb, 9.0)
    best = (np.inf, None)
    cands = []
    for idx in np.argsort(lowb, axis=None)[: top * 4]:
        a, b = np.unravel_index(idx, lowb.shape)
        j, rs = v12.best_rover_set(tot[a, b])
        if rs is not None:
            cands.append((j, u1[a], u2[b]))
    cands.sort()
    n_real = 0
    for _, ua, ub in cands[:top]:
        y = x.copy()
        y[0] = x[0] + da_for_phase(x[0], ua, per[0])
        y[5] = x[5] + da_for_phase(x[5], ub, per[1])
        j, rs = real_j1(y)
        n_real += 1
        if j < best[0]:
            yy = y.copy()
            yy[16:20] = sorted(int(r) for r in rs)
            best = (j, yy, ua, ub)
    if best[1] is None:
        return np.inf, None, n_real
    # local refinement of the phases with real evaluations
    j0, y0, ua, ub = best
    step1, step2 = per[0] / G / 2, per[1] / G / 2
    for _ in range(3):
        improved = False
        for d1, d2 in ((step1, 0), (-step1, 0), (0, step2), (0, -step2),
                       (step1, step2), (-step1, -step2), (step1, -step2), (-step1, step2)):
            y = x.copy()
            y[0] = x[0] + da_for_phase(x[0], ua + d1, per[0])
            y[5] = x[5] + da_for_phase(x[5], ub + d2, per[1])
            j, rs = real_j1(y)
            n_real += 1
            if j < j0:
                j0 = j
                y0 = y.copy()
                y0[16:20] = sorted(int(r) for r in rs)
                ua, ub = ua + d1, ub + d2
                improved = True
        step1 /= 2
        step2 /= 2
        if not improved and step1 < per[0] / G / 8:
            break
    return j0, y0, n_real


# ----------------------------------------------------------------------
# worker
# ----------------------------------------------------------------------

def load_front(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    obj = doc[0] if isinstance(doc, list) else doc
    X = np.asarray(obj["decisionVector"], dtype=float)
    return doc, X


def worker(args):
    rng = np.random.default_rng(args.seed * 1000 + args.worker)
    _, X = load_front(args.base)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / f"base_front_F_w{args.worker}.npy"
    if cache.exists():
        F = np.load(cache)
    else:
        F = np.asarray([udp.fitness(x.tolist())[:2] for x in X])
        np.save(cache, F)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / f"v13_worker{args.worker}.jsonl", "a", encoding="utf-8")
    found = []                                     # (J1, J2) of own points

    def front_h(J2):
        pts = [f for f in F if f[1] <= J2 + 1e-12] + [f for f in found if f[1] <= J2 + 1e-12]
        return min((p[0] for p in pts), default=1.2)

    hi_idx = [k for k in range(len(X)) if X[k, 4] >= 999 and X[k, 9] >= 999]
    t_end = time.time() + args.hours * 3600
    run = 0
    while time.time() < t_end:
        run += 1
        tpl = X[rng.choice(hi_idx)].copy()
        struct = [int(t) for t in tpl[10:16]]
        if rng.random() < args.change_prob:
            j = int(rng.choice([0, 1, 2, 3, 4, 5]))
            lo, hi = [(4, 10), (2, 10), (0, 9), (4, 10), (2, 10), (0, 9)][j]
            struct[j] = int(np.clip(struct[j] + rng.choice([-2, -1, 1, 2]), lo, hi))
        x0 = tpl.copy()
        x0[10:16] = struct
        N = struct[0] * struct[1] + struct[3] * struct[4]
        J2 = (1000.0 * N) / 1e5
        if J2 >= REF[1]:
            continue
        lo8, hi8 = LB[ORB], UB[ORB]
        theta0 = (x0[ORB] - lo8) / (hi8 - lo8)
        es = v12.CMAES(theta0, args.sigma, rng, popsize=args.popsize)
        best = (np.inf, None)
        evals = 0
        t0 = time.time()
        while evals < args.run_evals and time.time() < t_end:
            T = es.ask()
            vals = []
            for t in T:
                t = np.clip(t, 0, 1)
                x = x0.copy()
                x[ORB] = lo8 + t * (hi8 - lo8)
                x[4] = x[9] = 1000.0
                try:
                    j, y, nr = phase_optimum(x, args.grid, args.lattice, args.top, rng)
                except Exception:
                    j, y = np.inf, None
                evals += 1
                vals.append(j if np.isfinite(j) else 5.0)
                if y is not None:
                    rec = {"x": y.tolist(), "J1": float(j), "J2": J2,
                           "front": float(front_h(J2)), "run": run,
                           "worker": args.worker}
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    if j < best[0]:
                        best = (j, y)
            es.tell(T, np.asarray(vals))
            if es.sigma < 1e-4:
                break
        if best[1] is not None:
            found.append((best[0], J2))
        print(f"RUN {run} | struct={struct} | N={N} | best J1={best[0]:.6f} | "
              f"front(J2)={front_h(J2):.6f} | template J1 n/a | evals={evals} | "
              f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------
# merge (original ESA verification)
# ----------------------------------------------------------------------

def merge(args):
    doc, X = load_front(args.base)
    rows = []
    for x in X:
        f = udp.fitness(x.tolist())
        rows.append({"x": x.tolist(), "f": list(map(float, f))})
    base_hv = float(project_hv(rows))
    print(f"BASE HV={base_hv:.12f}", flush=True)
    F = np.asarray([r["f"][:2] for r in rows])

    def gain(fnew, Fset):
        P = np.vstack([Fset, fnew])
        sel = v12.best_subset_2d(P, 100)
        return v12.hv2d(P[sel]) - v12.hv2d(Fset[v12.best_subset_2d(Fset, 100)])

    cands = []
    for p in glob.glob(str(args.out / "v13_worker*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            cands.append(r)
    cands.sort(key=lambda r: r["J1"] - r["front"])
    seen = {v12.vector_key(r["x"]) for r in rows}
    archive = list(rows)
    checked = 0
    for r in cands:
        Fa = np.asarray([q["f"][:2] for q in archive])
        if gain(np.array([r["J1"], r["J2"]]), Fa) <= 1e-12:
            continue
        k = v12.vector_key(r["x"])
        if k in seen:
            continue
        seen.add(k)
        f = udp.fitness(r["x"])
        checked += 1
        if f[2] > 0 or f[3] > 0:
            continue
        if gain(np.array(f[:2]), Fa) > 1e-12:
            archive.append({"x": r["x"], "f": list(map(float, f))})
    # eta variants of every new point: lower J2 slightly, DP decides
    base_keys = {v12.vector_key(r["x"]) for r in rows}
    new_pts = [q for q in archive if v12.vector_key(q["x"]) not in base_keys]
    for q in new_pts:
        for mode in ("both", "eta1", "eta2"):
            for sc in args.eta_scales:
                y = np.asarray(q["x"], float).copy()
                if mode in ("both", "eta1"):
                    y[4] *= sc
                if mode in ("both", "eta2"):
                    y[9] *= sc
                Fa = np.asarray([z["f"][:2] for z in archive])
                k = v12.vector_key(y)
                if k in seen:
                    continue
                seen.add(k)
                f = udp.fitness(y.tolist())
                checked += 1
                if f[2] <= 0 and f[3] <= 0 and gain(np.array(f[:2]), Fa) > 1e-12:
                    archive.append({"x": y.tolist(), "f": list(map(float, f))})
    Fa = np.asarray([q["f"][:2] for q in archive])
    sel = [archive[i] for i in v12.best_subset_2d(Fa, 100)]
    if len(sel) < 100:
        keys = {v12.vector_key(s["x"]) for s in sel}
        sel += [a for a in archive if v12.vector_key(a["x"]) not in keys][: 100 - len(sel)]
    final = []
    for s in sel:
        f = udp.fitness(s["x"])
        assert f[2] <= 0 and f[3] <= 0
        final.append({"x": s["x"], "f": list(map(float, f))})
    assert len({v12.vector_key(s["x"]) for s in final}) == 100
    new_hv = float(project_hv(final))
    print(f"MERGE | candidates={len(cands)} | verified={checked} | "
          f"archive={len(archive)} | base={base_hv:.12f} | new={new_hv:.12f} | "
          f"SCORE={-10000 * new_hv:.8f}", flush=True)
    if new_hv > base_hv + 1e-12:
        out = args.out / f"v13_submission_hv_{new_hv:.12f}.json"
        if out.exists():
            print("exists, not overwriting", out)
            return
        d = copy.deepcopy(doc)
        o = d[0] if isinstance(d, list) else d
        o["decisionVector"] = [s["x"] for s in final]
        with out.open("x", encoding="utf-8") as fh:
            json.dump(d, fh, indent=2)
        print("WROTE", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["worker", "merge"])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--lattice", type=int, default=320)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.02)
    ap.add_argument("--popsize", type=int, default=8)
    ap.add_argument("--run-evals", type=int, default=96)
    ap.add_argument("--eta-scales", type=float, nargs="*",
                    default=[0.997, 0.99, 0.98, 0.96, 0.93])
    ap.add_argument("--change-prob", type=float, default=0.4)
    args = ap.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
