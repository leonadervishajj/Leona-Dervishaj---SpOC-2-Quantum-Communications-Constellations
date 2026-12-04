"""
ESA SpOC 2 - V12: Structural CMA-ES with exact rover selection.

Independent of V10 (pls_hv_fast_v10.py is not imported or modified).

Idea
----
1. Rovers are separable: for a fixed constellation, J1 is the mean of the
   per-rover costs, so one graph build with all 100 rovers gives the cost of
   every rover, and the best feasible 4-set (3000 km rule) is picked exactly.
2. For a structure (S1,P1,F1,S2,P2,F2) and fixed eta1/eta2, the 8 continuous
   orbital parameters (a,e,i,w for both Walkers) are optimised with CMA-ES to
   minimise J1. Structures are chosen where a new point would add the most HV.
3. The archive keeps every verified non-dominated point (not just 100);
   the submitted 100 are selected exactly with a 2D dynamic programme.
4. Every point that enters the archive is re-evaluated with the original,
   unpatched ESA udp.fitness. Only original-verified points are kept.

Budget: one "evaluation" = one candidate evaluation (geometry + all-rover
costs), the same unit as one V10 step. Original-ESA verifications are
counted separately, exactly as V10 does.

Usage (from the repository root):
    python experiments/hv_tools/struct_cma_v12.py --base BASE.json \
        --out C:\\esa_runs\\v12_run1 --evaluations 3000 --seed 1
"""

import argparse
import copy
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from common import udp
from experiments.map_elites_esa import REF, hv as project_hv
from experiments.esa_numba_geometry import _geometry_graph

VERSION = 12
R1, R2 = float(REF[0]), float(REF[1])
ORB = np.array([0, 1, 2, 3, 5, 6, 7, 8])      # a,e,i,w of both Walkers
NM = udp.n_motherships
NR_ALL = len(udp.lambdas)


# ----------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------

def atomic_json(path, value, tries=25):
    """Atomic write that survives short Windows/OneDrive file locks."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, separators=(",", ":"), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    for k in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25 * (k + 1))
    os.replace(tmp, path)


def load_submission(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    obj = doc[0] if isinstance(doc, list) else doc
    vectors = obj["decisionVector"]
    if len(vectors) != 100:
        raise ValueError("ESA requires exactly 100 vectors")
    return doc, vectors


def vector_key(x):
    return tuple(np.round(np.asarray(x, dtype=float), 10).tolist())


# ----------------------------------------------------------------------
# exact 2D hypervolume tools (minimisation, reference REF)
# ----------------------------------------------------------------------

def nondominated(F):
    """Indices of non-dominated points strictly inside REF, sorted by f1."""
    F = np.asarray(F, dtype=float)
    idx = [i for i in range(len(F)) if F[i, 0] < R1 and F[i, 1] < R2]
    idx.sort(key=lambda i: (F[i, 0], F[i, 1]))
    out, best2 = [], np.inf
    for i in idx:
        if F[i, 1] < best2:
            out.append(i)
            best2 = F[i, 1]
    return out


def hv2d(F):
    F = np.asarray(F, dtype=float)
    nd = nondominated(F)
    if not nd:
        return 0.0
    P = F[nd]
    nxt = np.append(P[1:, 0], R1)
    return float(np.sum((nxt - P[:, 0]) * (R2 - P[:, 1])))


def best_subset_2d(F, k=100):
    """Exact HV-optimal subset of size <= k (2D DP, O(k n^2)).

    Returns indices into F of the chosen non-dominated points.
    """
    F = np.asarray(F, dtype=float)
    nd = nondominated(F)
    if len(nd) <= k:
        return nd
    P = F[nd]
    n = len(P)
    w = R2 - P[:, 1]
    best = (R1 - P[:, 0]) * w
    tri = np.tril_indices(n)
    choice = []
    for _ in range(2, k + 1):
        G = (P[None, :, 0] - P[:, None, 0]) * w[:, None] + best[None, :]
        G[tri] = -np.inf
        nxt = G.argmax(axis=1)
        best = G[np.arange(n), nxt]
        choice.append(nxt)
    j = int(np.argmax(best))
    sel = [j]
    for nxt in reversed(choice):
        j = int(nxt[j])
        sel.append(j)
    return [nd[i] for i in sel]


# ----------------------------------------------------------------------
# rover feasibility (official formula from udp.get_rover_constraint)
# ----------------------------------------------------------------------

def rover_pair_ok():
    lam, phi = udp.lambdas, udp.phis
    pos = np.stack([np.sin(lam) * np.cos(phi),
                    np.cos(lam) * np.cos(phi),
                    np.sin(phi)], axis=1)
    dots = np.clip(pos @ pos.T, -1.0, 1.0)
    d = udp.R_p * np.arccos(dots)
    ok = d >= udp._min_rover_dist
    np.fill_diagonal(ok, False)
    return ok


PAIR_OK = rover_pair_ok()


def best_rover_set(costs, top=24):
    order = np.argsort(costs)[:top]
    best = (np.inf, None)
    for s in itertools.combinations(order, 4):
        v = costs[list(s)].mean()
        if v >= best[0]:
            continue
        if all(PAIR_OK[a, b] for a, b in itertools.combinations(s, 2)):
            best = (v, s)
    return best


# ----------------------------------------------------------------------
# fast geometry: all-rover cost of one constellation
# ----------------------------------------------------------------------

_old_nr = udp.n_rovers
udp.n_rovers = NR_ALL
ROVER_POS_ALL = udp.construct_rover_pos(udp.lambdas, udp.phis)
udp.n_rovers = _old_nr


def rover_costs(x):
    """Per-rover J1 contribution for all 100 rovers (no transit via rovers).

    Returns (costs[100], d_min). costs are already divided by 34 (= J1 units).
    """
    x = np.asarray(x, dtype=float)
    w1, w2 = udp.construct_walkers(x.tolist())
    pos = udp.construct_pos(w1, w2, ROVER_POS_ALL)
    N1 = int(x[10] * x[11])
    n = pos.shape[0]
    core = n - NR_ALL
    src = np.arange(core - NM, core)
    C = np.zeros(NR_ALL)
    d_min = np.inf
    for ep in range(1, udp.n_epochs):
        xyz = np.ascontiguousarray(pos[:, ep, :], dtype=np.float64)
        adj, d = _geometry_graph(xyz, N1, float(x[4]), float(x[9]),
                                 float(udp.LOS), float(udp.eps_z), NR_ALL)
        d_min = min(d_min, d)
        D = dijkstra(adj[:core, :core], directed=False, indices=src)
        W = adj[:core, core:]                       # core -> rover edges
        W = np.where(W > 0, W, np.inf)
        cost = (D[:, :, None] + W[None, :, :]).min(axis=1)   # (NM, 100)
        cost[~np.isfinite(cost)] = 1e4
        C += cost.mean(axis=0)
    return C / (udp.n_epochs - 1) / 34.0, d_min


# ----------------------------------------------------------------------
# minimal CMA-ES (no external dependency)
# ----------------------------------------------------------------------

class CMAES:
    def __init__(self, x0, sigma, rng, popsize=None):
        self.n = n = len(x0)
        self.m = np.array(x0, dtype=float)
        self.sigma = float(sigma)
        self.rng = rng
        self.lam = popsize or 4 + int(3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff)
                       / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self):
        Z = self.rng.standard_normal((self.lam, self.n))
        Y = Z @ (self.B * self.D).T
        return self.m + self.sigma * Y

    def tell(self, X, f):
        X = np.asarray(X)
        order = np.argsort(f)[: self.mu]
        old = self.m.copy()
        self.m = self.w @ X[order]
        y = (self.m - old) / self.sigma
        Cinv_half = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(
            self.cs * (2 - self.cs) * self.mueff) * (Cinv_half @ y)
        self.gen += 1
        hsig = (np.linalg.norm(self.ps) / np.sqrt(
            1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN) < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(
            self.cc * (2 - self.cc) * self.mueff) * y
        Yk = (X[order] - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc)
                               + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Yk.T * self.w) @ Yk)
        self.sigma *= np.exp((self.cs / self.damps)
                             * (np.linalg.norm(self.ps) / self.chiN - 1))
        self.sigma = float(np.clip(self.sigma, 1e-6, 0.5))
        self.C = (self.C + self.C.T) / 2
        D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(D2, 1e-20))


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="ESA V12 structural CMA-ES")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--evaluations", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--task-evals", type=int, default=96,
                    help="CMA-ES evaluations per structure task")
    ap.add_argument("--sigma-same", type=float, default=0.002,
                    help="initial CMA step (fraction of bounds), same structure")
    ap.add_argument("--sigma-change", type=float, default=0.006,
                    help="initial CMA step, new structure")
    ap.add_argument("--checkpoint-every", type=int, default=1,
                    help="save checkpoint every K tasks")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-rover-pass", action="store_true",
                    help="skip the initial exact rover re-selection pass")
    args = ap.parse_args()

    if not args.base.is_file():
        ap.error(f"Missing baseline: {args.base}")
    ckpt_path = args.out / "v12_checkpoint.json"
    result_path = args.out / "v12_submission.json"
    if args.resume:
        if not ckpt_path.is_file():
            ap.error(f"No checkpoint: {ckpt_path}")
    elif args.out.exists() and any(args.out.iterdir()):
        ap.error("Output folder is not empty. Choose a new --out")
    args.out.mkdir(parents=True, exist_ok=True)

    base_hash = hashlib.sha256(args.base.read_bytes()).hexdigest()
    document, input_vectors = load_submission(args.base)
    lower, upper = [np.asarray(v, dtype=float) for v in udp.get_bounds()]
    width = upper - lower
    rng = np.random.default_rng(args.seed)

    def repair(x):
        x = np.clip(np.asarray(x, dtype=float), lower, upper).copy()
        x[10:20] = np.rint(x[10:20])
        return x

    def evaluate_exact(x):
        try:
            f = np.asarray(udp.fitness(np.asarray(x, float).tolist()), float)
        except Exception:
            return None
        if f.shape != (4,) or not np.isfinite(f).all() or np.any(f[2:] > 0):
            return None
        return {"x": np.asarray(x, float).tolist(), "f": f.tolist()}

    # ---------------- baseline (original ESA) ----------------
    print("BASELINE: original ESA verification", flush=True)
    archive = []
    for raw in input_vectors:
        row = evaluate_exact(repair(raw))
        if row is None:
            raise ValueError("Invalid baseline vector")
        archive.append(row)
    if len({vector_key(r["x"]) for r in archive}) != 100:
        raise ValueError("Baseline must have 100 distinct vectors")
    baseline_hv = float(project_hv(archive))
    print(f"BASELINE VERIFIED | HV={baseline_hv:.12f} | "
          f"SCORE={-10000 * baseline_hv:.8f}", flush=True)

    used = 0
    exact_calls = 0
    tasks_done = 0
    tried = {}
    log = []

    if args.resume:
        st = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if st["version"] != VERSION or st["base_hash"] != base_hash \
                or st["seed"] != args.seed:
            raise ValueError("Checkpoint does not match baseline/seed/version")
        archive = []
        for r in st["archive"]:
            row = evaluate_exact(repair(r["x"]))
            if row is None:
                raise ValueError("Invalid checkpoint vector")
            archive.append(row)
        used, exact_calls, tasks_done = st["used"], st["exact_calls"], st["tasks_done"]
        tried = {tuple(json.loads(k)): v for k, v in st["tried"].items()}
        log = st["log"]
        rng.bit_generator.state = st["rng_state"]
        print(f"RESUMED | used={used} | archive={len(archive)}", flush=True)

    def selected(arch):
        F = np.array([r["f"][:2] for r in arch])
        return [arch[i] for i in best_subset_2d(F, 100)]

    def prune(arch):
        F = np.array([r["f"][:2] for r in arch])
        keep = nondominated(F)
        return [arch[i] for i in keep]

    archive = prune(archive)
    sel = selected(archive)
    sel_F = np.array([r["f"][:2] for r in sel])
    sel_hv = hv2d(sel_F)
    seen = {vector_key(r["x"]) for r in archive}

    def save_ckpt():
        atomic_json(ckpt_path, {
            "version": VERSION, "base_hash": base_hash, "seed": args.seed,
            "used": used, "exact_calls": exact_calls, "tasks_done": tasks_done,
            "archive": archive, "selected_hv": sel_hv,
            "tried": {json.dumps(list(k)): v for k, v in tried.items()},
            "log": log, "rng_state": rng.bit_generator.state,
        })

    def gain_if_added(f):
        """HV gain of the best-100 set if point f were added (exact for 101)."""
        if not (f[0] < R1 and f[1] < R2):
            return 0.0
        F = np.vstack([sel_F, f])
        if len(F) <= 100:
            return hv2d(F) - sel_hv
        nd = nondominated(F)
        P = F[nd]
        if len(P) <= 100:
            return hv2d(P) - sel_hv
        nxt = np.append(P[1:, 0], R1)
        prv = np.insert(P[:-1, 1], 0, R2)
        contrib = (nxt - P[:, 0]) * (prv - P[:, 1])
        return hv2d(P) - contrib.min() - sel_hv

    # ---------------- task generation ----------------
    def structures_from(x):
        S1, P1, F1, S2, P2, F2 = [int(v) for v in x[10:16]]
        out = {(S1, P1, F1, S2, P2, F2)}
        for j, lo, hi in ((0, 4, 10), (1, 2, 10), (3, 4, 10), (4, 2, 10)):
            for dlt in (-2, -1, 1, 2):
                s = [S1, P1, F1, S2, P2, F2]
                s[j] += dlt
                if lo <= s[j] <= hi:
                    out.add(tuple(s))
        for j in (2, 5):
            for fv in range(0, 10):
                s = [S1, P1, F1, S2, P2, F2]
                s[j] = fv
                out.add(tuple(s))
        return out

    type_stats = {"same": [1e-7, 1.0], "change": [1e-7, 1.0]}  # [gain, evals]

    def pick_task():
        # adaptive choice between re-optimising an existing structure and
        # trying a neighbouring structure (gain per evaluation, floor 0.2)
        rs = type_stats["same"][0] / type_stats["same"][1]
        rc = type_stats["change"][0] / type_stats["change"][1]
        p_same = float(np.clip(rs / (rs + rc), 0.2, 0.8))
        want_same = rng.random() < p_same
        cands = []
        for r in sel:
            x = np.asarray(r["x"])
            for s in structures_from(x):
                N1, N2 = s[0] * s[1], s[3] * s[4]
                J2 = (x[4] * N1 + x[9] * N2) / 1e5
                if J2 >= R2:
                    continue
                key = (s, round(float(x[4]), 3), round(float(x[9]), 3))
                n_tried = tried.get(key, 0)
                optimistic = r["f"][0] - 0.002
                g = gain_if_added(np.array([optimistic, J2]))
                same = tuple(int(v) for v in x[10:16]) == s
                if same != want_same:
                    continue
                cands.append((g / (1 + 2 * n_tried) + (1e-6 if same else 0),
                              key, r))
        if not cands:
            return None
        g = np.array([c[0] for c in cands])
        g = np.maximum(g, 0) + 1e-9
        top = np.argsort(-g)[:40]
        p = g[top] / g[top].sum()
        c = cands[int(top[rng.choice(len(top), p=p)])]
        return c[1], c[2]

    # ---------------- main loop ----------------
    t_start = time.time()
    print(f"START | budget={args.evaluations} | archive={len(archive)} | "
          f"HV={sel_hv:.12f}", flush=True)
    # ---------------- phase 0: exact rover re-selection pass ----------------
    if used == 0 and not args.no_rover_pass:
        for r in list(sel):
            if used >= args.evaluations:
                break
            x = repair(r["x"])
            used += 1
            C, dmin = rover_costs(x)
            j1, rs = best_rover_set(C)
            if rs is None or j1 >= r["f"][0] - 1e-12:
                continue
            x[16:20] = sorted(int(v) for v in rs)
            k = vector_key(x)
            if k in seen:
                continue
            seen.add(k)
            exact = evaluate_exact(x)
            exact_calls += 1
            if exact is None or gain_if_added(np.array(exact["f"][:2])) <= 1e-12:
                continue
            archive.append(exact)
            archive = prune(archive)
            sel = selected(archive)
            sel_F = np.array([q["f"][:2] for q in sel])
            old_hv, sel_hv = sel_hv, hv2d(sel_F)
            print(f"ROVER PASS | J1 {r['f'][0]:.6f} -> {exact['f'][0]:.6f} "
                  f"| J2={exact['f'][1]:.5f} | gain={sel_hv - old_hv:.3e} "
                  f"| HV={sel_hv:.12f}", flush=True)
        print(f"ROVER PASS DONE | used={used} | HV={sel_hv:.12f}", flush=True)

    while used < args.evaluations:
        task = pick_task()
        if task is None:
            break
        key, template = task
        struct, _, _ = key
        tried[key] = tried.get(key, 0) + 1
        x0 = np.asarray(template["x"], dtype=float).copy()
        same_struct = tuple(int(v) for v in x0[10:16]) == struct
        x0[[10, 11, 12, 13, 14, 15]] = struct
        lo, hi = lower[ORB], upper[ORB]
        theta0 = (x0[ORB] - lo) / (hi - lo)
        es = CMAES(theta0, args.sigma_same if same_struct else args.sigma_change,
                   rng, popsize=8)
        budget = min(args.task_evals * (1 if same_struct else 2),
                     args.evaluations - used)
        best_task = (np.inf, None)
        task_gain = 0.0
        evals = 0
        first = True
        while evals < budget:
            T = es.ask()
            if first:
                T[0] = theta0          # always score the template itself
                first = False
            vals = []
            for t in T:
                if evals >= budget:
                    vals.append(np.inf)
                    continue
                t = np.clip(t, 0.0, 1.0)
                x = x0.copy()
                x[ORB] = lo + t * (hi - lo)
                x = repair(x)
                evals += 1
                used += 1
                try:
                    C, dmin = rover_costs(x)
                except Exception:
                    vals.append(1e3)
                    continue
                j1, rs = best_rover_set(C)
                if rs is None:
                    vals.append(1e3)
                    continue
                pen = max(0.0, udp._min_sat_dist - dmin) * 0.01
                vals.append(j1 + pen)
                if pen > 0:
                    continue
                x[16:20] = sorted(int(v) for v in rs)
                J2 = (x[4] * x[10] * x[11] + x[9] * x[13] * x[14]) / 1e5
                if j1 < best_task[0]:
                    best_task = (j1, x.copy())
                g = gain_if_added(np.array([j1, J2]))
                k = vector_key(x)
                if g > 1e-12 and k not in seen:
                    seen.add(k)
                    exact = evaluate_exact(x)
                    exact_calls += 1
                    if exact is None:
                        continue
                    g2 = gain_if_added(np.array(exact["f"][:2]))
                    if g2 > 1e-12:
                        archive.append(exact)
                        archive = prune(archive)
                        sel = selected(archive)
                        sel_F = np.array([r["f"][:2] for r in sel])
                        old = sel_hv
                        sel_hv = hv2d(sel_F)
                        task_gain += sel_hv - old
                        print(f"IMPROVED | used={used} | struct={struct} | "
                              f"J1={exact['f'][0]:.6f} J2={exact['f'][1]:.5f} | "
                              f"gain={sel_hv - old:.3e} | HV={sel_hv:.12f}",
                              flush=True)
            es.tell(T[: len(vals)], np.array(vals))
            if es.sigma < 1e-4:
                break
        tasks_done += 1
        ts = type_stats["same" if same_struct else "change"]
        ts[0] += task_gain
        ts[1] += evals
        log.append({"struct": list(struct), "same": bool(same_struct),
                    "evals": evals, "best_j1": float(best_task[0]),
                    "template_j1": float(template["f"][0]),
                    "gain": float(task_gain)})
        print(f"TASK {tasks_done} | struct={struct} | same={same_struct} | "
              f"bestJ1={best_task[0]:.6f} (template {template['f'][0]:.6f}) | "
              f"gain={task_gain:.3e} | used={used}/{args.evaluations} | "
              f"HV={sel_hv:.12f} | {time.time() - t_start:.0f}s", flush=True)
        if tasks_done % args.checkpoint_every == 0:
            save_ckpt()

    save_ckpt()

    # ---------------- final original ESA verification ----------------
    print("FINAL ORIGINAL ESA VERIFICATION", flush=True)
    final = []
    for r in selected(archive):
        e = evaluate_exact(repair(r["x"]))
        if e is None:
            raise RuntimeError("Final verification failed")
        final.append(e)
    # pad to 100 distinct vectors if the non-dominated set is smaller
    if len(final) < 100:
        extra = [r for r in archive if vector_key(r["x"]) not in
                 {vector_key(f["x"]) for f in final}]
        final += extra[: 100 - len(final)]
    if len(final) != 100 or len({vector_key(r["x"]) for r in final}) != 100:
        raise RuntimeError("Final submission must have 100 distinct vectors")
    final_hv = float(project_hv(final))
    print(f"FINAL | baseline={baseline_hv:.12f} | new={final_hv:.12f} | "
          f"SCORE={-10000 * final_hv:.8f} | candidate_evals={used} | "
          f"exact_verifications={exact_calls} | "
          f"time={time.time() - t_start:.0f}s", flush=True)
    atomic_json(args.out / "v12_summary.json", {
        "baseline_hv": baseline_hv, "final_hv": final_hv,
        "candidate_evals": used, "exact_verifications": exact_calls,
        "tasks": tasks_done, "seconds": time.time() - t_start,
        "archive_size": len(archive), "task_log": log,
    })
    if final_hv <= baseline_hv + 1e-12:
        print("NO IMPROVEMENT. Baseline preserved.", flush=True)
        return
    if result_path.exists():
        raise FileExistsError(f"Refusing overwrite: {result_path}")
    out = copy.deepcopy(document)
    obj = out[0] if isinstance(out, list) else out
    obj["decisionVector"] = [r["x"] for r in final]
    with result_path.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"NEW ORIGINAL-VERIFIED RESULT | HV={final_hv:.12f} | {result_path}",
          flush=True)


if __name__ == "__main__":
    main()
