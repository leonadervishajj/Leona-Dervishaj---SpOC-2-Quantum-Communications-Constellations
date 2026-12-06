"""V13c: deep tuning of the best V13/V13b candidates (real evaluations).

Reads all v13_worker*.jsonl in --out, takes every candidate within --margin of
the base front at its J2 (best per structure), runs a longer hill-climb
(geometry_scan_v13b.tune) and appends results as v13_worker2xx.jsonl.
"""
import argparse, glob, json, time
from pathlib import Path
import numpy as np
from geometry_scan_v13b import tune
import phase_search_v13 as v13
from phase_search_v13 import udp

ap = argparse.ArgumentParser()
ap.add_argument("--base", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--nworkers", type=int, default=1)
ap.add_argument("--margin", type=float, default=0.002)
ap.add_argument("--evals", type=int, default=4000)
ap.add_argument("--hours", type=float, default=1.0)
args = ap.parse_args()
rng = np.random.default_rng(424242 + args.worker)
_, X = v13.load_front(args.base)
F = np.asarray([udp.fitness(x.tolist())[:2] for x in X])
h = lambda J2: F[F[:, 1] <= J2 + 1e-12, 0].min() if (F[:, 1] <= J2 + 1e-12).any() else 1.2
done = set()
log = open(args.out / f"v13_worker{200 + args.worker}.jsonl", "a", encoding="utf-8")
t_end = time.time() + args.hours * 3600
while time.time() < t_end:
    cands = {}
    for p in glob.glob(str(args.out / "v13_worker*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            key = tuple(int(t) for t in r["x"][10:16])
            m = r["J1"] - h(r["J2"])
            if m < args.margin and (key not in cands or r["J1"] < cands[key]["J1"]):
                cands[key] = r
    todo = sorted(cands.values(), key=lambda r: r["J1"] - h(r["J2"]))
    if all((tuple(int(t) for t in r["x"][10:16]), round(r["J1"], 7)) in done for r in todo):
        time.sleep(30)
    for r in todo:
        key = (tuple(int(t) for t in r["x"][10:16]), round(r["J1"], 7))
        if key in done or hash(key[0]) % args.nworkers != args.worker:
            continue
        if time.time() > t_end:
            break
        done.add(key)
        x = np.asarray(r["x"], float)
        t0 = time.time()
        j, y = tune(x, r["J1"], args.evals, rng)
        log.write(json.dumps({"x": y.tolist(), "J1": float(j), "J2": r["J2"],
                              "front": float(h(r["J2"])), "stage": 4}) + "\n")
        log.flush()
        print(f"DEEP | struct={key[0]} J2={r['J2']:.2f} | {r['J1']:.5f} -> {j:.5f} | front {h(r['J2']):.5f} | {time.time()-t0:.0f}s", flush=True)
