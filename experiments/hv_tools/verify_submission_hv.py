"""Verify a submission's hypervolume with full precision.

Usage (from the repository root):
    python experiments/hv_tools/verify_submission_hv.py results/.../pls_improved_submission.json

Prints the file's SHA-256, checks 100 distinct feasible vectors with the
original ESA udp.fitness (no fast engine), and the HV from
experiments.map_elites_esa.hv (pygmo), pygmo directly, and the official
constellation.combine_scores.
"""
import hashlib
import json
import sys

import numpy as np
import pygmo as pg

from common import udp
from experiments.map_elites_esa import hv as project_hv
from constellation import combine_scores

path = sys.argv[1]
raw = open(path, "rb").read()
print("file   :", path)
print("sha256 :", hashlib.sha256(raw).hexdigest())
doc = json.loads(raw)
obj = doc[0] if isinstance(doc, list) else doc
X = obj["decisionVector"]
F = [list(map(float, udp.fitness(x))) for x in X]
print("vectors:", len(X), "| distinct:", len({tuple(x) for x in X}),
      "| feasible:", sum(f[2] <= 0 and f[3] <= 0 for f in F))
rows = [{"x": x, "f": f} for x, f in zip(X, F)]
h1 = project_hv(rows)
h2 = pg.hypervolume([f[:2] for f in F]).compute([1.2, 1.4])
print("map_elites_esa.hv repr:", repr(h1), "| .12f:", f"{h1:.12f}")
print("pygmo direct      repr:", repr(h2), "| .12f:", f"{h2:.12f}")
print("combine_scores (official score):", repr(combine_scores(F)))
