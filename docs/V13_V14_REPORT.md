# V13 / V14 report: phase-aware search, island model, band diversity

Branch: `feature/struct-cma-v12`. V10 (`pls_hv_fast_v10.py`) is unchanged. All earlier
results, checkpoints and submissions are untouched; new outputs live in new folders only.

## Result

| stage | HV | official score |
|---|---|---|
| V10 verified start (commit 8879b88) | 0.641566619420 | -6415.67 |
| V13 phase scan + first V10 polish | 0.643665315422 | -6436.65 |
| island model, round 8 | 0.645659624136 | -6456.60 |
| island model, round 14 (goal 0.646 passed) | 0.646123366893 | -6461.23 |
| island model, round 20 (plateau) | 0.646485229999 | -6464.85 |
| band diversity rounds 1-6 | 0.646559147817 | -6465.59 |
| band diversity rounds 7-16 (above 1st place -6466.65) | 0.646746566405 | -6467.47 |

The final file is `results/v15_final/v13_submission_hv_0.646746566405.json` (the earlier `results/v13_final/` file is kept as a fallback). It has 100 distinct, feasible vectors
and was checked with `experiments/hv_tools/verify_submission_hv.py`: the project HV,
pygmo and the official `combine_scores` agree to the last digit.

## What worked

1. **Exact rover separability (V12).** All 100 rovers sit in one graph; the cost of each
   rover is computed once and the best feasible set of 4 is chosen exactly.
   This matches the original evaluator to 1e-16.
2. **Phase map (V13, `phase_search_v13.py`).** A tiny change in the semi-major axis acts as
   an along-track phase shift that grows with the epoch. A G x G phase grid plus a lattice
   scan finds near-optimal phases for any structure. `da_for_phase` turns a phase back into
   a change in a. This gave new, original constellation families that beat the old front at
   high N.
3. **Island model (`island/cycle.sh`).** In each round, 3 or 4 V10 runs of 30k evaluations
   start from the best front. Their outputs go into a pool, and an exact 2-D DP picks the
   HV-optimal 100 from the pool (`phase_search_v13.py merge`). Every candidate is re-scored
   with the original `udp.fitness`. All rounds resume from checkpoints after a restart.
4. **Band diversity (`island/banddrop.py`, `island/bandcycle.sh`).** When the islands reached
   a plateau, each island instead starts from the best front with one f2 band (head, upper
   middle, lower middle, tail) replaced by pool alternatives of other structures. The merge
   always uses the true best front as its base, so the record can never get worse.

## What did not work (kept for the record)

* Structural CMA-ES (V12): it gives nothing beyond the gain from rover selection.
* Low-N scans (N 18-50): they ended 0.005-0.02 worse than the front.
* V14 whole-curve search (`curve_search_v14.py`). About 60 of the 100 points share one
  geometry and differ only in eta. V14 scores a geometry by its full eta1 x eta2 curve; it
  is exact and 24x faster, but gained only +2e-6.
* Head polish (`head_polish_v14.py`) and head swap: high-N heads (N 121-139) reached
  0.71902 but not the 0.71870 of the polished 81/36 head.

## Originality

Every vector comes from this project's own runs. The starting point was Aurela's verified
V10 front, and the search used her own code plus the new tools above. No outside solution
was used. The structures in the final front (for example 9x9/1 + 9x4/4 at the head and
4x2 + 5x2 in the tail, with their phases and eta levels) are the result of this search.

## How to reproduce (Linux / Kaggle)

```
bash experiments/hv_tools/island/cycle.sh <best.json> <rounds> <first_round>
bash experiments/hv_tools/island/bandcycle.sh <best.json> <rounds> <first_round>
python experiments/hv_tools/verify_submission_hv.py results/v15_final/v13_submission_hv_0.646746566405.json
```

Note: the island scripts use the Linux scratch paths `/tmp/gs/pool` and `/tmp/runs`, and
`PYTHONPATH=/tmp/shim` for the pykep shim. Change them to local folders before running
them anywhere else.

## V15 additions

* `tail_scan_v15.py`: 660 new small families (16-26 satellites) for the shared tail geometry.
  The best reached J1 0.7535 at eta 1000, against 0.7495 for the polished tail: no gain.
* `tail_cma_v15.py`: CMA-ES with tiny steps on the tail geometry, scored by the exact whole curve: no gain.
* Band diversity rounds 7-16 gave the jump from -6465.59 to -6467.47.
