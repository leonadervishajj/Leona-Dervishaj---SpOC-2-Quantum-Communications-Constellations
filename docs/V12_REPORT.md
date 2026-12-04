# V12 – Structural CMA-ES with exact rover selection

## 1. HV discrepancy (commit 8879b88)

File: `results/pls_v10_100000_seed_808080/pls_improved_submission.json`
(branch `feature/pls-v10-aggressive`, commit `8879b88`), SHA-256
`f5a9ad2ad31ac499af3fabbce7d3d70f8b7494ba86929d770a554ffc37165162`.

| Method | HV |
|---|---|
| `experiments.map_elites_esa.hv` (pygmo) with original `udp.fitness` | 0.641156661942339 |
| `pygmo.hypervolume(...).compute([1.2, 1.4])` | 0.641156661942339 |
| official `constellation.combine_scores` | −6411.56661942339 |

The commit message says 0.641566619420: the same digits with one "1" missing
(0.641**1**56661942). With the same environment, the three earlier commits
match to all 12 digits:

| Commit | Message | Recomputed |
|---|---|---|
| 83e1f54 | V9 0.640659708300 | 0.6406597083002317 |
| 2e446e0 | V10 0.640745407064 | 0.6407454070644804 |
| 7c7eba1 | V10 0.640766260277 | 0.6407662602773361 |

Check it yourself:
`python experiments\hv_tools\verify_submission_hv.py results\pls_v10_100000_seed_808080\pls_improved_submission.json`

## 2. What V12 does

`experiments/hv_tools/struct_cma_v12.py` (independent; V10 is not modified):

1. **Exact rover selection.** One graph build with all 100 rovers gives each
   rover's cost; the best feasible 4-set (3000 km) is picked exactly.
   Prediction = original `udp.fitness` J1 to ≤ 1e-16 (tested on 12 front points), ~7× faster.
2. **Phase 0, rover pass:** re-select rovers for each of the 100 points (100 evaluations).
3. **Structural CMA-ES:** for the structure of a front point (or a neighbour:
   S/P ±1/±2, any F), optimise the 8 orbital parameters with CMA-ES; rovers re-picked exactly every evaluation.
   Task choice is adaptive between "same structure" and "new structure".
4. Unbounded non-dominated archive + exact 2D DP selection of the 100 points.
5. Every accepted point is re-evaluated with the original, unpatched `udp.fitness`;
   final 100/100 verification; no file is ever overwritten (`open(..., "x")`);
   checkpoint writes retry on Windows/OneDrive file locks.

## 3. Controlled comparison

Same baseline (8879b88 file, HV 0.641156661942), 5000 candidate evaluations, seeds 1–3.

| Version | seed 1 | seed 2 | seed 3 | Mean gain |
|---|---|---|---|---|
| V10 | +5.71e-6 | +2.15e-6 | +2.33e-6 | +3.40e-6 |
| V12 `--no-rover-pass` | +1.78e-5 | +9.25e-6 | 0 | +9.01e-6 |
| V12 | +2.79e-5 | +2.79e-5 | +2.79e-5 | **+2.79e-5** |
| V12, then V10 5000 (extra gain) | +4.11e-6 | +1.74e-6 | +1.58e-6 | +2.48e-6 |

Best verified result: `results/v12_then_v10_5000_seed_1/pls_improved_submission.json`,
**HV = 0.641188637363** (+3.20e-5 over the baseline).

Findings:
* All of V12's gain comes from exact rover selection: 15 front points (J2 0.11–0.65) had a better
  feasible rover set. +2.79e-5 in 100 evaluations, about 8× V10's average gain in 5000.
* **Structural CMA-ES gave no gain.** Neighbouring structures end 0.005–0.017 worse in J1 than
  their template, even after 192 CMA-ES evaluations. The structures on the current front are
  strong local optima; a new structure would need a global search (many starts, larger budget).
* The gains are additive: V10 still finds small improvements after V12.
* Neither method moves the HV materially toward 0.646 (+0.0048 is still missing).

## 4. Reproduce (Windows, Miniforge Prompt, repo root)

```
conda activate esa-project
python experiments\hv_tools\struct_cma_v12.py --base results\pls_v10_100000_seed_808080\pls_improved_submission.json --out C:\esa_runs\v12_s1 --evaluations 5000 --seed 1
python experiments\hv_tools\pls_hv_fast_v10.py --base results\pls_v10_100000_seed_808080\pls_improved_submission.json --out C:\esa_runs\v10_s1 --evaluations 5000 --seed 1
```

Use an output folder outside OneDrive to avoid WinError 32.
The runs here were on Linux with a minimal pykep shim (pykep 2.x constants); the verification table above shows it reproduces earlier verified results exactly.
