#!/bin/bash
# diversity rounds: each island starts from the best front with one f2 band replaced by pool alternatives
cd /tmp/repo/r
export PYTHONPATH=/tmp/shim OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
B=$1; R0=$3
for ((r=R0; r<R0+$2; r++)); do
  if [ $r -gt $R0 ]; then
    i=1; for band in "0.85 1.4" "0.5 0.85" "0.2 0.5" "0.07 0.2"; do python /tmp/work/banddrop.py $B $band /tmp/gs/band$i.json >> /tmp/gs/band.log 2>&1 & i=$((i+1)); done; wait
  fi
  for s in 1 2 3 4; do
    seed=$((r*10+s))
    python experiments/hv_tools/pls_hv_fast_v10.py --base /tmp/gs/band$s.json --out /tmp/runs/bd${r}_s$seed --evaluations 30000 --seed $seed --checkpoint-every 1000 $( [ -f /tmp/runs/bd${r}_s$seed/pls_v10_checkpoint.json ] && echo --resume ) > /tmp/runs/bd${r}_s$seed.log 2>&1 &
  done
  wait
  for s in 1 2 3 4; do
    seed=$((r*10+s)); f=/tmp/runs/bd${r}_s$seed/pls_improved_submission.json
    [ -f $f ] && python /tmp/work/addpool.py $f /tmp/gs/pool/v13_worker_bd${r}_$seed.jsonl > /dev/null 2>&1
  done
  out=$(python experiments/hv_tools/phase_search_v13.py merge --base $B --out /tmp/gs/pool --eta-scales 2>&1 | grep WROTE | awk '{print $2}')
  [ -n "$out" ] && B=$out
  echo "BAND ROUND $r done | base=$B" >> /tmp/gs/cycle.log
  cp $B /mnt/project-files/v13/ 2>/dev/null
done
