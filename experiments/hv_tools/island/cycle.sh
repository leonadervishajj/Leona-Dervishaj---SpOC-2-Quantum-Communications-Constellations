#!/bin/bash
# island-model loop: start from $1 (base json), rounds $2, first round number $3
cd /tmp/repo/r
export PYTHONPATH=/tmp/shim OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
B=$1; R0=$3
for ((r=R0; r<R0+$2; r++)); do
  for s in 1 2 3 4; do
    seed=$((r*10+s))
    python experiments/hv_tools/pls_hv_fast_v10.py --base $B --out /tmp/runs/isl${r}_s$seed --evaluations 30000 --seed $seed --checkpoint-every 1000 $( [ -f /tmp/runs/isl${r}_s$seed/pls_v10_checkpoint.json ] && echo --resume ) > /tmp/runs/isl${r}_s$seed.log 2>&1 &
  done
  wait
  best=""; bhv=0
  for s in 1 2 3 4; do
    seed=$((r*10+s)); f=/tmp/runs/isl${r}_s$seed/pls_improved_submission.json
    [ -f $f ] || continue
    python /tmp/work/addpool.py $f /tmp/gs/pool/v13_worker_r${r}_$seed.jsonl > /dev/null 2>&1
    h=$(grep -o "new=[0-9.]*" /tmp/runs/isl${r}_s$seed.log | tail -1 | cut -d= -f2)
    if python3 -c "import sys; sys.exit(0 if float('$h')>float('$bhv') else 1)"; then bhv=$h; best=$f; fi
  done
  [ -z "$best" ] && best=$B
  out=$(python experiments/hv_tools/phase_search_v13.py merge --base $best --out /tmp/gs/pool --eta-scales 2>&1 | grep WROTE | awk '{print $2}')
  [ -n "$out" ] && B=$out || B=$best
  echo "ROUND $r done | base=$B" >> /tmp/gs/cycle.log
  cp $B /mnt/project-files/v13/ 2>/dev/null
done
