#!/bin/bash
# Phase orchestration for Lab 13 (Git Bash / Linux).  usage: run_all.sh RUN_ID PHASE [JOBS]
#   PHASE: cache | direct | screen | shortlist | blind | oracle | lock-eval
# Each model stage is independent and resumable (existing outputs are reused, never overwritten).
set -euo pipefail
RUN=${1:?run id}; PHASE=${2:?phase}; JOBS=${3:-3}
PY=${PY:-/d/Programs/anaconda_new/envs/py11/python}
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
MODELS=(C3 C3L C1 C2 CR3 CR4 CR5 C1L C2L CR3L CR4L CR5L A1 A2 A3 A6 A7 A8 A9 A10 A11 A1L A2L A3L A6L A7L A8L A9L A10L A11L)
LOG=../../outputs/metric_lab/13_sobol_rotation/$RUN/logs; mkdir -p "$LOG"
split_run () {   # $1 = stage, rest = extra args; round-robin models over JOBS workers
  local stage=$1; shift
  for ((w=0; w<JOBS; w++)); do
    sub=(); for ((i=w; i<${#MODELS[@]}; i+=JOBS)); do sub+=("${MODELS[$i]}"); done
    $PY run.py "$stage" --run-id "$RUN" --model "${sub[@]}" "$@" > "$LOG/${stage}_w$w.log" 2>&1 &
  done
  wait
  grep -l "Traceback" "$LOG/${stage}"_w*.log && { echo "FAILED $stage"; exit 1; } || echo "OK $stage"
}
case $PHASE in
  cache)     $PY run.py prepare --run-id "$RUN"; $PY run.py cache --run-id "$RUN" --arm I; $PY run.py cache --run-id "$RUN" --arm O ;;
  direct)    split_run direct ;;
  screen)    split_run screen ;;
  shortlist) $PY run.py shortlist --run-id "$RUN" --top "${TOP:-6}" ;;
  blind)     split_run blind --budget "${BUDGET:-P}" ;;
  oracle)    split_run oracle-search --budget "${BUDGET:-P}" ;;
  lock-eval) $PY run.py lock --run-id "$RUN" --budget "${BUDGET:-P}"; $PY run.py evaluate --run-id "$RUN"; $PY run.py report --run-id "$RUN" ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
