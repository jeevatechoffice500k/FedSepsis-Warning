#!/usr/bin/env bash
# Overnight GPU queue (2026-11-23 -> 24): seeds 1-2 for hospital-level models and DP.
# Each job starts only if its estimated time fits before the 08:00 deadline.
# Usage: bash scripts/overnight_queue.sh   (from the project root)
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
P=.venv/Scripts/python.exe
DEADLINE=$(date -d "tomorrow 07:55" +%s)
[ "$(date +%H)" -lt 8 ] && DEADLINE=$(date -d "today 07:55" +%s)
LOG=logs/overnight_queue.log

job() {   # job <minutes needed> <name> <command...>
  local need=$1 name=$2; shift 2
  if [ -d "experiments/$name" ] && ls "experiments/$name"/scores_cal_test.parquet >/dev/null 2>&1; then
    echo "$(date +%H:%M) skip $name (already done)" >> $LOG; return; fi
  if [ $(( $(date +%s) + need * 60 )) -gt "$DEADLINE" ]; then
    echo "$(date +%H:%M) skip $name (needs ${need} min, not enough time)" >> $LOG; return; fi
  echo "$(date +%H:%M) start $name" >> $LOG
  "$@" > "logs/$name.log" 2>&1
  echo "$(date +%H:%M) end $name (exit $?)" >> $LOG
}

# wait for the running LOSO seed pipeline (last file it writes), at most until 21:30
until [ -f results/conformal_sites_min2_loso_ens_s2_seed2.csv ] || [ "$(date +%H%M)" -ge 2130 ]; do sleep 60; done

for s in 1 2; do
  job 4  local_A_v2_s$s  $P scripts/train_central_v2.py --name local_A_v2_s$s --train A --seed $s
  job 4  local_B_v2_s$s  $P scripts/train_central_v2.py --name local_B_v2_s$s --train B --seed $s
  job 3  fedxgb_s$s      $P scripts/train_fedxgb.py --mode hospitals --seed $s
  job 35 fedavg_s$s      $P scripts/run_federated.py --name fedavg_s$s --rounds 12 --seed $s
  job 30 fedprox_mu0.01_s$s $P scripts/run_federated.py --name fedprox_mu0.01_s$s --strategy fedprox --mu 0.01 --rounds 12 --seed $s
done
for s in 0; do
  job 4  local_A_v2_s$s  $P scripts/train_central_v2.py --name local_A_v2_s$s --train A --seed $s
  job 4  local_B_v2_s$s  $P scripts/train_central_v2.py --name local_B_v2_s$s --train B --seed $s
done
for s in 1 2; do
  for e in 8 3 1; do
    job 50 dpt_eps${e}_b1024_lr3e-3_r12_s$s $P scripts/run_federated.py --name dpt_eps${e}_b1024_lr3e-3_r12_s$s \
      --dp --epsilon $e --batch_patients 1024 --local_steps 40 --lr 3e-3 --rounds 12 --seed $s
  done
done
for s in 1 2; do
  job 90 dpt_eps8_b1024_lr3e-3_r24_s$s $P scripts/run_federated.py --name dpt_eps8_b1024_lr3e-3_r24_s$s \
    --dp --epsilon 8 --batch_patients 1024 --local_steps 40 --lr 3e-3 --rounds 24 --seed $s
done
echo "$(date +%H:%M) queue finished" >> $LOG
