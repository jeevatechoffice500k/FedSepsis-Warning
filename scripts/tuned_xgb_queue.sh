#!/usr/bin/env bash
# Tuned federated XGBoost: LOSO models (GPU) for seeds 0-2, then ensembles + conformal (CPU).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=logs/tuned_xgb_queue.log
T="--depth 6 --mcw 20 --lam 1 --subsample 1.0 --colsample 0.4 --eta 0.05 --k 10 --neg-ratio 30 --rounds 80 --patience 10"
run() { echo "$(date +%H:%M) start $1" >> $LOG; shift; "$@" >> logs/tuned_xgb_detail.log 2>&1; echo "$(date +%H:%M) end (exit $?)" >> $LOG; }
for s in 0 1 2; do run "loso_xgb_t seed $s" $PY scripts/train_fedxgb.py --mode loso --tag _t --seed $s $T; done
echo "$(date +%H:%M) GPU PART DONE" >> $LOG
run "ensemble s0" $PY scripts/make_ensemble.py --a loso_ --b loso_xgb_t_ --out loso_enst_
run "ensemble s1" $PY scripts/make_ensemble.py --a loso_s1_ --b loso_xgb_t_s1_ --out loso_enst_s1_
run "ensemble s2" $PY scripts/make_ensemble.py --a loso_s2_ --b loso_xgb_t_s2_ --out loso_enst_s2_
run "conformal s0" $PY scripts/conformal_sites.py --smooth min2 --models loso_enst_ --seed 0
run "conformal s1" $PY scripts/conformal_sites.py --smooth min2 --models loso_enst_s1_ --seed 1
run "conformal s2" $PY scripts/conformal_sites.py --smooth min2 --models loso_enst_s2_ --seed 2
echo "$(date +%H:%M) queue finished" >> $LOG
