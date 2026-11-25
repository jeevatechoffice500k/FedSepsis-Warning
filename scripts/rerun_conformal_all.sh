#!/usr/bin/env bash
# Re-run every 6-site conformal study (2-hour rule) after the hierarchical-baseline fix.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=logs/rerun_conformal_all.log
: > $LOG
for pre in loso_ loso_ens_ loso_enst_ loso_fw_; do
  for s in 0 1 2; do
    m=$pre; [ $s -gt 0 ] && m=${pre}s${s}_
    echo "$(date +%H:%M) start $m seed $s" >> $LOG
    $PY scripts/conformal_sites.py --smooth min2 --models $m --seed $s > logs/conformal_rerun_${m}seed$s.log 2>&1
    echo "$(date +%H:%M) end $m (exit $?)" >> $LOG
  done
done
$PY scripts/summarise_conformal_seeds.py > logs/summ.txt 2>&1
$PY scripts/compare_fedweight.py > logs/compare_fedweight.log 2>&1
echo "$(date +%H:%M) all done" >> $LOG
