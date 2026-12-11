#!/usr/bin/env bash
# Reproduces the full benchmark after 01_build_cohort.py and the hyper-parameter search (IDS_HPONLY=1 python 02_main.py 0).
cd "$(dirname "$0")"; mkdir -p logs
export IDS_THREADS=4
for s in 0 1 2 3 4; do python 02_main.py $s > logs/main_s$s.log 2>&1 & done; wait
for s in 0 1 2 3 4; do python 03_lofo.py $s > logs/lofo_s$s.log 2>&1 & done; wait
for s in 0 1 2 3 4; do python 04_sens.py $s > logs/sens_s$s.log 2>&1 & done; wait
python 05_resources.py > logs/resources.log 2>&1
echo ALL_DONE > logs/done.flag
