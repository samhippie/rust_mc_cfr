#!/usr/bin/env bash
# Phase 5, E1: the literature review's suggested experiments, replicated in the lab.
# Each part appends to its own CSV and skips runs the file already holds, so the script
# can be stopped and rerun. `lab` runs below normal priority; JOBS runs at a time.
#
#   E1a  full traversal on Goofspiel variants (review experiment 5, extending Phase 2's
#        league table to a non-poker family)
#   E1b  Li, Chen & Huang's small-budget protocol (experiment 4): external sampling on
#        Kuhn and Leduc, 100 seeds, 10^4 to 1.5x10^6 nodes; Linear and DCFR on several
#        discount clocks, Pluribus-style "discount early, then stop", and Initial
#        Discount MCCFR
#   E1c  plus, DCFR and PCFR+ against plain MCCFR, with and without the predictive
#        baseline, external and outcome sampling (experiments 1 and 2), 30 seeds
#   E1d  the variance probe for each estimator (experiment 2), uniform and warmed up
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
LAB=./target/release/lab
OUT=results
cargo build -j 4 --release --bin lab

run() { "$LAB" run --jobs "$JOBS" "$@" > /dev/null; }

echo "E1a $(date +%T)"
run --games goofspiel:4,goofspiel:5,goofspiel:4:order=random,goofspiel:4:info=winners,goofspiel:4:payoff=points \
    --algos cfr,linear,dcfr,plus,plus/delay:100,pcfr+,dcfr+,pdcfr+,hs-dcfr:30,hs-pcfr+:30,mmd:1:1 \
    --est full --steps 10000 --out $OUT/e1a-full.csv

echo "E1b $(date +%T)"
li() { run --games kuhn,leduc --est es --seeds 1-100 --touches 1500000 --first 10000 --points 8 --out $OUT/e1b-li.csv "$@"; }
li --algos cfr,plus --batch 1
li --algos linear,dcfr --batch 1,100,nodes:10000,nodes:100000,nodes:3000/stop:40,nodes:10000/stop:40
li --algos cfr/initial:0.1 --batch nodes:10000,nodes:100000

echo "E1d $(date +%T)"
for warm in 0 1000000; do
    "$LAB" probe --jobs "$JOBS" --games kuhn,leduc,liars-dice:4,goofspiel:4 --algos cfr \
        --est es/zero,es/predict,os/zero,os/predict,cs/zero,cs/predict --seeds 1-3 \
        --warm $warm --samples 1000000 --out $OUT/e1d-probe.csv > /dev/null
done

echo "E1c $(date +%T)"
base() { run --est es,es/predict,os,os/predict --seeds 1-30 --out $OUT/e1c-baselines.csv "$@"; }
for game in leduc:300000000 liars-dice:4:300000000 goofspiel:4:100000000; do
    name=${game%:*}; touches=${game##*:}
    base --games "$name" --touches "$touches" --algos cfr --batch 1
    base --games "$name" --touches "$touches" --algos linear,dcfr,plus,pcfr+,pdcfr+ --batch 1,1000
done
echo "done $(date +%T)"
