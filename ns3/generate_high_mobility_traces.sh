#!/usr/bin/env bash
set -euo pipefail

NS3="${NS3:-/home/dkj/ns-3-dev}"
OUT="${OUT:-/mnt/c/Users/35113/Documents/Codex/2026-06-09/files-mentioned-by-the-user-gwm/work/gwm_routing/data/ns3_traces/high_mobility}"
BIN="$NS3/build/scratch/ns3-dev-uav-gwm-dataset-default"

if [[ ! -x "$BIN" ]]; then
  cd "$NS3"
  ./ns3 build uav-gwm-dataset
fi

for seed in 420 421 422 423 424 425 426 427 428 429; do
  out_dir="$OUT/seed_$seed"
  mkdir -p "$out_dir"
  "$BIN" \
    --seed="$seed" \
    --nUavs=20 \
    --nFlows=6 \
    --simTime=620 \
    --sampleInterval=1.0 \
    --width=1500 \
    --height=1500 \
    --altitude=100 \
    --speedMin=24 \
    --speedMax=38 \
    --radius=450 \
    --txPowerDbm=40 \
    --packetRate=2.5 \
    --packetSize=1024 \
    --pdrThreshold=0.60 \
    --outDir="$out_dir"
done
