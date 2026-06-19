#!/usr/bin/env bash
set -euo pipefail

NS3_ROOT="${NS3_ROOT:-$PWD}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/data/ns3_traces/high}"

if [[ ! -x "$NS3_ROOT/ns3" ]]; then
  echo "Run this script from an ns-3 root directory or set NS3_ROOT=/path/to/ns-3." >&2
  exit 1
fi

mkdir -p "$NS3_ROOT/scratch" "$OUT_ROOT"
cp "$PROJECT_ROOT/ns3/scratch/uav-gwm-dataset.cc" "$NS3_ROOT/scratch/uav-gwm-dataset.cc"
"$NS3_ROOT/ns3" build uav-gwm-dataset
SIM_BIN="$(find "$NS3_ROOT/build/scratch" -maxdepth 1 -type f -executable -name '*uav-gwm-dataset*' | head -n 1)"
if [[ -z "$SIM_BIN" ]]; then
  echo "Could not find compiled uav-gwm-dataset executable under $NS3_ROOT/build/scratch." >&2
  exit 1
fi

for seed in 420 421 422; do
  out_dir="$OUT_ROOT/seed_$seed"
  mkdir -p "$out_dir"
  "$SIM_BIN" \
    --seed=$seed \
    --nUavs=20 \
    --nFlows=6 \
    --simTime=620 \
    --sampleInterval=1.0 \
    --width=1500 \
    --height=1500 \
    --altitude=100 \
    --speedMin=16 \
    --speedMax=28 \
    --radius=300 \
    --packetRate=2.5 \
    --packetSize=1024 \
    --pdrThreshold=0.35 \
    --outDir="$out_dir"
done

python "$PROJECT_ROOT/data/validate_ns3_trace.py" \
  "$OUT_ROOT/seed_420" "$OUT_ROOT/seed_421" "$OUT_ROOT/seed_422" \
  --output "$OUT_ROOT/trace_validation.csv"
