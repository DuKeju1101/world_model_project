#!/usr/bin/env bash
set -euo pipefail

NS3_ROOT="${NS3_ROOT:-/home/dkj/ns-3-dev}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/data/ns3_native_aodv}"
SEED_START="${SEED_START:-430}"
SEED_END="${SEED_END:-449}"
PHY_TX_POWER_DBM="${PHY_TX_POWER_DBM:-26}"

cp "$PROJECT_ROOT/ns3/scratch/uav-gwm-dataset.cc" "$NS3_ROOT/scratch/uav-gwm-dataset.cc"
cd "$NS3_ROOT"
./ns3 build uav-gwm-dataset
SIM_BIN="$(find "$NS3_ROOT/build/scratch" -maxdepth 1 -type f -executable -name '*uav-gwm-dataset*' | head -n 1)"
test -n "$SIM_BIN"

run_scenario() {
  local name="$1" speed_min="$2" speed_max="$3" flows="$4" rate="$5"
  for seed in $(seq "$SEED_START" "$SEED_END"); do
    local out_dir="$OUT_ROOT/$name/seed_$seed"
    mkdir -p "$out_dir"
    "$SIM_BIN" \
      --seed="$seed" --nUavs=20 --nFlows="$flows" --simTime=240 \
      --sampleInterval=1.0 --width=1500 --height=1500 --altitude=100 \
      --speedMin="$speed_min" --speedMax="$speed_max" --radius=450 \
      --txPowerDbm="$PHY_TX_POWER_DBM" --packetRate="$rate" --packetSize=1024 \
      --pdrThreshold=0.60 --outDir="$out_dir"
  done
}

run_scenario calibrated 16 28 6 2.5
run_scenario high_mobility 24 38 6 2.5
run_scenario traffic_stress 16 28 10 4.0
