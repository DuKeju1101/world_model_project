#!/usr/bin/env bash
set -euo pipefail

NS3_ROOT="${NS3_ROOT:-$PWD}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/data/ns3_traces}"
PYTHON="${PYTHON:-python3}"
SEED_START="${SEED_START:-420}"
SEED_END="${SEED_END:-449}"

if [[ ! -x "$NS3_ROOT/ns3" ]]; then
  echo "Set NS3_ROOT to an ns-3 source tree containing the ns3 launcher." >&2
  exit 1
fi

mkdir -p "$NS3_ROOT/scratch" "$OUT_ROOT"
cp "$PROJECT_ROOT/ns3/scratch/uav-gwm-dataset.cc" "$NS3_ROOT/scratch/uav-gwm-dataset.cc"
"$NS3_ROOT/ns3" build uav-gwm-dataset
SIM_BIN="$(find "$NS3_ROOT/build/scratch" -maxdepth 1 -type f -executable -name '*uav-gwm-dataset*' | head -n 1)"
if [[ -z "$SIM_BIN" ]]; then
  echo "Could not find the compiled uav-gwm-dataset executable." >&2
  exit 1
fi

generate_scenario() {
  local name="$1" speed_min="$2" speed_max="$3" flows="$4" rate="$5"
  local scenario_root="$OUT_ROOT/$name"
  local validation_inputs=()
  mkdir -p "$scenario_root"
  for seed in $(seq "$SEED_START" "$SEED_END"); do
    local out_dir="$scenario_root/seed_$seed"
    mkdir -p "$out_dir"
    "$SIM_BIN" \
      --seed="$seed" --nUavs=20 --nFlows="$flows" --simTime=620 \
      --sampleInterval=1.0 --width=1500 --height=1500 --altitude=100 \
      --speedMin="$speed_min" --speedMax="$speed_max" --radius=450 \
      --txPowerDbm=40 --packetRate="$rate" --packetSize=1024 \
      --pdrThreshold=0.60 --outDir="$out_dir"
    validation_inputs+=("$out_dir")
  done
  "$PYTHON" "$PROJECT_ROOT/data/validate_ns3_trace.py" \
    "${validation_inputs[@]}" --output "$scenario_root/trace_validation.csv"
}

generate_scenario calibrated 16 28 6 2.5
generate_scenario high_mobility 24 38 6 2.5
# Directory name is retained for compatibility with finalized configuration files.
generate_scenario traffic_stress 16 28 10 4.0
