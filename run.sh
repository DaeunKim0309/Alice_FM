#!/usr/bin/env bash
# Entry point. Paths and hardware settings come from config.sh (copy config.example.sh).
#   ./run.sh setup     clone the FM4NPP code (pinned commit) and build the C FPS library
#   ./run.sh check     preflight: Python packages, GPUs, raw files, disk space, CPU cores
#   ./run.sh smoke     small dataset + the whole chain on it (~30-60 min); run this first
#   ./run.sh prepare   build the full dataset (alice_full, alice_full_mc17) from the raw ROOT files
#   ./run.sh start     start the scaling grid in the background (resumes if it was stopped)
#   ./run.sh status    jobs, GPUs, progress
#   ./run.sh stop      stop everything cleanly (training jobs save last.pt; start resumes them)
#   ./run.sh report    write the scaling report from what has finished
#   ./run.sh all       prepare, then start
# start/status/stop/report act on GRID=plan/scaling.json, TAG=scaling, DATASET=alice_full; set them in config.sh
# or on the command line (TAG=mygrid GRID=plan/mygrid.json ./run.sh start) to run another grid.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
CONFIG="${CONFIG:-$REPO_DIR/config.sh}"
if [ ! -f "$CONFIG" ]; then
    echo "No config: cp config.example.sh config.sh and edit the paths (or set CONFIG=/path/to/config.sh)"; exit 1
fi
# shellcheck disable=SC1090
source "$CONFIG"
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$REPO_DIR/$1" ;; esac; }
: "${PYTHON:?set PYTHON in config.sh}"; : "${PYTHON_ROOT:=$PYTHON}"
: "${FM4NPP_DIR:=third_party/PP_collision}"; : "${GPUS:=0}"; : "${WORKERS:=16}"; : "${PREP_WORKERS:=16}"; : "${TOKENS:=128000}"
ALICE_RAW="$(abspath "${ALICE_RAW:?set ALICE_RAW}")"; DATA_DIR="$(abspath "${DATA_DIR:?set DATA_DIR}")"
RUNS_DIR="$(abspath "${RUNS_DIR:?set RUNS_DIR}")"; FM4NPP_DIR="$(abspath "$FM4NPP_DIR")"
export PYTHON PYTHON_ROOT ALICE_RAW DATA_DIR RUNS_DIR FM4NPP_DIR GPUS WORKERS PREP_WORKERS TOKENS
FM4NPP_URL=https://github.com/FM4NPP/PP_collision.git
FM4NPP_COMMIT=863cb28ad798d4753569737563a754cb2a0e6284
DATASET="${DATASET:-alice_full}"     # start/status/stop/report: dataset, grid and tag (override for another grid)
GRID="${GRID:-plan/scaling.json}"
TAG="${TAG:-scaling}"
MINI=alice_mini
MINI_LIMIT=pretrain=3000,pretrain_val=300,adapter_train=1500,adapter_val=300,test=300
GPU_LIST="$(echo "$GPUS" | tr -s ' ' ',')"

say() { echo "[$(date '+%F %T')] $*"; }
has_key() { "$PYTHON" -c "import json,sys; sys.exit(0 if '$2' in json.load(open('$1')) else 1)"; }

prepare_dataset() {   # $1 name, $2 extra extract args
    local out="$DATA_DIR/$1"
    if [ ! -f "$out/manifest.json" ]; then
        say "extract -> $out"; "$PYTHON_ROOT" src/prepare_data.py extract plan "$ALICE_RAW" "$out" --workers "$PREP_WORKERS" ${2:-}
    fi
    if has_key "$out/manifest.json" codes_pending_from; then
        say "Hilbert codes on GPUs $GPU_LIST"; "$PYTHON" src/prepare_data.py codes "$out" --gpus "$GPU_LIST"
    fi
    if [ ! -f "${out}_mc17/manifest.json" ]; then
        say "mc17 ground-truth view -> ${out}_mc17"; "$PYTHON" src/prepare_data.py mc17 "$out" "${out}_mc17" --workers 8
    fi
    if ! has_key "$out/manifest.json" verified_at; then
        say "verify $out"; "$PYTHON" src/prepare_data.py verify "$out"
    fi
    say "dataset ready: $out"
}

scheduler_pid() {
    local f="$RUNS_DIR/$TAG/scheduler.pid"
    if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then cat "$f"; fi
}

case "${1:-}" in
setup)
    if [ ! -d "$FM4NPP_DIR/train/downstream" ]; then
        say "cloning $FM4NPP_URL -> $FM4NPP_DIR"
        git clone "$FM4NPP_URL" "$FM4NPP_DIR"; git -C "$FM4NPP_DIR" checkout -q "$FM4NPP_COMMIT"
    fi
    say "FM4NPP at $(git -C "$FM4NPP_DIR" rev-parse HEAD 2>/dev/null || echo 'unknown commit') (expected $FM4NPP_COMMIT)"
    "$PYTHON" -c "import sys; sys.path.insert(0, 'src'); from alice_common import _lib; _lib(); print('C FPS library built: src/build/libfps.so')"
    ;;
check)
    "$PYTHON" src/preflight.py
    ;;
smoke)
    prepare_dataset "$MINI" "--limit $MINI_LIMIT"
    mkdir -p "$RUNS_DIR/smoke"
    say "smoke grid on $MINI (GPUs $GPUS); log $RUNS_DIR/smoke/scheduler.log"
    "$PYTHON" src/scheduler.py plan/smoke.json smoke "$MINI"
    say "smoke finished; report: $RUNS_DIR/smoke/report/report.md"
    ;;
prepare)
    prepare_dataset "$DATASET"
    ;;
start)
    if [ -n "$(scheduler_pid)" ]; then echo "scheduler already running (pid $(scheduler_pid))"; exit 1; fi
    [ -f "$DATA_DIR/${DATASET}_mc17/manifest.json" ] || { echo "dataset not ready: ./run.sh prepare first"; exit 1; }
    mkdir -p "$RUNS_DIR/$TAG"
    nohup setsid "$PYTHON" src/scheduler.py "$GRID" "$TAG" "$DATASET" >> "$RUNS_DIR/$TAG/scheduler.out" 2>&1 < /dev/null &
    echo $! > "$RUNS_DIR/$TAG/scheduler.pid"
    say "scheduler started (pid $!, grid $GRID, tag $TAG); ./run.sh status | log $RUNS_DIR/$TAG/scheduler.log"
    ;;
status)
    "$PYTHON" src/scheduler.py --status "$RUNS_DIR/$TAG"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    ;;
stop)
    pid="$(scheduler_pid)"; [ -n "$pid" ] || { echo "scheduler not running"; exit 0; }
    kill -TERM "$pid"; say "SIGTERM sent to scheduler $pid; jobs save last.pt and stop (can take minutes). ./run.sh start resumes."
    ;;
report)
    py="$PYTHON"; "$py" -c 'import matplotlib' 2>/dev/null || ! "$PYTHON_ROOT" -c 'import matplotlib' 2>/dev/null || py="$PYTHON_ROOT"
    "$py" src/report.py "$RUNS_DIR/${2:-$TAG}"
    ;;
all)
    prepare_dataset "$DATASET"; "$0" start
    ;;
*)
    sed -n '2,12p' "$0"; exit 1
    ;;
esac
