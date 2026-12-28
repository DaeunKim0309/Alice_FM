# Copy to config.sh and edit. run.sh reads config.sh (or the file named by $CONFIG).
# Every path may be absolute or relative to this repository.

# --- data and outputs -------------------------------------------------------------------------
ALICE_RAW=/data/Alice_data            # the 9,939 files treeout_fm4alice_tpc_*.root (314 GB)
DATA_DIR=/data/alice_prepared         # prepared datasets are written here: alice_full (~435 GB) + alice_full_mc17 (~95 GB)
RUNS_DIR=/data/alice_runs             # runs, logs and reports (~200 GB for the full grid)

# --- Python environments ----------------------------------------------------------------------
PYTHON=/opt/conda/envs/alice/bin/python   # torch + mamba-ssm + scipy + scikit-learn (+ matplotlib for plots)
PYTHON_ROOT=$PYTHON                       # an environment with uproot; may be the same as PYTHON

# FM4NPP code (github.com/FM4NPP/PP_collision); ./run.sh setup clones the pinned commit here if missing
FM4NPP_DIR=third_party/PP_collision

# --- hardware ---------------------------------------------------------------------------------
GPUS="0 1 2 3"        # CUDA device ids; one job per GPU
WORKERS=16            # data-loader worker processes per training job (4 jobs x 16 = 64 processes)
PREP_WORKERS=24       # processes that read ROOT files (prepare, ALICE comparison)
TOKENS=128000         # hits per training batch; lower it (e.g. 64000) if a GPU runs out of memory

# --- optional: which grid ./run.sh start/status/stop/report act on -------------------------------
# GRID=plan/scaling.json   TAG=scaling   DATASET=alice_full
