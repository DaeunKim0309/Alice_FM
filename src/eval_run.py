"""Evaluation chain of one adapter run: test inference (GPU) -> comparison with ALICE reco (uproot env) -> summary.
Each step is skipped when its output exists, so a stopped chain continues where it was.
usage: eval_run.py ADAPTER_RUN OUT_DIR DATA_DIR ALICE_RAW PYTHON_ROOT [WORKERS]
"""
import subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent


def step(cmd):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ada, out, data, raw, pyr = map(Path, sys.argv[1:6]); workers = sys.argv[6] if len(sys.argv) > 6 else '8'
    out.mkdir(parents=True, exist_ok=True)
    if not (ada / 'adapter/done.json').exists(): raise SystemExit(f'adapter run not finished: {ada}')
    if not (out / 'pred.npz').exists():
        step([sys.executable, SRC / 'infer_test.py', ada, out])
    if not (out / 'tables.npz').exists():
        step([pyr, SRC / 'compare_reco.py', out, data, raw, workers])
    step([pyr, SRC / 'summarize.py', out])


if __name__ == '__main__':
    main()
