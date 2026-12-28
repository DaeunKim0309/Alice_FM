"""./run.sh check: is this machine ready? Prints one line per check and exits 1 if a required check fails."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent; REPO = SRC.parent
FAIL = []


def report(ok, what, detail='', required=True):
    tag = 'ok  ' if ok else ('FAIL' if required else 'warn')
    print(f'[{tag}] {what}' + (f': {detail}' if detail else ''), flush=True)
    if not ok and required: FAIL.append(what)


def main():
    E = os.environ
    plan = json.loads((REPO / 'plan/split_plan.json').read_text())
    # Python packages (torch env)
    try:
        import torch, numpy, scipy, sklearn, einops  # noqa: F401
        report(True, 'torch env', f'python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}, numpy {numpy.__version__}')
    except Exception as e:
        report(False, 'torch env imports', repr(e)); return
    try:
        import mamba_ssm, triton  # noqa: F401
        report(True, 'mamba-ssm / triton', f'{mamba_ssm.__version__} / {triton.__version__}')
    except Exception as e:
        report(False, 'mamba-ssm / triton', repr(e))
    try:
        import causal_conv1d  # noqa: F401
        report(True, 'causal-conv1d', getattr(causal_conv1d, '__version__', ''))
    except Exception as e:
        report(False, 'causal-conv1d (optional; the slower PyTorch conv path is used without it)', repr(e), required=False)
    try:
        import matplotlib  # noqa: F401
        report(True, 'matplotlib', matplotlib.__version__)
    except Exception:
        report(False, 'matplotlib (optional; report plots are skipped without it)', required=False)
    fm = Path(E.get('FM4NPP_DIR', REPO / 'third_party/PP_collision'))
    report((fm / 'train/downstream/trackinghead.py').exists() and (fm / 'fm4npp/models/mamba2.py').exists(), 'FM4NPP code', str(fm) + ' (./run.sh setup clones it)')
    r = subprocess.run([E.get('PYTHON_ROOT', sys.executable), '-c', 'import uproot, numpy; print(uproot.__version__)'], capture_output=True, text=True)
    report(r.returncode == 0, 'uproot env (PYTHON_ROOT)', r.stdout.strip() or r.stderr.strip()[-200:])
    report(shutil.which('gcc') is not None, 'gcc (builds the C FPS library)')
    # GPUs
    gpus = [int(g) for g in E.get('GPUS', '0').split()]
    if not torch.cuda.is_available():
        report(False, 'CUDA available'); return
    for g in gpus:
        try:
            p = torch.cuda.get_device_properties(g); cap = (p.major, p.minor); mem = p.total_memory / 2 ** 30
            report(cap >= (8, 0), f'GPU {g}', f'{p.name}, {mem:.0f} GiB, compute capability {cap[0]}.{cap[1]} (bf16 and the Mamba2 Triton kernels need >= 8.0)')
            if mem < 40: report(False, f'GPU {g} memory', f'{mem:.0f} GiB: M5 pretraining at 128k tokens peaked at 26 GiB (PRO 6000); if smoke runs out of memory set TOKENS=64000', required=False)
        except Exception as e:
            report(False, f'GPU {g}', repr(e))
    # a short M5-size forward/backward on the first GPU (Mamba2 kernels, bf16)
    try:
        sys.path.insert(0, str(SRC))
        from alice_common import nerf_encoders, _lib
        _lib()
        NerfMamba2, _ = nerf_encoders()
        torch.cuda.set_device(gpus[0])
        m = NerfMamba2(1024, 12, 64).cuda()
        feats = torch.randn(2, 20000, 4, device='cuda'); order = torch.zeros(2, 20000, dtype=torch.long, device='cuda')
        t0 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, _ = m(feats, order)
            loss = y.float().pow(2).mean()
        loss.backward(); torch.cuda.synchronize()
        report(True, 'M5-size Mamba2 forward/backward (bf16)', f'{time.time() - t0:.1f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB')
    except Exception as e:
        report(False, 'M5-size Mamba2 forward/backward (bf16)', repr(e)[:300])
    # raw files
    raw = Path(E['ALICE_RAW']); names = plan['file_names']
    have = {p.name for p in raw.glob('treeout_fm4alice_tpc_*.root')} if raw.exists() else set()
    missing = [n for n in names if n not in have]
    report(not missing, 'raw ROOT files', f'{len(names) - len(missing)}/{len(names)} present in {raw}' + (f', missing e.g. {missing[:2]}' if missing else ''))
    # disk
    data = Path(E['DATA_DIR']); runs = Path(E['RUNS_DIR'])
    for p, need, what in ((data, 560 if not (data / 'alice_full_mc17/manifest.json').exists() else 0, 'DATA_DIR'), (runs, 200, 'RUNS_DIR')):
        q = p
        while not q.exists(): q = q.parent
        free = shutil.disk_usage(q).free / 1e9
        report(free >= need, f'{what} free space', f'{free:.0f} GB free at {p}, need ~{need} GB', required=need > 0)
    # CPU / RAM
    ncpu = os.cpu_count(); w = int(E.get('WORKERS', 16))
    report(ncpu >= w * len(gpus) + 4, 'CPU cores', f'{ncpu} logical cores for {len(gpus)} jobs x {w} loader workers (+ main processes); lower WORKERS if short', required=False)
    try:
        mem = int(open('/proc/meminfo').read().split('MemTotal:')[1].split()[0]) / 2 ** 20
        report(mem >= 48, 'RAM', f'{mem:.0f} GiB', required=False)
    except Exception:
        pass
    print('\nall required checks passed' if not FAIL else f'\nFAILED: {FAIL}')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
