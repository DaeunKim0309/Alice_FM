"""Job queue for the scaling grid: one job per GPU, dependencies, longest chains first, resumable.

Jobs (names): sweep_<M>_lr<lr> -> lr_<M> (chooses the LR, runs inside the scheduler) -> pre_<M>_<D> -> ada_<M>_<D>
-> eval_<M>_<D>, then report. A job is done when its marker file exists (done.json / summary.json), so starting
the scheduler again skips finished jobs and resumes started ones (--resume; the training scripts save last.pt
on SIGTERM and continue from the interrupted batch / epoch). A failed job is retried once with --resume; if it
fails again its dependents are skipped and everything else goes on.

Settings come from the environment (run.sh exports them from config.sh): PYTHON, PYTHON_ROOT, DATA_DIR, RUNS_DIR,
ALICE_RAW, GPUS, WORKERS, PREP_WORKERS, TOKENS, FM4NPP_DIR.
usage: scheduler.py GRID_JSON TAG DATASET_NAME      (runs in RUNS_DIR/TAG; DATASET_NAME e.g. alice_full)
       scheduler.py --status RUNS_DIR/TAG
"""
import json, math, os, shlex, signal, subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
POLL = 20
STOP = False


def env(k, default=None):
    v = os.environ.get(k, default)
    if v is None: raise SystemExit(f'{k} is not set (run through run.sh, which reads config.sh)')
    return v


def plot_python():
    """PYTHON, or PYTHON_ROOT if only that one has matplotlib (the report plots need it; the tables do not)."""
    for py in (env('PYTHON'), env('PYTHON_ROOT')):
        if py and subprocess.run([py, '-c', 'import matplotlib'], capture_output=True).returncode == 0:
            return py
    return env('PYTHON')


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def dlabel(D, total):
    return 'all' if D == total else (f'{D // 1000}k' if D % 1000 == 0 else str(D))


def resolve(grid, total_pretrain):
    """Cells with their epochs, validation and checkpoint intervals at the fixed event budget."""
    b = grid['budget']['events_seen']; mult = float(b.split('x')[0])
    budget = int(round(mult * total_pretrain))
    sizes = [total_pretrain if d == 'all' else int(d) for d in grid['pretrain_events']]
    cells = []
    for m, spec in grid['models'].items():
        for D in sizes:
            if D > total_pretrain: raise SystemExit(f'pretrain_events {D} > pretrain split {total_pretrain}')
            epochs = max(1, round(budget / D))
            cells.append(dict(model=m, d=spec['d'], d_state=spec['d_state'], params=spec.get('params_encoder'), D=D,
                              label=f'{m}_{dlabel(D, total_pretrain)}', epochs=epochs, events_seen=epochs * D,
                              val_every=max(1, round(grid['val_every_events'] / D)),
                              save_every=max(1, math.ceil(epochs / grid['max_epoch_checkpoints']))))
    return budget, cells


class Job:
    def __init__(self, name, kind, deps, est, marker, build=None, inline=None, out=None):
        self.name, self.kind, self.deps, self.est, self.marker = name, kind, deps, est, Path(marker)
        self.build, self.inline, self.out = build, inline, out
        self.status, self.gpu, self.proc, self.attempts, self.started, self.ended, self.rc = 'waiting', None, None, 0, None, None, None
        self.chain = est

    def done(self):
        return self.marker.exists()


def build_jobs(grid, tag_dir, data, data_mc17, total_pretrain):
    py, pyr = env('PYTHON'), env('PYTHON_ROOT', env('PYTHON'))
    tokens, workers = env('TOKENS', '128000'), env('WORKERS', '16')
    prep_workers, raw = env('PREP_WORKERS', '16'), env('ALICE_RAW')
    est = grid['estimate_pro6000_hours']; sw = grid['lr_sweep']; ad = grid['adapter']; ev = grid.get('eval', {})
    budget, cells = resolve(grid, total_pretrain)
    jobs = {}

    def pre_cmd(out, spec, lr, epochs, D, val_every=1, save_every=1):
        def build():
            c = [py, str(SRC / 'run_alice_pretrain.py'), '--data', str(data), '--out', str(out), '--d', str(spec['d']),
                 '--d-state', str(spec['d_state']), '--peak-lr', str(lr() if callable(lr) else lr), '--epochs', str(epochs),
                 '--pretrain-events', str(D), '--val-every', str(val_every), '--save-every', str(save_every),
                 '--tokens', tokens, '--workers', workers, '--allow-shared-gpu']
            return c + (['--resume'] if (out / 'protocol.json').exists() else [])
        return build

    for m, spec in grid['models'].items():
        lrs = spec['lr_grid']; sweep_names = []
        if len(lrs) > 1:
            for lr in lrs:
                out = tag_dir / 'sweep' / f'{m}_lr{lr:g}'
                n = f'sweep_{m}_lr{lr:g}'; sweep_names.append(n)
                jobs[n] = Job(n, 'gpu', [], est['pretrain_per_100k_events'][m] * sw['pretrain_events'] * sw['epochs'] / 1e5,
                              out / 'done.json', pre_cmd(out, spec, lr, sw['epochs'], sw['pretrain_events']), out=out)
        chosen = tag_dir / 'sweep' / f'{m}_chosen.json'

        def choose(m=m, lrs=lrs, chosen=chosen):
            rows = []
            for lr in lrs:
                h = tag_dir / 'sweep' / f'{m}_lr{lr:g}' / 'history.json'
                v = [r['val_cd_cm'] for r in json.loads(h.read_text()) if r.get('val_cd_cm') is not None] if h.exists() else []
                rows.append(dict(peak_lr=lr, val_cd_cm=v[-1] if v else None))
            ok = [r for r in rows if r['val_cd_cm'] is not None]
            best = min(ok, key=lambda r: r['val_cd_cm'])['peak_lr'] if ok else lrs[len(lrs) // 2]
            if len(lrs) > 1 and best in (lrs[0], lrs[-1]):
                note = 'best LR is at the edge of the grid; consider extending lr_grid'
            else:
                note = ''
            chosen.parent.mkdir(parents=True, exist_ok=True)
            chosen.write_text(json.dumps(dict(model=m, peak_lr=best, sweep=rows, rule=sw.get('rule', ''), note=note, at=now()), indent=1))
            return f'{m}: peak LR {best:g} {note}'
        jobs[f'lr_{m}'] = Job(f'lr_{m}', 'inline', sweep_names, 0, chosen, inline=choose)
        lr_of = lambda chosen=chosen: json.loads(chosen.read_text())['peak_lr']
        for c in [c for c in cells if c['model'] == m]:
            pre = tag_dir / 'pretrain' / c['label']; ada = tag_dir / 'adapter' / c['label']; evd = tag_dir / 'eval' / c['label']
            jobs[f"pre_{c['label']}"] = Job(f"pre_{c['label']}", 'gpu', [f'lr_{m}'], est['pretrain_per_100k_events'][m] * c['events_seen'] / 1e5,
                                            pre / 'done.json', pre_cmd(pre, spec, lr_of, c['epochs'], c['D'], c['val_every'], c['save_every']), out=pre)

            def ada_build(pre=pre, ada=ada):
                cmd = [py, str(SRC / 'run_alice_adapter.py'), '--pretrain', str(pre), '--data', str(data_mc17), '--out', str(ada),
                       '--prototypes', str(ad['prototypes']), '--epochs', str(ad['epochs']), '--peak-lr', str(ad['peak_lr']),
                       '--adapter-events', str(ad['adapter_events']), '--tokens', tokens, '--workers', workers, '--allow-shared-gpu']
                if ev.get('test_events'): cmd += ['--test-events', str(ev['test_events'])]
                if ev.get('val_events'): cmd += ['--val-events', str(ev['val_events'])]
                return cmd + (['--resume'] if (ada / 'protocol.json').exists() else [])
            jobs[f"ada_{c['label']}"] = Job(f"ada_{c['label']}", 'gpu', [f"pre_{c['label']}"], est['adapter'][m], ada / 'adapter/done.json', ada_build, out=ada)

            def eval_build(ada=ada, evd=evd):
                return [py, str(SRC / 'eval_run.py'), str(ada), str(evd), str(data), raw, pyr, prep_workers]
            jobs[f"eval_{c['label']}"] = Job(f"eval_{c['label']}", 'gpu', [f"ada_{c['label']}"], est['eval'], evd / 'summary.json', eval_build, out=evd)

    def report():
        r = subprocess.run([plot_python(), str(SRC / 'report.py'), str(tag_dir)], capture_output=True, text=True)
        (tag_dir / 'logs').mkdir(exist_ok=True); (tag_dir / 'logs' / 'report.log').write_text(r.stdout + r.stderr)
        if r.returncode: raise RuntimeError('report.py failed, see logs/report.log')
        return 'report written'
    jobs['report'] = Job('report', 'inline', [n for n in jobs if n.startswith('eval_')], 0, tag_dir / 'report' / 'report.json', inline=report)
    jobs['report'].any_deps = True      # runs once every eval job has finished, done or not
    # chain length = own estimate + longest chain below it (for the queue order)
    children = {n: [k for k, j in jobs.items() if n in j.deps] for n in jobs}

    def chain(n):
        return jobs[n].est + max([chain(k) for k in children[n]], default=0)
    for n in jobs: jobs[n].chain = chain(n)
    return jobs, budget, cells


def deps_ok(j, jobs):
    if getattr(j, 'any_deps', False):
        return all(jobs[d].status in ('done', 'failed', 'skipped') for d in j.deps) and any(jobs[d].status == 'done' for d in j.deps)
    return all(jobs[d].status == 'done' for d in j.deps)


def save_state(tag_dir, jobs, extra):
    rows = {n: dict(status=j.status, kind=j.kind, gpu=j.gpu, attempts=j.attempts, started=j.started, ended=j.ended, rc=j.rc,
                    deps=j.deps, est_pro6000_h=round(j.est, 2), marker=str(j.marker), out=str(j.out) if j.out else None) for n, j in jobs.items()}
    tmp = tag_dir / 'state.json.tmp'; tmp.write_text(json.dumps(dict(extra, updated=now(), jobs=rows), indent=1)); tmp.replace(tag_dir / 'state.json')


def log(tag_dir, msg):
    line = f'{now()} {msg}'; print(line, flush=True)
    with open(tag_dir / 'scheduler.log', 'a') as f: f.write(line + '\n')


def request_stop(*_):
    global STOP
    STOP = True


def run(grid_path, tag, dataset):
    grid = json.loads(Path(grid_path).read_text())
    data = Path(env('DATA_DIR')) / dataset; data_mc17 = Path(env('DATA_DIR')) / f'{dataset}_mc17'
    for p in (data, data_mc17):
        meta = json.loads((p / 'manifest.json').read_text())
        if 'codes_pending_from' in meta: raise SystemExit(f'{p}: Hilbert codes missing; run ./run.sh prepare')
    total = json.loads((data / 'manifest.json').read_text())['counts']['pretrain']
    tag_dir = Path(env('RUNS_DIR')) / tag; (tag_dir / 'logs').mkdir(parents=True, exist_ok=True)
    jobs, budget, cells = build_jobs(grid, tag_dir, data, data_mc17, total)
    gpus = env('GPUS').split()
    (tag_dir / 'grid_resolved.json').write_text(json.dumps(dict(grid=grid, grid_file=str(grid_path), dataset=str(data), dataset_mc17=str(data_mc17),
                                                                pretrain_split=total, budget_events=budget, cells=cells, gpus=gpus, at=now()), indent=1))
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    for j in jobs.values():
        if j.done(): j.status = 'done'
    log(tag_dir, f'scheduler start: {len(jobs)} jobs ({sum(j.status == "done" for j in jobs.values())} done), GPUs {gpus}, budget {budget} events')
    free = list(gpus)
    extra = dict(grid=str(grid_path), dataset=str(data), gpus=gpus, budget_events=budget, pid=os.getpid())
    while True:
        # reap
        for j in jobs.values():
            if j.status == 'running' and j.proc.poll() is not None:
                j.rc = j.proc.returncode; j.ended = now(); free.append(j.gpu)
                if j.done():
                    j.status = 'done'; log(tag_dir, f'done   {j.name} (GPU {j.gpu})')
                elif STOP:
                    j.status = 'stopped'; log(tag_dir, f'stopped {j.name} (GPU {j.gpu}, rc {j.rc}); resumes on the next start')
                elif j.attempts < 2:
                    j.status = 'waiting'; log(tag_dir, f'FAILED {j.name} rc {j.rc} (attempt {j.attempts}); retrying with --resume, log {tag_dir}/logs/{j.name}.log')
                else:
                    j.status = 'failed'; log(tag_dir, f'FAILED {j.name} rc {j.rc} twice; its dependents are skipped. Log: {tag_dir}/logs/{j.name}.log')
                j.gpu = None
        # propagate failures
        changed = True
        while changed:
            changed = False
            for j in jobs.values():
                if j.status == 'waiting' and not getattr(j, 'any_deps', False) and any(jobs[d].status in ('failed', 'skipped') for d in j.deps):
                    j.status = 'skipped'; changed = True; log(tag_dir, f'skip   {j.name} (a dependency failed)')
        if not STOP:
            ready = sorted([j for j in jobs.values() if j.status == 'waiting' and deps_ok(j, jobs)], key=lambda j: -j.chain)
            for j in ready:
                if j.kind == 'inline':
                    try:
                        msg = j.inline(); j.status = 'done' if j.done() else 'failed'; log(tag_dir, f'{j.status:6s} {j.name}: {msg}')
                    except Exception as e:
                        j.status = 'failed'; log(tag_dir, f'FAILED {j.name}: {e!r}')
                    continue
                if not free: continue
                g = free.pop(0); j.attempts += 1; j.gpu = g; j.started = now(); j.status = 'running'
                cmd = j.build(); lf = open(tag_dir / 'logs' / f'{j.name}.log', 'a')
                lf.write(f'\n===== {now()} attempt {j.attempts} on GPU {g}\n{shlex.join(cmd)}\n'); lf.flush()
                e = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED='1')
                j.proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=e, cwd=str(SRC), start_new_session=True)
                log(tag_dir, f'start  {j.name} on GPU {g} (est {j.est:.1f} h on a PRO 6000, chain {j.chain:.1f} h)')
        save_state(tag_dir, jobs, extra)
        running = [j for j in jobs.values() if j.status == 'running']
        if STOP:
            for j in running:
                if not getattr(j, 'term_sent', None):
                    # training scripts: SIGTERM to the main process only, it saves last.pt and closes its loader workers;
                    # eval chains are idempotent and are stopped as a whole
                    if j.name.startswith('eval_'): os.killpg(j.proc.pid, signal.SIGTERM)
                    else: j.proc.send_signal(signal.SIGTERM)
                    j.term_sent = time.time(); log(tag_dir, f'SIGTERM {j.name}')
                elif time.time() - j.term_sent > 1800:
                    os.killpg(j.proc.pid, signal.SIGKILL); log(tag_dir, f'SIGKILL {j.name} (no exit 30 min after SIGTERM)')
            if not running: break
        elif not running and not any(j.status == 'waiting' and deps_ok(j, jobs) for j in jobs.values()):
            break
        time.sleep(POLL if not STOP else 5)
    left = {s: sum(j.status == s for j in jobs.values()) for s in ('done', 'failed', 'skipped', 'stopped', 'waiting')}
    save_state(tag_dir, jobs, extra)
    log(tag_dir, f'scheduler exit: {left}')
    return 0 if left['failed'] == 0 and left['skipped'] == 0 else 1


def status(tag_dir):
    tag_dir = Path(tag_dir); st = json.loads((tag_dir / 'state.json').read_text())
    pid = st.get('pid'); alive = False
    if pid:
        try: os.kill(pid, 0); alive = True
        except OSError: pass
    print(f"{tag_dir}  (state {st['updated']}; scheduler {'running, pid ' + str(pid) if alive else 'not running'})")
    order = ['running', 'failed', 'stopped', 'waiting', 'skipped', 'done']
    for s in order:
        names = [n for n, j in st['jobs'].items() if j['status'] == s]
        if not names: continue
        print(f'\n{s} ({len(names)})')
        for n in names:
            j = st['jobs'][n]; extra = ''
            if s == 'running':
                stf = Path(j['out']) / 'status.json' if j['out'] else None
                if stf and stf.exists():
                    x = json.loads(stf.read_text())
                    extra = ' | ' + ', '.join(f'{k} {x[k]}' for k in ('stage', 'epoch', 'planned_epochs', 'batch', 'batches_in_epoch', 'val_cd_cm', 'best_val_cd_cm', 'val_ari') if k in x)
                print(f"  {n:28s} GPU {j['gpu']}  since {j['started']}{extra}")
            elif s in ('done', 'failed'):
                print(f"  {n:28s} {j['started'] or ''} -> {j['ended'] or ''}" + (f"  rc {j['rc']}" if s == 'failed' else ''))
            else:
                print(f'  {n}')


if __name__ == '__main__':
    if sys.argv[1] == '--status':
        status(sys.argv[2])
    else:
        sys.exit(run(sys.argv[1], sys.argv[2], sys.argv[3]))
