"""ALICE H+TH MAE pretraining: Mamba2 encoder + NeRF/fixed-linear embedding. Resumable and extendable.
Copied from tpc_mae/run_alice_pretrain.py (runs of 2026-12-22); additions for the scaling study (2026-12-28):
--pretrain-events N (first N events of the pretrain split; the split lists the 48k, then the 192k events of the
earlier runs first), --val-every K (validate every K epochs and at the last one; best.pt only at validated
epochs) and --save-every K (keep epoch_NNN.pt every K epochs and the last; last.pt is written every epoch).

Same recipe as run_mamba2_fusion.py (d256 x 12 Mamba2/RMSNorm, K=16 bunches, 60% masking, local decoder with 32
visible neighbours, AdamW, 5% warm-up + cosine to 1e-5, bf16). Defaults differ from that recipe for speed on the
RTX PRO 6000: 128k-token batches (~8.5 ALICE events; sPHENIX 16k = ~15 events) and peak LR 3e-4 (1e-4 x sqrt 8);
--tokens 16000 --peak-lr 1e-4 gives the sPHENIX recipe. ALICE changes:
data from prepare_alice.py, Hilbert grid 0.25 cm / 11 bits / offset 256 cm, NeRF embedding (common.NerfLinearEmbed,
coordinates /100 as for sPHENIX), bunches from alice_common.FastPretrainSet (C FPS + KD-tree; same bunches).

Stopping and resuming: SIGTERM or Ctrl-C saves last.pt at the current batch (model, optimizer, step, the epoch's
batch order and position) and exits; `--resume` continues from that batch (the masking RNG restarts).
Extending: after the planned epochs finish, `--resume --epochs N --extend-peak-lr X` adds a new warm-up + cosine
segment (X -> 1e-5) over the extra epochs, continuing from last.pt. Every epoch is kept as epoch_NNN.pt.

Model size: --d / --d-state (default 256 / 16 = FM4NPP paper m3; 512 / 32 = paper m4, 1024 / 64 = paper m5; 12 layers).
The cfg records d_state only when it is not 16, so the 48k m3 run stays resumable.

usage: run_alice_pretrain.py --data PREPARED --out RUN_DIR [--epochs 8] [--tokens 128000] [--peak-lr 3e-4] [--workers 16]
       [--d 256 --d-state 16] [--resume]
"""
import argparse, json, math, os, random, shutil, signal, subprocess, sys, time
from pathlib import Path
import multiprocessing as mp
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'vendor_dependencies'))
import numpy as np
import torch
import run_disjoint_pipeline as P
import analysis.try_local_decoder as local_decoder
from common import BucketBatchSampler
from pretrain import worker_init, to_dev
from alice_common import FastPretrainSet, alice_codes, nerf_encoders

NerfMamba2, _ = nerf_encoders()
ENC_D_STATE = {'value': 16}          # set from cfg in main(); 16 = paper m3 (the 48k run)
local_decoder.Encoder = lambda d, depth, embed=None: NerfMamba2(d, depth, ENC_D_STATE['value'])
BASE = ROOT.parent / 'plan/base_cfg.json'   # sPHENIX recipe values (d, depth, K, neighbors, seed, precision)
FLOOR_LR, PEAK_LR, WARM = 1e-5, 1e-4, .05


class ResumableSampler(BucketBatchSampler):
    """BucketBatchSampler that remembers the RNG state an epoch's batch order came from and can skip batches."""
    skip = 0; epoch_state = None; epoch_len = None

    def __iter__(self):
        # A generator, so nothing runs until the first batch is requested: DataLoader calls iter() on the
        # sampler twice when it starts an epoch (_BaseDataLoaderIter.__init__ and _reset) and drops the first.
        self.epoch_state = self.rng.bit_generator.state
        batches = self._make(); self.epoch_len = len(batches)
        s, self.skip = self.skip, 0
        yield from batches[s:]


def loader(ev, codes, ids, cfg, train):
    ds = FastPretrainSet(ev, ids, codes, cfg['estats'], K=cfg['K'], mask_ratio=.6, fixed_seed=None if train else 1234, code_fn=alice_codes)
    sampler = ResumableSampler(ev['size'][ids], cfg['pre_tokens'], max_batch=cfg['pre_batch'], shuffle=train, seed=cfg['seed'])
    n = cfg['workers'] if train else min(4, cfg['workers'])
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=P.local_collate, num_workers=n, pin_memory=True,
                                     persistent_workers=True, prefetch_factor=2, worker_init_fn=worker_init)
    return dl, sampler


def lr_at(step, segments):
    seg = [s for s in segments if step >= s['start_step']][-1]
    s, total = step - seg['start_step'], seg['steps']; warm = max(1, int(total * seg['warm_fraction']))
    if s < warm:
        return seg['peak_lr'] * (s + 1) / warm
    return FLOOR_LR + (seg['peak_lr'] - FLOOR_LR) * .5 * (1 + math.cos(math.pi * min(1., (s - warm) / max(1, total - warm))))


def train(ev, codes, splits, cfg, out, epochs, segments, resume, stop_after_steps=None, val_every=1, save_every=1):
    """Returns 'done' or 'stopped'. Segment 0 reproduces run_disjoint_pipeline.set_lr exactly."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg['seed']); m = P.model_pre(cfg); opt = P.optimizer_pre(m)
    dl, sampler = loader(ev, codes, splits['pretrain'], cfg, True)
    val, _ = loader(ev, codes, splits['pretrain_val'], cfg, False)
    diag, _ = loader(ev, codes, splits['pretrain_val'][:128], cfg, False)
    history, step, best, first, run, n = [], 0, float('inf'), 0, 0., 0
    if resume and (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cuda', weights_only=False)
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['torch_rng'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
        step, best = ck['step'], ck['best']
        if ck['epoch_complete']:
            first = ck['epoch'] + 1; sampler.rng.bit_generator.state = ck['sampler_rng']
        else:
            first = ck['epoch']; sampler.rng.bit_generator.state = ck['epoch_state']; sampler.skip = ck['batches_done']
            run, n = ck['run'], ck['n']
        history = json.loads((out / 'history.json').read_text()) if (out / 'history.json').exists() else []
        print(f"RESUME epoch {first + 1} batch {sampler.skip} step {step}", flush=True); del ck

    def save(ep, complete, done_batches):
        ck = {'model': m.state_dict(), 'optimizer': opt.state_dict(), 'cfg': cfg, 'epoch': ep, 'epoch_complete': complete,
              'step': step, 'best': best, 'batches_done': done_batches, 'run': run, 'n': n, 'segments': segments,
              'epoch_state': sampler.epoch_state, 'sampler_rng': sampler.rng.bit_generator.state,
              'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        P.atomic_save(ck, out / 'last.pt'); return ck

    for ep in range(first, epochs):
        t = time.monotonic(); k = sampler.skip
        for b in dl:
            if P.STOP or (stop_after_steps is not None and step >= stop_after_steps):
                save(ep, False, k); P.status(out, stage='stopped', epoch=ep + 1, batches_done=k, step=step)
                print(f'STOPPED epoch {ep + 1} batch {k} step {step}; resume with --resume', flush=True)
                for d in (dl, val, diag): P.close_loader(d)
                return 'stopped'
            b = to_dev(b, 'cuda'); lr = lr_at(step, segments)
            for g in opt.param_groups: g['lr'] = lr
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = m(b)
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite pretraining loss at step {step}')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
            step += 1; k += 1
            c = len(b['target']); run += loss.item() * c * 100; n += c
            if step % 100 == 0:
                P.status(out, stage='pretrain', epoch=ep + 1, planned_epochs=epochs, batch=k, batches_in_epoch=sampler.epoch_len,
                         step=step, train_cd_cm=run / max(1, n), lr=lr)
                print(f'pretrain epoch {ep + 1} batch {k}/{sampler.epoch_len} step {step} cd {run / max(1, n):.4f} lr {lr:.3g}', flush=True)
        assert k == sampler.epoch_len, (k, sampler.epoch_len)
        validate = (ep + 1) % val_every == 0 or ep + 1 == epochs
        score = P.eval_pre(m, val) if validate else None
        if validate and not math.isfinite(score): raise RuntimeError('Nonfinite validation CD')
        rec = {'epoch': ep + 1, 'step': step, 'batches': k, 'train_cd_cm': run / max(1, n), 'val_cd_cm': score,
               'lr_end': lr_at(step - 1, segments), 'seconds': time.monotonic() - t, 'finished_at': P.now_text(),
               'peak_mem_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        if validate and ((ep + 1) % 5 == 0 or ep + 1 == epochs or val_every > 1):
            rec['val128_shuffle_encoder_cd_cm'] = P.eval_pre(m, diag, 'shuffle_encoder'); rec['val128_normal_cd_cm'] = P.eval_pre(m, diag)
        improved = validate and score < best; best = min(best, score) if validate else best; run, n = 0., 0
        ck = save(ep, True, 0)
        if (ep + 1) % save_every == 0 or ep + 1 == epochs: P.atomic_save(ck, out / f'epoch_{ep + 1:03d}.pt')
        if improved: P.atomic_save(ck, out / 'best.pt')
        del ck; history.append(rec); P.atomic_json(history, out / 'history.json')
        print('PRETRAIN_EPOCH', json.dumps(rec), flush=True)
        P.status(out, stage='pretrain', epoch=ep + 1, step=step, val_cd_cm=score, best_val_cd_cm=best)
    P.atomic_json({'last_path': str(out / 'last.pt'), 'best_path': str(out / 'best.pt'), 'epochs': epochs, 'step': step,
                   'best_val_cd_cm': best, 'segments': segments, 'finished_at': P.now_text()}, out / 'done.json')
    for d in (dl, val, diag): P.close_loader(d)
    return 'done'


def other_gpu_users():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True, check=True)
    rows = [r.split(', ') for r in q.stdout.strip().splitlines() if r.strip()]
    return [r for r in rows if int(r[0]) != os.getpid() and 'gnome-remote-desktop' not in r[1]]


def main():
    mp.set_start_method('spawn', force=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tokens', type=int, default=128000, help='token budget per batch (sPHENIX recipe: 16000)')
    ap.add_argument('--max-batch', type=int, default=64, help='max events per batch')
    ap.add_argument('--peak-lr', type=float, default=3e-4, help='peak LR of the first cosine segment (sPHENIX recipe: 1e-4 at 16k tokens)')
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--extend-peak-lr', type=float)
    ap.add_argument('--smoke-only', action='store_true'); ap.add_argument('--allow-shared-gpu', action='store_true')
    ap.add_argument('--d', type=int, default=256, help='encoder width (paper m3 256, m4 512, m5 1024)')
    ap.add_argument('--d-state', type=int, default=16, help='Mamba2 state size (paper m3 16, m4 32, m5 64)')
    ap.add_argument('--pretrain-events', type=int, help='use the first N events of the pretrain split (default: all)')
    ap.add_argument('--val-every', type=int, default=1, help='validate every K epochs (and after the last epoch)')
    ap.add_argument('--save-every', type=int, default=1, help='keep epoch_NNN.pt every K epochs (and the last)')
    a = ap.parse_args(); out = a.out.resolve(); data = a.data.resolve()
    if 'codes_pending_from' in json.loads((data / 'manifest.json').read_text()): raise RuntimeError('Hilbert codes not finished (prepare_alice.py extend_codes)')
    if (out / 'protocol.json').exists() and not a.resume: raise RuntimeError('Existing run; use --resume')
    users = other_gpu_users()
    if users and not a.allow_shared_gpu: raise RuntimeError(f'GPU in use by {users}; pass --allow-shared-gpu to share it')
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data / 'manifest.json').read_text())
    base = json.loads(BASE.read_text())['cfg']
    cfg = {k: base[k] for k in ('d', 'depth', 'K', 'neighbors', 'feature_values_only', 'seed', 'precision')}
    cfg.update(pre_tokens=a.tokens, pre_batch=a.max_batch, peak_lr=a.peak_lr, data=str(data), workers=a.workers, estats=meta['estats'], counts=meta['counts'], embed='nerf_linear',
               embedding='NeRF + fixed linear (common.NerfLinearEmbed), coordinates cm/100', backbone='fm4npp.Mamba2', norm='RMSNorm',
               dropout=.1, drop_path=0., serialization='H+TH, ALICE Hilbert grid 0.25 cm / 11 bits / offset 256 cm',
               bunches='alice_common.FastPretrainSet (C FPS + KD-tree KNN; same bunches as pretrain.PretrainSet)',
               encoder_init='random', smoke=False)
    cfg['d'] = a.d
    if a.d_state != 16: cfg['d_state'] = a.d_state
    if a.pretrain_events is not None: cfg['pretrain_events'] = a.pretrain_events
    ENC_D_STATE['value'] = cfg.get('d_state', 16)
    torch.set_num_threads(4)
    ev, codes, splits, _ = P.load_data(data)
    if a.pretrain_events is not None:
        if a.pretrain_events > len(splits['pretrain']): raise ValueError(f"--pretrain-events {a.pretrain_events} > pretrain split {len(splits['pretrain'])}")
        splits['pretrain'] = splits['pretrain'][:a.pretrain_events]
    sampler_len = len(BucketBatchSampler(ev['size'][splits['pretrain']], cfg['pre_tokens'], max_batch=cfg['pre_batch'], shuffle=True, seed=cfg['seed']))
    if a.resume and (out / 'protocol.json').exists():
        protocol = json.loads((out / 'protocol.json').read_text())
        same = lambda c: {k: v for k, v in c.items() if k != 'workers'}
        assert same(protocol['cfg']) == same(json.loads(json.dumps(cfg))), 'Resume configuration mismatch'
        if a.epochs > protocol['epochs']:
            if not (out / 'done.json').exists(): raise RuntimeError('Finish (or resume) the planned epochs before extending')
            if a.extend_peak_lr is None: raise RuntimeError('Extending needs --extend-peak-lr')
            step = json.loads((out / 'done.json').read_text())['step']
            protocol['segments'].append({'start_step': step, 'steps': (a.epochs - protocol['epochs']) * sampler_len,
                                         'peak_lr': a.extend_peak_lr, 'warm_fraction': WARM, 'epochs': [protocol['epochs'] + 1, a.epochs],
                                         'added_at': P.now_text()})
            protocol['epochs'] = a.epochs; (out / 'done.json').rename(out / f"done_until_epoch_{protocol['segments'][-2]['epochs'][1]:03d}.json")
            P.atomic_json(protocol, out / 'protocol.json')
        elif a.epochs != protocol['epochs']:
            raise RuntimeError(f"Planned epochs are {protocol['epochs']}; only extension is supported")
    else:
        protocol = dict(cfg=cfg, epochs=a.epochs, steps_per_epoch=sampler_len, started_at=P.now_text(), val_every=a.val_every,
                        save_every=a.save_every, pretrain_events=len(splits['pretrain']),
                        segments=[{'start_step': 0, 'steps': a.epochs * sampler_len, 'peak_lr': cfg['peak_lr'], 'warm_fraction': WARM, 'epochs': [1, a.epochs]}],
                        note='Fresh encoder. ALICE pp 13 TeV MC (prepare_alice.py). Recipe of run_mamba2_fusion.py pretraining with NeRF embedding.')
        P.atomic_json(protocol, out / 'protocol.json')
        for rel in ('run_alice_pretrain.py', 'alice_common.py', 'csrc/fps.c', 'run_disjoint_pipeline.py', 'pretrain.py',
                    'common.py', 'mamba2_backbone.py', 'hilbert.py', 'analysis/try_local_decoder.py'):
            dest = out / 'source_snapshot' / rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / rel, dest)
        for name in ('mamba2.py', 'rmsnorm.py'):
            shutil.copy2(Path(P.T.FM4NPP) / 'fm4npp/models' / name, out / 'source_snapshot' / name)
    signal.signal(signal.SIGTERM, P.request_stop); signal.signal(signal.SIGINT, P.request_stop)
    random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    try:
        smoke = out / 'smoke'
        if not (smoke / 'results.json').exists():
            # Small end-to-end check: largest pretrain event included (GPU memory), stop after 3 steps, resume, finish.
            P.status(out, stage='smoke')
            pre = splits['pretrain']; big = int(pre[np.argmax(ev['size'][pre])])
            small = {'pretrain': np.r_[pre[:63], big], 'pretrain_val': splits['pretrain_val'][:16]}
            scfg = dict(cfg, smoke=True, workers=2)
            torch.cuda.reset_peak_memory_stats()
            seg = [{'start_step': 0, 'steps': 64, 'peak_lr': cfg['peak_lr'], 'warm_fraction': WARM}]
            r1 = train(ev, codes, small, scfg, smoke, 1, seg, False, stop_after_steps=3)
            r2 = train(ev, codes, small, scfg, smoke, 1, seg, True)
            h = json.loads((smoke / 'history.json').read_text())
            P.atomic_json(dict(first=r1, second=r2, history=h, largest_event_hits=int(ev['size'][big]),
                               peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30), smoke / 'results.json')
            print('SMOKE', json.dumps(dict(first=r1, second=r2, steps=h[-1]['step'], batches=h[-1]['batches'],
                                           peak_cuda_gib=torch.cuda.max_memory_allocated() / 2 ** 30)), flush=True)
            torch.cuda.empty_cache()
        if a.smoke_only: return
        P.status(out, stage='pretrain_starting', started_at=P.now_text())
        r = train(ev, codes, splits, cfg, out, protocol['epochs'], protocol['segments'], a.resume,
                  val_every=protocol.get('val_every', 1), save_every=protocol.get('save_every', 1))
        P.status(out, stage='completed' if r == 'done' else 'stopped', at=P.now_text())
    except BaseException as e:
        P.status(out, stage='failed', error=repr(e)); raise


if __name__ == '__main__':
    main()
