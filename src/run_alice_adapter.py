"""ALICE fusion tracking adapter on a frozen ALICE-pretrained Mamba2 + NeRF encoder.
Copied from tpc_mae/run_alice_adapter.py (runs of 2026-12-22); additions for the scaling study (2026-12-28):
--adapter-events / --val-events / --test-events N use the first N events of adapter_train / adapter_val / test
(the splits list the events of the earlier runs first).

Same adapter as run_mamba2_fusion.py (independent H and TH passes, per-layer concat 512 -> shared Linear(512,256),
FM4NPP MambaAttentionHead with 150 prototypes, Hungarian matcher, run_disjoint_pipeline.train_adapter loop: AdamW,
10% warm-up + cosine, best epoch by validation ARI, then the test split). ALICE changes:
- data: the findable-GT view from `prepare_alice.py findable` (tid = particle for hits of findable particles,
  one noise id for all other hits; user decision 2026-12-22);
- batches of `--tokens` hits (default 128k, max 64 events) with more loader workers; sPHENIX used 16k / 8 events;
- peak LR `--peak-lr` (default 3e-4 = 1e-4 x sqrt 8, like the pretraining run); floor 1e-5 as before;
- `--prototypes` head queries (default 150 as sPHENIX; 300 for the all-MC ground truth `prepare_alice.py mcmin`,
  ~69 particles/event, max 488; user decision 2026-12-22). The ground-truth text in protocol.json comes from the data manifest.
Stopping: SIGTERM saves adapter/last.pt (the interrupted epoch restarts on --resume).

usage: run_alice_adapter.py --pretrain PRETRAIN_RUN --data FINDABLE_DATA --out RUN_DIR [--epochs 8] [--resume]
       [--checkpoint PATH] [--smoke-only]
"""
import argparse, json, math, random, shutil, signal, sys
from pathlib import Path
import multiprocessing as mp
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'vendor_dependencies'))
import numpy as np
import torch
import run_disjoint_pipeline as P
import run_fusion_tracking as F
from alice_common import nerf_encoders            # also registers the memmap pickler for spawned workers
from run_alice_pretrain import other_gpu_users

_, NerfFusion = nerf_encoders()
FLOOR_LR = 1e-5


def model_head(cfg):
    """run_disjoint_pipeline.model_head with cfg['num_prototypes'] queries (identical to it at 150)."""
    h = P.T.MambaAttentionHead(input_dim=cfg['d'], num_layers=0, num_embedder_layers=0, d_state=64, d_conv=4, expand=2, num_feature_layers=cfg['depth'],
                               num_prototypes=cfg.get('num_prototypes', 150), embed_method='add', dropout=.1).cuda()
    P.T.init_head(h, 3); return h


def ground_truth_text(meta):
    if 'mcmin' in meta:
        return f"all MC particles with >= {meta['mcmin']['min_hits']} hits (ALICE-reconstructed or not); all other hits form one noise mask"
    return 'findable particles (mc_flag bit4 = has an ALICE reco track); all other hits form one noise mask'


def make_set_lr(peak):
    """run_disjoint_pipeline.set_lr with a configurable peak (identical when peak = 1e-4)."""
    def set_lr(opt, step, total, warm_fraction):
        warm = max(1, int(total * warm_fraction))
        lr = peak * (step + 1) / warm if step < warm else FLOOR_LR + (peak - FLOOR_LR) * .5 * (1 + math.cos(math.pi * min(1., (step - warm) / max(1, total - warm))))
        for g in opt.param_groups: g['lr'] = lr
        return lr
    return set_lr


def loader(ev, codes, ids, cfg, train):
    """run_fusion_tracking.loader with the token budget, event cap and worker count taken from cfg."""
    ds = F.T.TFSet(ev, ids, codes, cfg['estats'])
    kw = dict(collate_fn=F.collate_independent, num_workers=cfg['workers'] if train else min(4, cfg['workers']), pin_memory=True)
    if train:
        sampler = P.BucketBatchSampler(ev['size'][ids], cfg['tf_tokens'], max_batch=cfg['tf_batch'], seed=cfg['seed'])
        kw['batch_sampler'] = sampler; kw.update(persistent_workers=True, prefetch_factor=2)
    else:
        sampler = None; kw['batch_size'] = 1
    return torch.utils.data.DataLoader(ds, **kw), sampler


def encoder_from(path, cfg):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    enc = NerfFusion(cfg['d'], cfg['depth'], cfg.get('d_state', 16))
    enc.load_state_dict({k[8:]: v for k, v in ck['model'].items() if k.startswith('encoder.')}, strict=True)   # includes the fixed NeRF projections
    return enc, ck.get('epoch'), ck.get('step')


def main():
    mp.set_start_method('spawn', force=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pretrain', type=Path, required=True); ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, help='encoder checkpoint (default: PRETRAIN/best.pt, which needs PRETRAIN/done.json)')
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--tokens', type=int, default=128000); ap.add_argument('--max-batch', type=int, default=64)
    ap.add_argument('--peak-lr', type=float, default=3e-4); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--prototypes', type=int, default=150)
    ap.add_argument('--adapter-events', type=int, help='first N events of adapter_train (default: all)')
    ap.add_argument('--val-events', type=int, help='first N events of adapter_val (default: all)')
    ap.add_argument('--test-events', type=int, help='first N events of test (default: all)')
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke-only', action='store_true'); ap.add_argument('--allow-shared-gpu', action='store_true')
    a = ap.parse_args(); out = a.out.resolve(); data = a.data.resolve(); pre = a.pretrain.resolve()
    if (out / 'protocol.json').exists() and not a.resume: raise RuntimeError('Existing run; use --resume')
    users = other_gpu_users()
    if users and not a.allow_shared_gpu: raise RuntimeError(f'GPU in use by {users}; pass --allow-shared-gpu to share it')
    if a.checkpoint is None:
        if not (pre / 'done.json').exists(): raise RuntimeError(f'Pretraining not finished: no {pre}/done.json')
        ckpath = Path(json.loads((pre / 'done.json').read_text())['best_path'])
    else:
        ckpath = a.checkpoint.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data / 'manifest.json').read_text())
    pcfg = json.loads((pre / 'protocol.json').read_text())['cfg']
    assert pcfg['estats'] == meta['estats'], 'charge normalisation differs from pretraining'
    cfg = {k: pcfg[k] for k in ('d', 'depth', 'seed', 'estats', 'embed', 'embedding', 'backbone', 'norm', 'serialization', 'precision')}
    if 'd_state' in pcfg: cfg['d_state'] = pcfg['d_state']          # absent = 16 (paper m3)
    cfg.update(data=str(data), workers=a.workers, tf_tokens=a.tokens, tf_batch=a.max_batch, peak_lr=a.peak_lr, smoke=False,
               order_mode='independent_h_th_concat', fusion='shared_across_layers_linear_512_256',
               ground_truth=ground_truth_text(meta), encoder_checkpoint=str(ckpath),
               counts={k: v for k, v in meta['counts'].items() if k in ('adapter_train', 'adapter_val', 'test')})
    if a.prototypes != 150: cfg['num_prototypes'] = a.prototypes   # key absent at 150 keeps older protocols resumable
    subset = {'adapter_train': a.adapter_events, 'adapter_val': a.val_events, 'test': a.test_events}
    for k, v in subset.items():
        if v is not None: cfg[f'{k}_events'] = v
    protocol = dict(cfg=cfg, adapter_epochs=a.epochs, pretrain_run=str(pre),
                    note='Frozen ALICE-pretrained encoder; FM4NPP tracking head with H/TH fusion.')
    if a.resume and (out / 'protocol.json').exists():
        old = json.loads((out / 'protocol.json').read_text())
        same = lambda p: {k: v for k, v in p['cfg'].items() if k != 'workers'}
        assert same(old) == same(json.loads(json.dumps(protocol))) and old['adapter_epochs'] == a.epochs, 'Resume configuration mismatch'
    else:
        P.atomic_json(protocol, out / 'protocol.json')
        for rel in ('run_alice_adapter.py', 'run_alice_pretrain.py', 'alice_common.py', 'run_disjoint_pipeline.py', 'run_fusion_tracking.py',
                    'track_finding.py', 'mamba2_backbone.py', 'common.py'):
            dest = out / 'source_snapshot' / rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / rel, dest)
    P.set_lr = make_set_lr(a.peak_lr)               # train_adapter looks set_lr up at call time
    P.model_head = model_head                       # FusionHead builds its head through P.model_head
    signal.signal(signal.SIGTERM, P.request_stop); signal.signal(signal.SIGINT, P.request_stop)
    torch.set_num_threads(4); torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); random.seed(cfg['seed'])
    ev, codes, splits, _ = P.load_data(data)
    for k, v in subset.items():
        if v is not None:
            if v > len(splits[k]): raise ValueError(f'{k}: asked for {v} events, the split has {len(splits[k])}')
            splits[k] = splits[k][:v]
    enc, ep, step = encoder_from(ckpath, cfg)
    print(f'ENCODER {ckpath} epoch {None if ep is None else ep + 1} step {step}', flush=True)
    try:
        smoke = out / 'smoke'
        if not (smoke / 'results.json').exists():
            P.status(out, stage='smoke'); smoke.mkdir(exist_ok=True)
            small = {k: v[:(64 if k == 'adapter_train' else 16)] for k, v in splits.items() if k in ('adapter_train', 'adapter_val', 'test')}
            scfg = dict(cfg, smoke=True, workers=2)
            torch.cuda.reset_peak_memory_stats()
            P.train_adapter(ev, codes, small, scfg, {'adapter_epochs': 1}, smoke, str(ckpath), float('inf'), False,
                            encoder=enc, loader_factory=loader, head_factory=F.FusionHead)
            r = json.loads((smoke / 'results.json').read_text()); r['peak_cuda_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
            P.atomic_json(r, smoke / 'results.json'); print('SMOKE', json.dumps(r), flush=True)
            torch.cuda.empty_cache()
        if a.smoke_only: return
        P.status(out, stage='adapter_starting', started_at=P.now_text())
        P.train_adapter(ev, codes, splits, cfg, {'adapter_epochs': a.epochs}, out, str(ckpath), float('inf'), a.resume,
                        encoder=enc, loader_factory=loader, head_factory=F.FusionHead)
        P.status(out, stage='completed', completed_at=P.now_text())
    except BaseException as e:
        P.status(out, stage='interrupted' if isinstance(e, InterruptedError) else 'failed', error=repr(e)); raise


if __name__ == '__main__':
    main()
