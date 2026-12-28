"""Bunch-masked pretraining (PointMamba-style MAE with one spacepoint per token).

Per event: FPS centers G = ceil(N/K), each bunch = K nearest points (xyz), 60% of bunches
masked; every point of a masked bunch is dropped from the encoder input. One decoder
query per masked bunch (mask token + centroid position) predicts the K point offsets
from the centroid; loss = Chamfer-L1. One random order (Hilbert / Trans-Hilbert) per event.
"""
import argparse, functools, json, math, os, time
import numpy as np
import torch

from common import (load_events, make_split, hilbert_codes, energy_stats, norm_feats,
                    BucketBatchSampler, BunchMAE, COORD_SCALE)


class PretrainSet(torch.utils.data.Dataset):
    def __init__(self, ev, idx, codes, estats, K=16, mask_ratio=0.6, fixed_seed=None, code_fn=None):
        self.ev, self.idx, self.codes, self.estats = ev, idx, codes, estats
        self.K, self.mask_ratio, self.fixed_seed = K, mask_ratio, fixed_seed
        self.code_fn = code_fn or hilbert_codes
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.fixed_seed, i)) if self.fixed_seed is not None else self.rng
        e = self.idx[i]
        s, t = self.ev['off'][e], self.ev['off'][e + 1]
        xyz, E = self.ev['data'][s:t, 1:4].astype(np.float32), self.ev['data'][s:t, 0]
        N, K = len(xyz), self.K
        G = math.ceil(N / K)
        # FPS (random start)
        centers = np.empty(G, dtype=np.int64)
        dist = np.full(N, np.inf, dtype=np.float32)
        far = rng.integers(N)
        for g in range(G):
            centers[g] = far
            dist = np.minimum(dist, ((xyz - xyz[far]) ** 2).sum(1))
            far = int(dist.argmax())
        # KNN bunches
        d2 = ((xyz[centers][:, None, :] - xyz[None]) ** 2).sum(-1)
        members = np.argpartition(d2, K - 1, axis=1)[:, :K]
        nm = max(1, round(self.mask_ratio * G))
        mem = members[rng.choice(G, nm, replace=False)]
        removed = np.zeros(N, dtype=bool)
        removed[mem.ravel()] = True
        order = int(rng.integers(2))
        code = self.codes[order][s:t]
        vis = np.flatnonzero(~removed)
        vis = vis[np.argsort(code[vis], kind='stable')]
        cen = xyz[mem].mean(1)
        qcode = self.code_fn(cen, order)
        qo = np.argsort(qcode, kind='stable')
        mem, cen = mem[qo], cen[qo]
        # decoder layout when queries sit at their Hilbert position: merge visible tokens and
        # queries by code (index < V -> visible token, index >= V -> query)
        merged = np.argsort(np.concatenate([code[vis], qcode[qo]]), kind='stable')
        return {
            'feats': torch.from_numpy(norm_feats(E[vis], xyz[vis], self.estats)),
            'merged': torch.from_numpy(merged),
            'order': order,
            'centroid': torch.from_numpy(cen / COORD_SCALE),
            'target': torch.from_numpy((xyz[mem] - cen[:, None]) / COORD_SCALE),
            'masked_frac': float(removed.mean()),
        }


def collate(batch, inplace=False):
    """inplace=False: decoder sequence = [visible | queries]; True: queries interleaved at
    their Hilbert position. Padding always at the end."""
    B = len(batch)
    V = [len(b['feats']) for b in batch]
    M = [len(b['centroid']) for b in batch]
    Vmax, Mmax, Lmax = max(V), max(M), max(v + m for v, m in zip(V, M))
    feats = torch.zeros(B, Vmax, 4)
    cen = torch.zeros(B, Mmax, 3)
    zero_row = B * Vmax + B * Mmax
    dec_idx = torch.full((B, Lmax), zero_row, dtype=torch.long)
    qpos = []
    for i, b in enumerate(batch):
        feats[i, :V[i]] = b['feats']
        cen[i, :M[i]] = b['centroid']
        L = V[i] + M[i]
        m = b['merged'] if inplace else torch.arange(L)
        isq = m >= V[i]
        dec_idx[i, :L] = torch.where(isq, B * Vmax + i * Mmax + (m - V[i]), i * Vmax + m)
        qp = torch.empty(M[i], dtype=torch.long)
        qp[m[isq] - V[i]] = torch.arange(L)[isq]           # sequence position of query k
        qpos.append(i * Lmax + qp)
    return {
        'feats': feats, 'order': torch.tensor([b['order'] for b in batch]),
        'centroid': cen, 'dec_idx': dec_idx, 'query_pos': torch.cat(qpos),
        'dec_len': torch.tensor([v + m for v, m in zip(V, M)]),
        'target': torch.cat([b['target'] for b in batch]),
        'masked_frac': torch.tensor([b['masked_frac'] for b in batch]),
        'n_tokens': B * Vmax, 'n_real': sum(V),
    }


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        b = to_dev(b, dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model(b)
        m = len(b['target'])
        tot, n = tot + loss.item() * m, n + m
    model.train()
    return tot / n * COORD_SCALE  # cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/pretrain_fps_k16')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--max_tokens', type=int, default=24000)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup_frac', type=float, default=0.05)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--depth', type=int, default=12)
    ap.add_argument('--dec_depth', type=int, default=4)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--mask_ratio', type=float, default=0.6)
    ap.add_argument('--query_pos', choices=['end', 'inplace'], default='end',
                    help='decoder queries appended at the end, or at their Hilbert position')
    ap.add_argument('--dec_bidir', action='store_true', help='bidirectional decoder blocks')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max_steps', type=int, default=0, help='debug: stop after n steps')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = 'cuda'

    ev = load_events()
    tr_idx, te_idx = make_split(len(ev['size']))
    np.savez(f'{args.out}/split.npz', train=tr_idx, test=te_idx)
    xyz_all = ev['data'][:, 1:4]
    codes = [hilbert_codes(xyz_all, 0), hilbert_codes(xyz_all, 1)]
    estats = energy_stats(ev, tr_idx)
    cfg = dict(vars(args), estats=estats)
    json.dump(cfg, open(f'{args.out}/config.json', 'w'), indent=1)

    coll = functools.partial(collate, inplace=args.query_pos == 'inplace')
    ds = PretrainSet(ev, tr_idx, codes, estats, args.K, args.mask_ratio)
    sampler = BucketBatchSampler(ev['size'][tr_idx], args.max_tokens, seed=args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=coll,
                                     num_workers=args.workers, worker_init_fn=worker_init,
                                     pin_memory=True, persistent_workers=True, prefetch_factor=4)
    ds_te = PretrainSet(ev, te_idx, codes, estats, args.K, args.mask_ratio, fixed_seed=1234)
    dl_te = torch.utils.data.DataLoader(
        ds_te, batch_sampler=BucketBatchSampler(ev['size'][te_idx], args.max_tokens, shuffle=False),
        collate_fn=coll, num_workers=4)

    model = BunchMAE(args.d, args.depth, args.dec_depth, args.K, dec_bidir=args.dec_bidir).to(dev)
    n_par = sum(p.numel() for p in model.encoder.parameters())
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and 'order_' not in n and 'mask_token' not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and 'order_' not in n and 'mask_token' not in n)]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.wd},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
    total = args.epochs * len(sampler)
    warm = max(1, int(args.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.99 + 0.01)
    log = open(f'{args.out}/log.txt', 'a')

    def p(msg):
        print(msg, flush=True)
        log.write(msg + '\n'); log.flush()

    p(f'encoder params {n_par/1e6:.2f}M | train events {len(tr_idx)} | batches/epoch {len(sampler)} | total steps {total}')
    step, t0 = 0, time.time()
    hist = []
    for ep in range(args.epochs):
        run, run_n, mf, tok, real = 0.0, 0, [], 0, 0
        for b in dl:
            b = to_dev(b, dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run += loss.item(); run_n += 1
            mf.append(b['masked_frac'].mean().item()); tok += b['n_tokens']; real += b['n_real']
            if step % 100 == 0:
                p(f'ep {ep} step {step}/{total} loss {run/run_n*COORD_SCALE:.3f}cm lr {sched.get_last_lr()[0]:.2e} '
                  f'masked {np.mean(mf):.3f} pad_eff {real/tok:.2f} {time.time()-t0:.0f}s')
            if args.max_steps and step >= args.max_steps:
                p(f'debug stop; {(time.time()-t0)/step*1000:.0f} ms/step, peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GB')
                return
        te = evaluate(model, dl_te, dev)
        hist.append({'epoch': ep, 'train_cd_cm': run / run_n * COORD_SCALE, 'test_cd_cm': te})
        p(f'== epoch {ep} train CD-L1 {run/run_n*COORD_SCALE:.3f} cm | test CD-L1 {te:.3f} cm | {time.time()-t0:.0f}s')
        torch.save({'model': model.state_dict(), 'cfg': cfg, 'epoch': ep}, f'{args.out}/ckpt.pt')
        json.dump(hist, open(f'{args.out}/history.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
