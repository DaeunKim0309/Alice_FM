"""Track-finding adapter on a frozen encoder, evaluated with ARI.

Downstream input (PointMamba fine-tune layout): [Hilbert sequence | Trans-Hilbert sequence],
each half with its own order indicator, run through the frozen encoder. Each spacepoint's
feature is taken from the back (Trans-Hilbert) half and mapped back to its original ID.
The head, losses, matcher and point assignment are FM4NPP's own (PP_collision/train/downstream),
with FM4NPP's tracking config values; ARI is per event against raw track_ids (noise included),
as in FM4NPP's evaluation.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.init as init
from sklearn.metrics import adjusted_rand_score

from fm4npp_path import FM4NPP  # noqa: E402  puts PP_collision on sys.path
from trackinghead import MambaAttentionHead  # noqa: E402
from loss import PointHungarianMatcher, compute_point_loss, assign_points_to_masks  # noqa: E402

from common import (load_events, hilbert_codes, norm_feats, BucketBatchSampler, Encoder)  # noqa: E402

W = dict(matched_ce=0.5, unmatched_ce=0.1, dice=1.0, focal=30.0)  # mamba_tracking.yaml


class TFSet(torch.utils.data.Dataset):
    def __init__(self, ev, idx, codes, estats):
        self.ev, self.idx, self.codes, self.estats = ev, idx, codes, estats

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        e = self.idx[i]
        s, t = self.ev['off'][e], self.ev['off'][e + 1]
        d = self.ev['data'][s:t]
        return {
            'feats': torch.from_numpy(norm_feats(d[:, 0], d[:, 1:4], self.estats)),
            'p0': torch.from_numpy(np.argsort(self.codes[0][s:t], kind='stable')),
            'p1': torch.from_numpy(np.argsort(self.codes[1][s:t], kind='stable')),
            'tid': torch.from_numpy(self.ev['tid'][s:t]),
            'noise': torch.from_numpy(self.ev['noise'][s:t]),
        }


def collate(batch, order_mode="h_th"):
    """Serialize H+TH (default) or TH alone, gathering features in original hit order."""
    if order_mode not in ("h_th", "th"):
        raise ValueError(f"Unknown tracking order mode: {order_mode}")
    B = len(batch)
    Ns = [len(b['feats']) for b in batch]
    Nmax = max(Ns)
    copies = 2 if order_mode == "h_th" else 1
    seq = torch.zeros(B, copies * Nmax, 4)
    oid = torch.zeros(B, copies * Nmax, dtype=torch.long)
    gidx = torch.zeros(B, Nmax, dtype=torch.long)
    tid = torch.full((B, Nmax), -1, dtype=torch.long)
    noise = torch.zeros(B, Nmax, dtype=torch.bool)
    valid = torch.zeros(B, Nmax, dtype=torch.bool)
    for i, b in enumerate(batch):
        N = Ns[i]
        start = N if order_mode == 'h_th' else 0
        if start:
            seq[i, :N] = b['feats'][b['p0']]
        seq[i, start:start + N] = b['feats'][b['p1']]
        oid[i, start:start + N] = 1
        inv1 = torch.empty(N, dtype=torch.long)
        inv1[b['p1']] = torch.arange(N)
        gidx[i, :N] = start + inv1      # TH position of each original point
        tid[i, :N], noise[i, :N], valid[i, :N] = b['tid'], b['noise'], True
    return {'seq': seq, 'oid': oid, 'gidx': gidx, 'tid': tid, 'noise': noise, 'valid': valid, 'N': Ns}


@torch.no_grad()
def backbone_features(enc, b):
    if hasattr(enc, 'tracking_features'):
        return enc.tracking_features(b)
    _, layers = enc(b['seq'], b['oid'], return_layers=True)
    f = torch.stack(layers)                                  # (L, B, 2Nmax, d)
    L, B, _, d = f.shape
    idx = b['gidx'][None, :, :, None].expand(L, B, b['gidx'].shape[1], d)
    return f.gather(2, idx)                                   # (L, B, Nmax, d)


def make_targets(b):
    out = []
    Nmax = b['valid'].shape[1]
    for i, N in enumerate(b['N']):
        _, inv = torch.unique(b['tid'][i, :N], return_inverse=True)
        oh = F.one_hot(inv).float().T                         # (n_gt, N)
        m = oh.new_zeros(oh.shape[0], Nmax)
        m[:, :N] = oh
        out.append({'masks': m, 'labels': torch.ones(oh.shape[0], dtype=torch.long, device=m.device)})
    return out


def head_loss(pred, targets, valid, matcher):
    def one(cp, mp):
        l = compute_point_loss({'pred_probs': cp, 'pred_masks': mp.permute(0, 2, 1)},
                               targets, valid, matcher, no_object_class=0)
        return (l['loss_matched_ce'] * W['matched_ce'] + l['loss_unmatched_ce'] * W['unmatched_ce']
                + l['loss_dice'] * W['dice'] + l['loss_focal'] * W['focal'])
    loss = one(pred['class_probs'], pred['mask_probs'])
    for a in pred['aux_list']:
        loss = loss + one(a['class_probs'], a['mask_probs'])
    return loss


def init_head(model, num_layers=3):
    """FM4NPP's initialize_mamba2() as applied to the tracking head."""
    for name, p in model.named_parameters():
        if 'A' in name:
            init.uniform_(p, -0.1 / num_layers, 0.1 / num_layers)
        elif 'D' in name:
            init.normal_(p, mean=0.1, std=0.02)
        elif 'conv1d.weight' in name:
            init.kaiming_uniform_(p, mode='fan_in', nonlinearity='linear')
        elif 'out_proj.weight' in name or 'in_proj.weight' in name:
            init.xavier_uniform_(p, gain=1.0 / (num_layers ** 0.5))
        elif 'norm.weight' in name:
            init.ones_(p)
        elif 'bias' in name:
            init.zeros_(p)


@torch.no_grad()
def evaluate(enc, head, loader, dev, save=None, limit=None):
    head.eval()
    ari, ari_sig = [], []
    for k, b in enumerate(loader):
        if limit and k >= limit:
            break
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            feat = backbone_features(enc, b)
            pred = head(None, feat, padding_mask=b['valid'], pretrain=True)
        res = assign_points_to_masks({'pred_probs': pred['class_probs'].float(),
                                      'pred_masks': pred['mask_probs'].float().permute(0, 2, 1)}, option=2)
        for i, N in enumerate(b['N']):
            a = res['assignments'][i, :N].cpu().numpy()
            t = b['tid'][i, :N].cpu().numpy()
            s = ~b['noise'][i, :N].cpu().numpy()
            ari.append(adjusted_rand_score(t, a))
            ari_sig.append(adjusted_rand_score(t[s], a[s]) if s.sum() > 1 else np.nan)
    head.train()
    if save:
        np.savez(save, ari=np.array(ari), ari_signal=np.array(ari_sig))
    return float(np.mean(ari)), float(np.nanmean(ari_sig))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pretrain_dir', default='runs/pretrain_fps_k16')
    ap.add_argument('--random_init', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--min_lr', type=float, default=1e-5)
    ap.add_argument('--warmup_frac', type=float, default=0.1)
    ap.add_argument('--eval_every', type=int, default=5)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = 'cuda'

    cfg = json.load(open(f'{args.pretrain_dir}/config.json'))
    sp = np.load(f'{args.pretrain_dir}/split.npz')
    tr_idx, te_idx = sp['train'], sp['test']
    ev = load_events()
    xyz_all = ev['data'][:, 1:4]
    codes = [hilbert_codes(xyz_all, 0), hilbert_codes(xyz_all, 1)]
    estats = tuple(cfg['estats'])

    enc = Encoder(cfg['d'], cfg['depth']).to(dev)
    if not args.random_init:
        sd = torch.load(f'{args.pretrain_dir}/ckpt.pt', map_location=dev)['model']
        enc.load_state_dict({k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')})
    enc.eval().requires_grad_(False)

    head = MambaAttentionHead(input_dim=cfg['d'], num_layers=0, num_embedder_layers=0, d_state=64,
                              d_conv=4, expand=2, num_feature_layers=cfg['depth'], num_prototypes=150,
                              embed_method='add', dropout=0.1).to(dev)
    init_head(head, 3)
    matcher = PointHungarianMatcher(cost_class=W['matched_ce'], cost_dice=W['dice'], cost_focal=W['focal'])

    ds = TFSet(ev, tr_idx, codes, estats)
    sampler = BucketBatchSampler(ev['size'][tr_idx], max_tokens=10 ** 9, max_batch=args.batch, seed=args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=6,
                                     pin_memory=True, persistent_workers=True)
    dl_te = torch.utils.data.DataLoader(
        TFSet(ev, te_idx, codes, estats), batch_size=1, collate_fn=collate, num_workers=4)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(sampler)
    warm = max(1, int(args.warmup_frac * total))
    r = args.min_lr / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else r + (1 - r) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    log = open(f'{args.out}/log.txt', 'a')

    def p(msg):
        print(msg, flush=True)
        log.write(msg + '\n'); log.flush()

    p(f"backbone {'random init' if args.random_init else args.pretrain_dir} | head params "
      f"{sum(q.numel() for q in head.parameters())/1e6:.2f}M | steps/epoch {len(sampler)} | total {total}")
    step, t0, hist = 0, time.time(), []
    for ep in range(args.epochs):
        run, n = 0.0, 0
        for b in dl:
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            targets = make_targets(b)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feat = backbone_features(enc, b)
                pred = head(None, feat, padding_mask=b['valid'], pretrain=True)
                loss = head_loss(pred, targets, b['valid'], matcher)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run += loss.item(); n += 1
            if step % 200 == 0:
                p(f'ep {ep} step {step}/{total} loss {run/n:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s')
            if args.max_steps and step >= args.max_steps:
                p(f'debug stop; {(time.time()-t0)/step*1000:.0f} ms/step, peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GB')
                t1 = time.time()
                p(f'debug eval (20 events): ARI/signal {evaluate(enc, head, dl_te, dev, limit=20)} {time.time()-t1:.1f}s')
                return
        rec = {'epoch': ep, 'train_loss': run / n}
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            last = ep == args.epochs - 1
            rec['ari'], rec['ari_signal'] = evaluate(enc, head, dl_te, dev, save=f'{args.out}/ari_per_event.npz' if last else None)
            p(f"== epoch {ep} loss {run/n:.4f} | test ARI {rec['ari']:.4f} (signal-only {rec['ari_signal']:.4f}) | {time.time()-t0:.0f}s")
        else:
            p(f'== epoch {ep} loss {run/n:.4f} | {time.time()-t0:.0f}s')
        hist.append(rec)
        json.dump(hist, open(f'{args.out}/history.json', 'w'), indent=1)
    torch.save({'head': head.state_dict(), 'args': vars(args)}, f'{args.out}/head.pt')


if __name__ == '__main__':
    main()
