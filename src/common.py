"""Shared pieces for bunch-masked pretraining on TPC spacepoints.

One spacepoint = one token. Tokens are serialized by Hilbert / Trans-Hilbert order
(PointMamba) and fed to a unidirectional Mamba encoder with a per-order indicator.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

from hilbert import encode as _hilbert_encode  # copied from PointMamba/models/hilbert.py

DATA_DIR = ''  # sPHENIX default of the original repository; unused for ALICE
GRID_CM = 0.25      # Hilbert grid cell; hit spacing along a track is ~0.9 cm
HB_BITS = 10        # 2**10 * 0.25 cm = 256 cm > detector extent
OFFSET_CM = 110.0   # |x|,|y| < 76 cm, |z| < 105 cm
COORD_SCALE = 100.0  # cm -> model units


# ----------------------------------------------------------------------------- data
def load_events(data_dir=DATA_DIR):
    sp = np.load(f'{data_dir}/spacepoints.npz')
    data, size = sp['data'], sp['size']
    return {
        'data': data, 'size': size, 'off': np.concatenate([[0], np.cumsum(size)]),
        'tid': np.load(f'{data_dir}/track_ids.npz')['data'].astype(np.int64),
        'noise': np.load(f'{data_dir}/noise_tags.npz')['data'],
    }


def make_split(n_events, n_train=6000, seed=0):
    perm = np.random.default_rng(seed).permutation(n_events)
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def hilbert_codes(xyz_cm, order):
    """order 0 = hilbert (x,y,z), 1 = hilbert-trans (y,x,z), as in PointMamba."""
    g = torch.floor((torch.as_tensor(xyz_cm, dtype=torch.float64) + OFFSET_CM) / GRID_CM).long()
    g = g.clamp_(0, 2 ** HB_BITS - 1)
    if order == 1:
        g = g[:, [1, 0, 2]]
    return np.concatenate([_hilbert_encode(c, num_dims=3, num_bits=HB_BITS).numpy().reshape(-1)
                           for c in torch.split(g, 1_000_000)])


def energy_stats(ev, idx):
    E = np.concatenate([ev['data'][ev['off'][i]:ev['off'][i + 1], 0] for i in idx])
    logE = np.log(E)
    return float(logE.mean()), float(logE.std())


def norm_feats(E, xyz_cm, estats):
    logE = (np.log(E) - estats[0]) / estats[1]
    return np.concatenate([logE[:, None], xyz_cm / COORD_SCALE], 1).astype(np.float32)


class BucketBatchSampler(torch.utils.data.Sampler):
    """Groups events of similar length so right padding stays small."""

    def __init__(self, lengths, max_tokens, max_batch=10 ** 9, shuffle=True, seed=0):
        self.lengths = np.asarray(lengths)
        self.max_tokens, self.max_batch, self.shuffle = max_tokens, max_batch, shuffle
        self.rng = np.random.default_rng(seed)
        self._n = len(self._make())

    def _make(self):
        keys = self.lengths * (self.rng.uniform(0.9, 1.1, len(self.lengths)) if self.shuffle else 1.0)
        batches, cur, cur_max = [], [], 0
        for i in np.argsort(keys, kind='stable'):
            new_max = max(cur_max, self.lengths[i])
            if cur and (new_max * (len(cur) + 1) > self.max_tokens or len(cur) >= self.max_batch):
                batches.append(cur)
                cur, new_max = [], self.lengths[i]
            cur.append(int(i))
            cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._make())

    def __len__(self):
        return self._n


# ---------------------------------------------------------------------------- model
class PointEmbed(nn.Module):
    """Fourier features of xyz (+ optional extra scalars) -> MLP."""

    def __init__(self, d, n_freq=10, n_extra=0):
        super().__init__()
        self.register_buffer('freqs', (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * n_freq + n_extra, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, xyz, extra=None):
        ang = xyz[..., None] * self.freqs
        f = [xyz, ang.sin().flatten(-2), ang.cos().flatten(-2)]
        if extra is not None:
            f.append(extra)
        return self.mlp(torch.cat(f, -1))


def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = torch.empty(x.shape[0], *([1] * (x.ndim - 1)), device=x.device).bernoulli_(1 - p)
    return x * keep / (1 - p)


class Block(nn.Module):
    """Pre-norm residual Mamba block. Returns (residual stream, mixer output)."""

    def __init__(self, d, d_state=16, drop_path=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mixer = Mamba(d_model=d, d_state=d_state, d_conv=4, expand=2)
        self.dp = drop_path

    def forward(self, x):
        z = self.mixer(self.norm(x))
        return x + drop_path(z, self.dp, self.training), z


class BiBlock(nn.Module):
    """Bidirectional Mamba block (decoder only): forward pass + pass over the per-sample
    reversed sequence. `rev` (B,L) reverses only the real tokens and keeps padding at the end."""

    def __init__(self, d, d_state=16, drop_path=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fwd = Mamba(d_model=d, d_state=d_state, d_conv=4, expand=2)
        self.bwd = Mamba(d_model=d, d_state=d_state, d_conv=4, expand=2)
        self.dp = drop_path

    def forward(self, x, rev):
        h = self.norm(x)
        idx = rev[..., None].expand_as(h)
        z = self.fwd(h) + self.bwd(h.gather(1, idx)).gather(1, idx)
        return x + drop_path(z, self.dp, self.training), z


def reverse_index(lengths, L):
    j = torch.arange(L, device=lengths.device)[None]
    n = lengths[:, None]
    return torch.where(j < n, n - 1 - j, j)


class NerfLinearEmbed(nn.Module):
    """FM4NPP M3's input embedding (fm4npp EmbedderAdd, pe_method='nerf', learnable_projection=False)
    on our inputs: NeRF features [x, sin(2^k x), cos(2^k x)], k=0..9 (63 dims, no pi), times a fixed
    N(0,1) projection, plus a fixed N(0,1) projection of the energy scalar. Buffers: saved, never trained.
    The projections are drawn from their own generator so the global RNG (hence the rest of the model's
    seeded init) is unchanged; `seed` defaults to the current torch.initial_seed()."""

    def __init__(self, d, n_freq=10, seed=None):
        super().__init__()
        g = torch.Generator().manual_seed(torch.initial_seed() if seed is None else seed)
        self.register_buffer('freqs', 2.0 ** torch.linspace(0., n_freq - 1, n_freq), persistent=False)
        self.register_buffer('proj_e', torch.randn(1, d, generator=g))
        self.register_buffer('proj_pos', torch.randn(3 + 6 * n_freq, d, generator=g))

    def forward(self, xyz, extra):
        f = [xyz]
        for w in self.freqs:
            f += [torch.sin(xyz * w), torch.cos(xyz * w)]
        return extra @ self.proj_e + torch.cat(f, -1) @ self.proj_pos


class Encoder(nn.Module):
    def __init__(self, d=256, depth=12, d_state=16, drop_path_rate=0.1, embed='fourier_mlp'):
        super().__init__()
        self.embed = PointEmbed(d, n_extra=1)
        if embed == 'nerf_linear':
            # Built after PointEmbed so the global RNG advances exactly as in the default model:
            # order indicator, Mamba blocks (and a pretraining decoder) get identical seeded weights.
            self.embed = NerfLinearEmbed(d)
        elif embed != 'fourier_mlp':
            raise ValueError(f'Unknown embed: {embed}')
        # order indicator (PointMamba OrderScale): one (gamma, beta) per order
        self.order_gamma = nn.Parameter(1 + 0.02 * torch.randn(2, d))
        self.order_beta = nn.Parameter(0.02 * torch.randn(2, d))
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([Block(d, d_state, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(d)

    def forward(self, feats, order_id, return_layers=False):
        """feats (B,L,4) = [logE, x, y, z]; order_id (B,L) in {0,1}. Right padding only."""
        x = self.embed(feats[..., 1:], feats[..., :1])
        x = x * self.order_gamma[order_id] + self.order_beta[order_id]
        layers = []
        for blk in self.blocks:
            x, z = blk(x)
            if return_layers:
                layers.append(z)
        return self.norm(x), layers


def chamfer_l1(pred, target):
    """PointMamba's ChamferDistanceL1: mean of nearest-neighbour distances, both ways / 2."""
    d = ((pred.float()[:, :, None] - target.float()[:, None]) ** 2).sum(-1).add(1e-10).sqrt()
    return (d.min(2).values.mean() + d.min(1).values.mean()) / 2


class BunchMAE(nn.Module):
    def __init__(self, d=256, depth=12, dec_depth=4, K=16, d_state=16, drop_path_rate=0.1, dec_bidir=False):
        super().__init__()
        self.K, self.dec_bidir = K, dec_bidir
        self.encoder = Encoder(d, depth, d_state, drop_path_rate)
        self.dec_pos = PointEmbed(d)
        self.mask_token = nn.Parameter(torch.zeros(1, d))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        blk = BiBlock if dec_bidir else Block
        self.dec_blocks = nn.ModuleList([blk(d, d_state) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, K * 3)

    def forward(self, b):
        feats, order = b['feats'], b['order']
        B, Vmax, _ = feats.shape
        h, _ = self.encoder(feats, order[:, None].expand(B, Vmax))
        # decoder input per sample: visible tokens + one query per masked bunch, arranged by
        # b['dec_idx'] (queries appended at the end, or interleaved at their Hilbert position),
        # followed by right padding
        vis = h + self.dec_pos(feats[..., 1:])
        q = self.mask_token + self.dec_pos(b['centroid'])           # (B, Mmax, d)
        src = torch.cat([vis.flatten(0, 1), q.flatten(0, 1), vis.new_zeros(1, vis.shape[-1])])
        x = src[b['dec_idx']]                                        # (B, Lmax, d)
        rev = reverse_index(b['dec_len'], x.shape[1]) if self.dec_bidir else None
        for blk in self.dec_blocks:
            x, _ = blk(x, rev) if self.dec_bidir else blk(x)
        x = self.dec_norm(x)
        qout = x.flatten(0, 1)[b['query_pos']]                       # (sum M, d)
        pred = self.head(qout).view(-1, self.K, 3)
        return chamfer_l1(pred, b['target']), pred
