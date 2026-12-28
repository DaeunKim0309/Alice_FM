"""ALICE pieces shared by prepare_alice.py and run_alice_pretrain.py.

- alice_codes: Hilbert codes on the ALICE grid (0.25 cm, 11 bits, offset 256 cm; |x|,|y| < 252, |z| < 235 cm).
  order 0 = H (x,y,z), order 1 = TH (y,x,z). Same construction as the sPHENIX common.hilbert_codes.
- FastPretrainSet: pretrain.PretrainSet with the same bunches computed faster. FPS runs in C (csrc/fps.c,
  identical centers to the numpy loop: 40/40 ALICE events) and KNN uses a KD-tree (identical member sets:
  120/120 events; members come ordered by distance, which the Chamfer loss ignores). The RNG draws are the
  same calls in the same order. Benchmarks: runs/alice_timing_bench_20261217/fast_loader_20261219.
- NerfMamba2 / NerfFusion: the Mamba2 encoders with M3's NeRF + fixed linear embedding (common.NerfLinearEmbed),
  built the same way as common.Encoder(embed='nerf_linear').
"""
import ctypes, math, subprocess
from pathlib import Path
import numpy as np
import torch
from hilbert import encode

ROOT = Path(__file__).resolve().parent
GRID_CM, BITS, OFFSET_CM = 0.25, 11, 256.0


def alice_codes(xyz, order, device=None):
    """device=None/'cpu' is the original CPU path; a CUDA device gives the same integers (checked bit for bit in
    prepare_data.py verify) and is used by prepare_data.py codes."""
    q = torch.floor((torch.as_tensor(np.asarray(xyz), dtype=torch.float64, device=device) + OFFSET_CM) / GRID_CM).long().clamp_(0, 2 ** BITS - 1)
    if order == 1:
        q = q[:, [1, 0, 2]]
    return encode(q, num_dims=3, num_bits=BITS).cpu().numpy().reshape(-1)


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so, src = ROOT / 'build/libfps.so', ROOT / 'csrc/fps.c'
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            so.parent.mkdir(exist_ok=True)
            subprocess.run(['gcc', '-O3', '-march=native', '-fPIC', '-shared', '-o', str(so), str(src)], check=True)
        _LIB = ctypes.CDLL(str(so))
        _LIB.fps.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    return _LIB


def fps_c(xyz, G, start):
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    c = np.empty(G, np.int64); d = np.empty(len(xyz), np.float32)
    _lib().fps(xyz.ctypes.data, len(xyz), G, start, c.ctypes.data, d.ctypes.data)
    return c


from scipy.spatial import cKDTree
from pretrain import PretrainSet, norm_feats, COORD_SCALE


class FastPretrainSet(PretrainSet):
    def __getitem__(self, i):
        rng = np.random.default_rng((self.fixed_seed, i)) if self.fixed_seed is not None else self.rng
        e = self.idx[i]
        s, t = self.ev['off'][e], self.ev['off'][e + 1]
        xyz = np.ascontiguousarray(self.ev['data'][s:t, 1:4], dtype=np.float32); E = self.ev['data'][s:t, 0]
        N, K = len(xyz), self.K
        G = math.ceil(N / K)
        centers = fps_c(xyz, G, int(rng.integers(N)))
        members = cKDTree(xyz).query(xyz[centers], k=K)[1].astype(np.int64)
        nm = max(1, round(self.mask_ratio * G))
        mem = members[rng.choice(G, nm, replace=False)]
        removed = np.zeros(N, dtype=bool); removed[mem.ravel()] = True
        order = int(rng.integers(2))
        code = self.codes[order][s:t]
        vis = np.flatnonzero(~removed); vis = vis[np.argsort(code[vis], kind='stable')]
        cen = xyz[mem].mean(1)
        qcode = self.code_fn(cen, order); qo = np.argsort(qcode, kind='stable')
        mem, cen = mem[qo], cen[qo]
        merged = np.argsort(np.concatenate([code[vis], qcode[qo]]), kind='stable')
        return {'feats': torch.from_numpy(norm_feats(E[vis], xyz[vis], self.estats)), 'merged': torch.from_numpy(merged),
                'order': order, 'centroid': torch.from_numpy(cen / COORD_SCALE),
                'target': torch.from_numpy((xyz[mem] - cen[:, None]) / COORD_SCALE), 'masked_frac': float(removed.mean())}


def nerf_encoders():
    from mamba2_backbone import Mamba2Encoder, FusionEncoder
    from common import NerfLinearEmbed

    class NerfMamba2(Mamba2Encoder):
        def __init__(self, d=256, depth=12, d_state=16):
            super().__init__(d, depth, d_state); self.embed = NerfLinearEmbed(d)

    class NerfFusion(FusionEncoder):
        def __init__(self, d=256, depth=12, d_state=16):
            super().__init__(d, depth, d_state); self.embed = NerfLinearEmbed(d)
    return NerfMamba2, NerfFusion


# Spawned DataLoader workers get the .npy memory maps re-opened by path instead of pickled copies
# (same reducer as run_mamba2_fusion.py).
from multiprocessing.reduction import ForkingPickler


def reopen_memmap(filename, dtype, offset, shape):
    return np.memmap(filename, dtype=dtype, mode='r', offset=offset, shape=shape)


def reduce_memmap(array):
    assert array.flags.c_contiguous
    return reopen_memmap, (str(array.filename), array.dtype, array.offset, array.shape)


ForkingPickler.register(np.memmap, reduce_memmap)
