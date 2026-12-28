"""M3-compatible mixer/norm/dropout with our point embedding and order indicators."""
import torch
from torch import nn
import fm4npp_path  # noqa: F401  puts PP_collision on sys.path
from common import Encoder, PointEmbed
from fm4npp.models.mamba2 import Mamba2
from fm4npp.models.rmsnorm import RMSNorm
from run_fusion_tracking import IndependentEncoder


class Block(nn.Module):
    def __init__(self, d, d_state=16):
        super().__init__()
        self.norm = RMSNorm(d)
        self.mixer = Mamba2(d_model=d, d_state=d_state, d_conv=4, expand=2)
        if not self.mixer.use_mem_eff_path:
            raise RuntimeError('This experiment requires the fused Mamba2 kernel')
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        z = self.dropout(self.mixer(self.norm(x)))
        return x + z, z


class Mamba2Encoder(Encoder):
    def __init__(self, d=256, depth=12, d_state=16):
        nn.Module.__init__(self)
        self.embed = PointEmbed(d, n_extra=1)
        self.order_gamma = nn.Parameter(1 + 0.02 * torch.randn(2, d))
        self.order_beta = nn.Parameter(0.02 * torch.randn(2, d))
        self.blocks = nn.ModuleList([Block(d, d_state) for _ in range(depth)])
        self.norm = RMSNorm(d)


class FusionEncoder(Mamba2Encoder):
    tracking_features = IndependentEncoder.tracking_features
