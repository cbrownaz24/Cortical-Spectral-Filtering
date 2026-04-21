import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class CSFLayer(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        filters: np.ndarray,
        nonlin: str = "gelu",
        dropout: float = 0.0,
        trainable_filters: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.k, self.W = filters.shape

        phi = torch.as_tensor(filters, dtype=torch.float32).contiguous()
        if trainable_filters:
            self.phi = nn.Parameter(phi.clone())
        else:
            self.register_buffer("phi", phi)

        self.combiner = nn.Linear(self.k * self.d_in, self.d_out, bias=True)
        nn.init.xavier_uniform_(self.combiner.weight, gain=0.3)
        nn.init.zeros_(self.combiner.bias)

        self.nonlin = {
            "gelu": F.gelu, "relu": F.relu, "tanh": torch.tanh,
            "silu": F.silu, "identity": lambda x: x,
        }[nonlin]
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, T, D = z.shape
        assert D == self.d_in

        x = z.transpose(1, 2).contiguous()              # (B, D, T)
        xp = F.pad(x, (self.W - 1, 0))

        phi = self.phi                                   # (k, W)
        phi_flipped = phi.flip(-1)                       # (k, W)
        w = phi_flipped.unsqueeze(0).expand(D, -1, -1)   # (D, k, W)
        w = w.reshape(D * self.k, 1, self.W)             # (D*k, 1, W)

        y = F.conv1d(xp, w, groups=D)                    # (B, D*k, T)
        y = y.transpose(1, 2).contiguous()               # (B, T, D*k)

        h = self.combiner(y)                             # (B, T, d_out)
        h = self.nonlin(h)
        h = self.drop(h)
        return h

class SpeLDS(nn.Module):
    def __init__(
        self,
        n_neurons: int,
        filters: np.ndarray,
        d: int = 32,
        dropout: float = 0.2,
        n_layers: int = 1,
        out_dim: int = 2,
        trainable_filters: bool = False,
    ):
        super().__init__()
        self.d = d
        self.n_layers = n_layers

        self.encoder = nn.Linear(n_neurons, d, bias=True)
        self.enc_ln = nn.LayerNorm(d)
        self.enc_drop = nn.Dropout(dropout)

        self.csf_blocks = nn.ModuleList([
            CSFLayer(
                d_in=d, d_out=d, filters=filters,
                nonlin="gelu", dropout=dropout,
                trainable_filters=trainable_filters,
            ) for _ in range(n_layers)
        ])
        self.block_lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])

        self.readout = nn.Linear(d, out_dim)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        z = self.enc_drop(self.enc_ln(self.encoder(spikes)))
        for csf, ln in zip(self.csf_blocks, self.block_lns):
            z = ln(z + csf(z))
        return self.readout(z)

    def latent(self, spikes: torch.Tensor) -> torch.Tensor:
        z = self.enc_ln(self.encoder(spikes))
        for csf, ln in zip(self.csf_blocks, self.block_lns):
            z = ln(z + csf(z))
        return z

    def freeze_dynamics(self):
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for p in self.enc_ln.parameters():
            p.requires_grad_(False)
        for block in self.csf_blocks:
            for p in block.parameters():
                p.requires_grad_(False)
        for ln in self.block_lns:
            for p in ln.parameters():
                p.requires_grad_(False)

    def n_params(self, trainable_only: bool = True) -> int:
        ps = self.parameters()
        if trainable_only:
            ps = (p for p in ps if p.requires_grad)
        return sum(p.numel() for p in ps)

if __name__ == "__main__":
    from cortical_filters import CorticalSector, cortical_spectral_filters

    W = 100
    sector = CorticalSector(
        r_min=0.95, r_max=0.995,
        theta_min=2 * np.pi * 1.0 * 0.005,
        theta_max=2 * np.pi * 3.0 * 0.005,
        dt=0.005,
    )
    _, filters = cortical_spectral_filters(sector, W, k=sector.kstar(W))
    model = SpeLDS(n_neurons=130, filters=filters, d=32, n_layers=1)
    print(f"n_params = {model.n_params():,}")
    x = torch.randn(4, 140, 130)
    y = model(x)
    print(f"Output shape: {y.shape}   (expect (4, 140, 2))")

    for nL in [1, 2, 3]:
        m = SpeLDS(130, filters, d=32, n_layers=nL)
        print(f"n_layers={nL}: {m.n_params():,} params")
