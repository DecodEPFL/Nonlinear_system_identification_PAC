"""
models/unstable_ssm.py — deep SSM WITHOUT the stability parameterization.

Same architecture family as the certified/LRU DeepSSM (stacked layers of a
diagonal complex linear recurrence + GLU feed-forward with skip), but the
eigenvalue magnitudes are UNCONSTRAINED: lambda = exp(nu + i*theta) with nu a
free real parameter, so |lambda| = e^nu may exceed 1. The class can therefore
represent open-loop UNSTABLE dynamics — which the standard LRU cannot, since it
parameterizes |lambda| = exp(-exp(nu)) < 1 by construction.

Intended as the "generic unstable SSM" baseline: no stability certificate of
any kind. Like the black-box baselines it operates on whitened signals
(set_norm_stats), and the interface mirrors the other operators
(reset / forward single step / run) so ClosedLoopSystem can wrap it; x0 is fed
as constant extra input channels exactly like SSMOperator(augment_x0=True).
"""
import torch
import torch.nn as nn

from .nonlinear_baselines import _NormMixin


class _UnstableSSMLayer(nn.Module):
    def __init__(self, d_model, d_state, r_init=(0.7, 0.9)):
        super().__init__()
        u = torch.rand(d_state)
        r0 = r_init[0] + (r_init[1] - r_init[0]) * u
        self.nu = nn.Parameter(torch.log(r0))                    # |lambda| = e^nu, UNCONSTRAINED
        self.theta = nn.Parameter(2 * torch.pi * torch.rand(d_state))
        self.B = nn.Linear(d_model, 2 * d_state)                 # input -> (Re, Im) drive
        self.C = nn.Linear(2 * d_state, d_model)                 # (Re, Im) state -> features
        self.ff = nn.Linear(d_model, 2 * d_model)                # GLU feed-forward
        self.norm_skip = nn.Parameter(torch.ones(1))

    def _lam(self):
        return torch.polar(torch.exp(self.nu), self.theta)       # complex (d_state,)

    def step(self, x, u_t):
        """x: (B, d_state) complex; u_t: (B, d_model) -> (x+, y_t)."""
        bu = self.B(u_t)
        drive = torch.complex(bu[..., ::2], bu[..., 1::2])
        x = x * self._lam() + drive
        feats = self.C(torch.cat([x.real, x.imag], dim=-1))
        h = u_t * self.norm_skip + feats
        a, b = self.ff(h).chunk(2, dim=-1)
        return x, h + a * torch.sigmoid(b)                       # GLU + skip

    def init_state(self, batch, device):
        return torch.zeros(batch, self.nu.numel(), dtype=torch.cfloat, device=device)


class UnstableSSM(nn.Module, _NormMixin):
    """Stacked unconstrained-SSM layers; drop-in for the other operators."""

    def __init__(self, input_dim, output_dim, state_dim=8, d_model=8, n_layers=3,
                 initialization_std=0.1):
        super().__init__()
        self.input_dim, self.output_dim = input_dim, output_dim
        self.state_dim = output_dim
        self.d_in = input_dim + output_dim                       # x0 augmentation channels
        self.embed = nn.Linear(self.d_in, d_model)
        self.layers = nn.ModuleList([_UnstableSSMLayer(d_model, state_dim)
                                     for _ in range(n_layers)])
        self.readout = nn.Linear(d_model, output_dim)
        self._init_norm_buffers(input_dim, output_dim)

    # ---- stateful step interface (for ClosedLoopSystem) ----
    def y0_from_x0(self, x0):
        return x0[..., :self.output_dim]

    def reset(self, x0=None, batch_size=1):
        if x0 is None:
            x0 = torch.zeros(batch_size, 1, self.state_dim)
        y0n = self._norm_y(self.y0_from_x0(x0))
        self.x0_aug = y0n.reshape(x0.shape[0], -1)[:, :self.output_dim]
        self._states = [l.init_state(x0.shape[0], x0.device) for l in self.layers]
        self._ylast = self.y0_from_x0(x0)                        # strict causality: 1-step lag
        self.x = x0

    def _step_core(self, u_flat_n):
        h = self.embed(torch.cat([u_flat_n, self.x0_aug], dim=-1))
        for i, l in enumerate(self.layers):
            self._states[i], h = l.step(self._states[i], h)
        return self.readout(h)

    def forward(self, u_step):
        """u_step: (B, 1, input_dim) -> (B, 1, output_dim), strictly causal."""
        y_out = self._ylast
        u_n = self._norm_u(u_step)[:, 0, :]
        y_new = self._denorm_y(self._step_core(u_n).unsqueeze(1))
        self._ylast = y_new
        return y_out

    def run(self, x0, u_seq, y0=None):
        """Open-loop rollout (B, H, input_dim) -> (B, H, output_dim), strictly causal."""
        self.reset(x0=x0)
        B, H, _ = u_seq.shape
        u_n = self._norm_u(u_seq)
        ys = [self.y0_from_x0(x0).reshape(B, 1, self.output_dim)]
        for t in range(H - 1):
            ys.append(self._denorm_y(self._step_core(u_n[:, t, :]).unsqueeze(1)))
        return torch.cat(ys, dim=1)
