"""
models/nonlinear_baselines.py — standard nonlinear closed-loop sysID baselines.

Provides three black-box models used as comparators against indirect ICI:

* NARXModel    — MLP with one-step-ahead prediction error training, rolled out
                  as a simulator at test time. Classical sysID baseline.
* GRUModel     — recurrent black-box (GRU + linear readout), simulation MSE.
* NOEModel     — same MLP as NARX but trained with rollout (Nonlinear Output Error).

All three use the plant input `u_t` as their regressor (just like baseline /
direct_ICI), so they all inherit the closed-loop correlation bias whenever the
training data was collected under feedback with non-zero output noise. The
contrast against `indirect_ICI` (which uses the exogenous reference `r`) is the
point of the comparison.

Interface convention:
* `.run(x0, u_in)` simulates the model open-loop and returns `y_traj` of shape
  `(batch, horizon, output_dim)`. `x0` is accepted for signature compatibility
  with ContractiveREN but is not used by these black-box baselines.
* `.forward_step(u_step)` advances one step (used by external CL wrappers if
  needed). Internal state lives in the module.
* `.reset(batch_size, device)` resets internal state.

These are deliberately minimal: no normalization, no scheduled sampling, no
fancy regularization. They are intended as fair, plain baselines so the bias
contrast is the only thing being measured.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ----------------------------- shared utilities -----------------------------

def _mlp(in_dim: int, out_dim: int, hidden: int, depth: int, activation=nn.Tanh):
    layers = []
    prev = in_dim
    for _ in range(depth):
        layers += [nn.Linear(prev, hidden), activation()]
        prev = hidden
    layers += [nn.Linear(prev, out_dim)]
    return nn.Sequential(*layers)


class _NormMixin:
    """Adds optional input/output normalization to a BB model.

    Stats are stored as non-learnable buffers (so they're saved with the state_dict
    via `register_buffer`). When `set_norm_stats(u_mean, u_std, y_mean, y_std)` has
    been called, `_norm_u(u)` whitens the input and `_denorm_y(y)` undoes the
    normalization on the output. Without this calibration the network operates in
    whatever scale the data is in, which is fine for small-scale inputs but breaks
    plain MLPs/GRUs when `u` or `y` has magnitude of order 10+.
    """
    def _init_norm_buffers(self, input_dim: int, output_dim: int):
        self.register_buffer('u_mean', torch.zeros(input_dim))
        self.register_buffer('u_std',  torch.ones(input_dim))
        self.register_buffer('y_mean', torch.zeros(output_dim))
        self.register_buffer('y_std',  torch.ones(output_dim))

    def set_norm_stats(self, u_mean: torch.Tensor, u_std: torch.Tensor,
                       y_mean: torch.Tensor, y_std: torch.Tensor, eps: float = 1e-6):
        """Set normalization stats. All inputs should be 1D tensors of size input_dim / output_dim."""
        self.u_mean.copy_(u_mean.detach().view(-1))
        self.u_std.copy_(torch.clamp(u_std.detach().view(-1), min=eps))
        self.y_mean.copy_(y_mean.detach().view(-1))
        self.y_std.copy_(torch.clamp(y_std.detach().view(-1), min=eps))

    def _norm_u(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.u_mean) / self.u_std

    def _denorm_y(self, y_norm: torch.Tensor) -> torch.Tensor:
        return y_norm * self.y_std + self.y_mean

    def _norm_y(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.y_mean) / self.y_std


# --------------------------------- NARX ------------------------------------

class NARXModel(nn.Module, _NormMixin):
    """NARX with MLP function approximator.

    Regressor (in normalized space): [y_{t-1}, ..., y_{t-p}, u_t, ..., u_{t-q}].
    Target:    y_t = f_theta(regressor), then denormalized to output space.

    Normalization stats can be set via `set_norm_stats(...)` (recommended for
    real-world scales). With identity stats the model behaves as a plain NARX.
    """

    def __init__(self, input_dim: int, output_dim: int,
                 p: int = 4, q: int = 4,
                 hidden_dim: int = 64, depth: int = 2, activation=nn.Tanh):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.p = int(p)
        self.q = int(q)
        self.state_dim = output_dim
        in_dim = self.p * output_dim + (self.q + 1) * input_dim
        self.net = _mlp(in_dim, output_dim, hidden_dim, depth, activation=activation)
        self._init_norm_buffers(input_dim, output_dim)

    def _build_feat(self, y_lags_norm: torch.Tensor, u_lags_norm: torch.Tensor) -> torch.Tensor:
        B = y_lags_norm.shape[0]
        return torch.cat([y_lags_norm.reshape(B, -1),
                          u_lags_norm.reshape(B, -1)], dim=-1)

    @staticmethod
    def _y0_pad(y0: torch.Tensor, p: int) -> torch.Tensor:
        """Replicate the initial output across the p past lags ("system at rest at y0").
        y0 shape: (B, 1, output_dim) → returns (B, p, output_dim)."""
        return y0.expand(-1, p, -1)

    # ---- Stateful step interface (for ClosedLoopSystem wrapping) ----
    def y0_from_x0(self, x0: torch.Tensor) -> torch.Tensor:
        """Initial output as a function of initial state. For this plant family,
        output = state[:, :, :output_dim] (px, py, vx, vy are the first 4 state
        components). Plant-dependent; override if your output is a different
        projection of the state.
        """
        return x0[..., :self.output_dim]

    def reset(self, x0=None, batch_size: int = 1):
        if x0 is None:
            raise ValueError('NARXModel.reset requires x0 for state initialization.')
        B = x0.shape[0]
        device, dtype = x0.device, x0.dtype
        y0 = self.y0_from_x0(x0)             # (B, 1, output_dim)
        y0_n = self._norm_y(y0)
        # y history: newest first (index 0 = most recent prior output)
        self.y_hist_n = y0_n.expand(-1, self.p, -1).contiguous()
        # u history: newest at index 0
        self.u_hist_n = torch.zeros(B, self.q + 1, self.input_dim,
                                    device=device, dtype=dtype)
        self.x = x0

    def forward(self, u_step: torch.Tensor) -> torch.Tensor:
        """One-step forward in original scale. u_step shape (B, 1, input_dim)."""
        B = u_step.shape[0]
        u_n = self._norm_u(u_step)
        # newest u at index 0, then existing history shifted right (drop oldest)
        self.u_hist_n = torch.cat([u_n, self.u_hist_n[:, :self.q, :]], dim=1)
        feat = torch.cat([self.y_hist_n.reshape(B, -1),
                          self.u_hist_n.reshape(B, -1)], dim=-1)
        y_pred_n = self.net(feat).unsqueeze(1)
        # shift y history: newest predicted y at index 0
        self.y_hist_n = torch.cat([y_pred_n, self.y_hist_n[:, :self.p - 1, :]], dim=1)
        return self._denorm_y(y_pred_n)

    def one_step_forward(self, u_seq: torch.Tensor, y_seq: torch.Tensor) -> torch.Tensor:
        """Teacher-forced one-step predictions. Warm-starts y history with the true y_0
        (= y_seq[:, 0:1, :]) replicated across the p past lags, matching what the BB
        sees at test time."""
        B, T, _ = u_seq.shape
        device, dtype = u_seq.device, u_seq.dtype
        u_n = self._norm_u(u_seq)
        y_n = self._norm_y(y_seq)
        y0_pad_n = self._y0_pad(y_n[:, 0:1, :], self.p)
        u_pad_n  = torch.zeros(B, self.q, self.input_dim, device=device, dtype=dtype)
        y_hist = torch.cat([y0_pad_n, y_n], dim=1)
        u_hist = torch.cat([u_pad_n, u_n], dim=1)
        outs = []
        for t in range(T):
            y_lags = y_hist[:, t:t + self.p, :]
            u_lags = u_hist[:, t:t + self.q + 1, :]
            outs.append(self.net(self._build_feat(y_lags, u_lags)).unsqueeze(1))
        return self._denorm_y(torch.cat(outs, dim=1))

    def run(self, x0, u_seq: torch.Tensor, y0: torch.Tensor = None) -> torch.Tensor:
        """Open-loop rollout in original scale. `y0` is the initial output (B, 1, output_dim).
        If None, falls back to the y_mean buffer broadcast — i.e., the "no IC info"
        baseline. Provide y0 for fair comparison with state-aware methods (e.g. RENs)."""
        B, T, _ = u_seq.shape
        device, dtype = u_seq.device, u_seq.dtype
        u_n = self._norm_u(u_seq)
        if y0 is None:
            y0 = self.y0_from_x0(x0)
        y0_n = self._norm_y(y0)
        y0_pad_n = self._y0_pad(y0_n, self.p)
        u_pad_n  = torch.zeros(B, self.q, self.input_dim, device=device, dtype=dtype)
        y_hist_n = torch.cat([y0_pad_n, torch.zeros(B, T, self.output_dim,
                                                    device=device, dtype=dtype)], dim=1)
        u_hist_n = torch.cat([u_pad_n, u_n], dim=1)
        outs = []
        for t in range(T):
            y_lags = y_hist_n[:, t:t + self.p, :]
            u_lags = u_hist_n[:, t:t + self.q + 1, :]
            y_pred_n = self.net(self._build_feat(y_lags, u_lags))
            y_hist_n[:, t + self.p, :] = y_pred_n
            outs.append(y_pred_n.unsqueeze(1))
        return self._denorm_y(torch.cat(outs, dim=1))


# ---------------------------------- GRU ------------------------------------

class GRUModel(nn.Module, _NormMixin):
    """GRU black-box model: (h_t, y_t) = GRU(h_{t-1}, u_t).

    With normalization, the GRU operates on whitened inputs and outputs are
    denormalized back to original scale.
    """

    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.state_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.readout = nn.Linear(hidden_dim, output_dim)
        # Learned projection from initial output y0 to initial GRU hidden state.
        # Without this, every trajectory starts from h=0 which means the first
        # predicted output is biased toward the dataset mean.
        self.h0_proj = nn.Linear(output_dim, num_layers * hidden_dim)
        self._init_norm_buffers(input_dim, output_dim)

    def _init_h(self, y0: torch.Tensor) -> torch.Tensor:
        """y0: (B, 1, output_dim) in original scale → h0: (num_layers, B, hidden_dim)."""
        B = y0.shape[0]
        y0_n = self._norm_y(y0).squeeze(1)
        h0 = self.h0_proj(y0_n).view(B, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        return h0

    # ---- Stateful step interface (for ClosedLoopSystem wrapping) ----
    def y0_from_x0(self, x0: torch.Tensor) -> torch.Tensor:
        return x0[..., :self.output_dim]

    def reset(self, x0=None, batch_size: int = 1):
        if x0 is None:
            raise ValueError('GRUModel.reset requires x0 for state initialization.')
        y0 = self.y0_from_x0(x0)
        self.h = self._init_h(y0)
        self.x = x0

    def forward(self, u_step: torch.Tensor) -> torch.Tensor:
        """One-step forward in original scale. u_step shape (B, 1, input_dim)."""
        u_n = self._norm_u(u_step)
        h_seq, self.h = self.gru(u_n, self.h)
        y_n = self.readout(h_seq)
        return self._denorm_y(y_n)

    def run(self, x0, u_seq: torch.Tensor, y0: torch.Tensor = None) -> torch.Tensor:
        """Open-loop rollout in original scale. `y0` initializes the hidden state via
        a learned linear projection. If None, derives it from `x0` so callers can
        use `model.run(x0, u_seq)` uniformly across model families."""
        B = u_seq.shape[0]
        u_n = self._norm_u(u_seq)
        if y0 is None:
            y0 = self.y0_from_x0(x0)
        h0 = self._init_h(y0)
        h_seq, _ = self.gru(u_n, h0)
        y_n = self.readout(h_seq)
        return self._denorm_y(y_n)


# --------------------------------- NOE-MLP ---------------------------------

class NOEModel(nn.Module, _NormMixin):
    """Nonlinear Output Error MLP — same architecture as NARX, trained with rollout.

    Forward IS the rollout (predicted past y's used in the regressor). Operates
    on normalized inputs/outputs; final output is denormalized.
    """

    def __init__(self, input_dim: int, output_dim: int,
                 p: int = 4, q: int = 4,
                 hidden_dim: int = 64, depth: int = 2, activation=nn.Tanh):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.state_dim = output_dim
        self.p = int(p)
        self.q = int(q)
        in_dim = self.p * output_dim + (self.q + 1) * input_dim
        # activation matters for what the model CLASS can represent: tanh nets are
        # bounded (cannot reproduce unstable growth, cannot diverge in closed loop);
        # ReLU nets extrapolate linearly (unbounded), like the parametric/basis
        # models used in Maruta & Sugie [22].
        self.net = _mlp(in_dim, output_dim, hidden_dim, depth, activation=activation)
        self._init_norm_buffers(input_dim, output_dim)

    @staticmethod
    def _y0_pad(y0: torch.Tensor, p: int) -> torch.Tensor:
        return y0.expand(-1, p, -1)

    # ---- Stateful step interface (for ClosedLoopSystem wrapping) ----
    def y0_from_x0(self, x0: torch.Tensor) -> torch.Tensor:
        return x0[..., :self.output_dim]

    def reset(self, x0=None, batch_size: int = 1):
        if x0 is None:
            raise ValueError('NOEModel.reset requires x0 for state initialization.')
        B = x0.shape[0]
        device, dtype = x0.device, x0.dtype
        y0 = self.y0_from_x0(x0)
        y0_n = self._norm_y(y0)
        self.y_hist_n = y0_n.expand(-1, self.p, -1).contiguous()
        self.u_hist_n = torch.zeros(B, self.q + 1, self.input_dim,
                                    device=device, dtype=dtype)
        self.x = x0

    def forward(self, u_step: torch.Tensor) -> torch.Tensor:
        B = u_step.shape[0]
        u_n = self._norm_u(u_step)
        self.u_hist_n = torch.cat([u_n, self.u_hist_n[:, :self.q, :]], dim=1)
        feat = torch.cat([self.y_hist_n.reshape(B, -1),
                          self.u_hist_n.reshape(B, -1)], dim=-1)
        y_pred_n = self.net(feat).unsqueeze(1)
        self.y_hist_n = torch.cat([y_pred_n, self.y_hist_n[:, :self.p - 1, :]], dim=1)
        return self._denorm_y(y_pred_n)

    def run(self, x0, u_seq: torch.Tensor, y0: torch.Tensor = None) -> torch.Tensor:
        """Open-loop rollout in original scale (= what training optimizes).
        `y0` is the initial output (B, 1, output_dim). Warm-starts the y history."""
        B, T, _ = u_seq.shape
        device, dtype = u_seq.device, u_seq.dtype
        u_n = self._norm_u(u_seq)
        if y0 is None:
            y0 = self.y0_from_x0(x0)
        y0_n = self._norm_y(y0)
        y0_pad_n = self._y0_pad(y0_n, self.p)
        u_pad_n  = torch.zeros(B, self.q, self.input_dim, device=device, dtype=dtype)
        y_hist_n = torch.cat([y0_pad_n, torch.zeros(B, T, self.output_dim,
                                                    device=device, dtype=dtype)], dim=1)
        u_hist_n = torch.cat([u_pad_n, u_n], dim=1)
        outs = []
        for t in range(T):
            y_lags = y_hist_n[:, t:t + self.p, :]
            u_lags = u_hist_n[:, t:t + self.q + 1, :]
            feat = torch.cat([y_lags.reshape(B, -1),
                              u_lags.reshape(B, -1)], dim=-1)
            y_pred_n = self.net(feat)
            y_hist_n = y_hist_n.clone()
            y_hist_n[:, t + self.p, :] = y_pred_n
            outs.append(y_pred_n.unsqueeze(1))
        return self._denorm_y(torch.cat(outs, dim=1))


class RNNModel(nn.Module, _NormMixin):
    """Vanilla RNN black-box model with a configurable (possibly UNBOUNDED)
    activation: (h_t, y_t) = RNN(h_{t-1}, u_t).

    With nonlinearity='relu' the recurrence is unbounded, so the class CAN
    represent open-loop unstable dynamics (unlike tanh/GRU/LSTM, whose
    saturating states confine every trajectory to a bounded set). Interface
    mirrors GRUModel (reset / forward / run) so ClosedLoopSystem can wrap it.
    """

    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dim: int = 64, num_layers: int = 1,
                 nonlinearity: str = 'relu'):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.state_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers=num_layers,
                          nonlinearity=nonlinearity, batch_first=True)
        self.readout = nn.Linear(hidden_dim, output_dim)
        self.h0_proj = nn.Linear(output_dim, num_layers * hidden_dim)
        self._init_norm_buffers(input_dim, output_dim)

    def _init_h(self, y0: torch.Tensor) -> torch.Tensor:
        B = y0.shape[0]
        y0_n = self._norm_y(y0).squeeze(1)
        h0 = self.h0_proj(y0_n).view(B, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        return h0

    # ---- Stateful step interface (for ClosedLoopSystem wrapping) ----
    def y0_from_x0(self, x0: torch.Tensor) -> torch.Tensor:
        return x0[..., :self.output_dim]

    def reset(self, x0=None, batch_size: int = 1):
        if x0 is None:
            raise ValueError('RNNModel.reset requires x0 for state initialization.')
        y0 = self.y0_from_x0(x0)
        self.h = self._init_h(y0)
        self.x = x0

    def forward(self, u_step: torch.Tensor) -> torch.Tensor:
        u_n = self._norm_u(u_step)
        h_seq, self.h = self.rnn(u_n, self.h)
        y_n = self.readout(h_seq)
        return self._denorm_y(y_n)

    def run(self, x0, u_seq: torch.Tensor, y0: torch.Tensor = None) -> torch.Tensor:
        u_n = self._norm_u(u_seq)
        if y0 is None:
            y0 = self.y0_from_x0(x0)
        h0 = self._init_h(y0)
        h_seq, _ = self.rnn(u_n, h0)
        y_n = self.readout(h_seq)
        return self._denorm_y(y_n)


class LSTMModel(GRUModel):
    """LSTM black-box model: identical interface to GRUModel, state = (h, c);
    h0 from the learned y0 projection, c0 = 0."""

    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__(input_dim, output_dim, hidden_dim, num_layers)
        self.gru = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)

    def reset(self, x0=None, batch_size: int = 1):
        if x0 is None:
            raise ValueError('LSTMModel.reset requires x0 for state initialization.')
        y0 = self.y0_from_x0(x0)
        h0 = self._init_h(y0)
        self.h = (h0, torch.zeros_like(h0))
        self.x = x0

    def run(self, x0, u_seq, y0=None):
        u_n = self._norm_u(u_seq)
        if y0 is None:
            y0 = self.y0_from_x0(x0)
        h0 = self._init_h(y0)
        y_n, _ = self.gru(u_n, (h0, torch.zeros_like(h0)))
        return self._denorm_y(self.readout(y_n))
