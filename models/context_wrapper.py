"""
models/context_wrapper.py — Exogenous-context wrapper for any ICI operator.

Wraps a trainable ICI operator S (ContractiveREN or SSMOperator) whose input
layer was built with `input_dim = du + d_context`, and exposes the standard
operator interface with EXTERNAL input dimension `du`. A measured context
sequence c_{0:T-1} (e.g. the local drag scale the robot senses at its current
position) is provided once per rollout via `set_context`, and is concatenated
to the input channel-wise at every step:

        y = S([u_t, c_t]_{t})            (c is NOT part of the feedback loop)

Why the ICI guarantee is preserved
----------------------------------
The base operator is (incrementally) l2-stable in its FULL stacked input
[u; c] by construction (REN contraction / certified SSM gain). For any fixed
context sequence, the induced map u -> y is therefore still an incrementally
l2-stable, strictly causal operator, i.e. S_c in L_p^SC for every c. Theorem 1
then applies verbatim to S_c, so the ICI closed loop of the wrapped operator
and K is stable for ANY context signal — the context only schedules the
dynamics, it cannot break the certificate.

Usage
-----
    base = ContractiveREN(input_dim=2 + 1, output_dim=4, ...)   # du=2, dctx=1
    op   = ContextualOperator(base, external_input_dim=2)
    op.set_context(ctx)          # (B, T, d_context), once per rollout
    y = op.run(x0, r)            # indirect ICI training / OL rollout
    # or stepwise inside ClosedLoopSystem (the wrapper keeps a time cursor)
"""
import torch
import torch.nn as nn


class ContextualOperator(nn.Module):
    def __init__(self, base_operator, external_input_dim):
        super().__init__()
        self.base = base_operator
        self.input_dim = int(external_input_dim)
        self.context_dim = int(self.base.input_dim) - self.input_dim
        assert self.context_dim > 0, (
            'base operator must be built with input_dim = external_input_dim + context_dim')
        self.output_dim = self.base.output_dim
        self.state_dim = self.base.state_dim

        self._context = None   # (B, T, context_dim) exogenous measured sequence
        self._ctx_t = 0        # time cursor for stepwise (closed-loop) rollouts

    # ------------------------------------------------------------ context handling
    def set_context(self, ctx):
        """Provide the measured context sequence (B, T, context_dim) for the next rollout."""
        assert ctx.ndim == 3 and ctx.shape[-1] == self.context_dim, (
            f'context must be (B, T, {self.context_dim}), got {tuple(ctx.shape)}')
        self._context = ctx

    def _ctx_step(self, u_in):
        assert self._context is not None, 'call set_context() before rolling out'
        ctx = self._context[:, self._ctx_t:self._ctx_t + 1, :].to(u_in.device)
        self._ctx_t += 1
        return torch.cat([u_in, ctx.expand(u_in.shape[0], 1, self.context_dim)], dim=-1)

    # ------------------------------------------------------------ operator interface
    @property
    def x(self):
        return self.base.x

    def reset(self, x0_sys=None, batch_size=1):
        self._ctx_t = 0
        self.base.reset(x0_sys, batch_size)

    def y0_from_x0(self, x0):
        return self.base.y0_from_x0(x0)

    def forward(self, u_in):
        """Single step (used inside ClosedLoopSystem): append the context, step the base."""
        return self.base.forward(self._ctx_step(u_in))

    def run(self, x0_sys, u_in):
        """Full-sequence rollout: concatenate the context and delegate (keeps the
        base's fast path, e.g. the SSM parallel scan)."""
        assert self._context is not None, 'call set_context() before rolling out'
        ctx = self._context[:, :u_in.shape[1], :].to(u_in.device)
        assert ctx.shape[1] == u_in.shape[1], (
            f'context horizon {self._context.shape[1]} < input horizon {u_in.shape[1]}')
        u_aug = torch.cat([u_in, ctx.expand(u_in.shape[0], u_in.shape[1], self.context_dim)], dim=-1)
        self._ctx_t = u_in.shape[1]
        return self.base.run(x0_sys, u_aug)

    def __call__(self, x0_sys, u_in):
        return self.run(x0_sys, u_in)

    # ------------------------------------------------------------ SVGD passthrough
    def get_parameter_shapes(self):
        return self.base.get_parameter_shapes()

    def get_named_parameters(self):
        return self.base.get_named_parameters()

    def set_parameters_as_vector(self, value):
        return self.base.set_parameters_as_vector(value)
