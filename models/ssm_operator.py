"""
models/ssm_operator.py — SSM drop-in replacement for ContractiveREN as the
trainable ICI operator S.

Wraps a `neural_ssm.DeepSSM` (L2-bounded state-space model from
https://github.com/DecodEPFL/SSM) so it exposes the exact interface the rest of
this codebase calls on the trainable operator S: the same constructor-style
arguments, `reset / forward (single step) / run / y0_from_x0`, the dimension
attributes, and the SVGD parameter-vector interface
(`get_parameter_shapes / get_named_parameters / set_parameters_as_vector`).

Why an SSM is a valid S
-----------------------
The ICI framework only needs S to be a *free parametrization* of an
l2-stable, strictly-causal operator with a recursive (state-space) form
(paper Sec. 3.2, refs [23,34]). `DeepSSM(param='l2n'|'tv', gamma=...)` with a
Lipschitz feed-forward (e.g. ff='LGLU2') is exactly such an operator: it has a
certified L2 gain <= gamma, so S in L_p by construction, for any value of its
free parameters.

Two implementation details that mirror the REN
----------------------------------------------
1. Strict causality. The REN realises it via a one-step lag in `run` (output at
   t is stored before applying input t). We do the same: `run` evaluates the SSM
   over the whole input (fast parallel `scan`) and then shifts the result by one
   step, with y_0 set to the initial output x0. `forward` does the equivalent
   single-step `loop` for the closed-loop feedback interconnection.
2. Initial-condition dependence. The REN injects x0 into its latent state (via
   lstsq) so its prediction depends on x0. DeepSSM has no such map, so instead we
   AUGMENT the SSM input with x0 (constant extra channels). The internal model
   therefore has `d_input = input_dim + output_dim`; the augmentation is hidden
   from the rest of the code, which still sees `input_dim` external channels.
"""
from collections import OrderedDict

import torch
import torch.nn as nn

from neural_ssm import DeepSSM
from neural_ssm.ssm.contextual import ContextualDeepSSM


class SSMOperator(nn.Module):
    def __init__(self, input_dim, output_dim, state_dim, dim_nl=None,
                 initialization_std=0.1, train_method='empirical',
                 d_model=None, n_layers=2, gamma=10.0, ff='LGLU2', param='l2n',
                 augment_x0=True, context_mode=None, context_dim=None, train_gamma=True,
                 context_kwargs=None):
        """
        Args mirror ContractiveREN where it matters:
            input_dim, output_dim : external signal dimensions of S (controller-facing).
            state_dim             : SSM latent state size (d_state), the analogue of N_XI.
            dim_nl                : accepted for signature compatibility with the REN
                                    (maps to the SSL latent width d_model if d_model is None).
            initialization_std    : std used to perturb the SSM parameters at init.
            train_method          : 'empirical' (Adam over nn.Parameters) or 'SVGD'
                                    (parameters set transiently from a particle vector).
            d_model, n_layers, gamma, ff, param : DeepSSM architecture / L2-bound knobs.
            augment_x0            : feed the initial condition x0 as extra input channels
                                    so predictions depend on x0 (recommended).
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.state_dim = int(state_dim)            # cosmetic / reported; = d_state
        self.train_method = train_method
        # None | a single mode | several modes combined ('gate,mixer', or a tuple/list).
        # ContextualDeepSSM composes modes independently, so a combination is legal and each
        # constituent stays gain-safe (bounded gates, norm-bounded mixer, certified core).
        if isinstance(context_mode, str) and ',' in context_mode:
            context_mode = tuple(m.strip() for m in context_mode.split(',') if m.strip())
        self._context_modes = (tuple(context_mode)
                               if isinstance(context_mode, (tuple, list)) else
                               (() if context_mode is None else (context_mode,)))
        self.context_mode = context_mode
        self.train_gamma = bool(train_gamma)       # learn the L2-gain bound (still finite => S in L_p)
        self._contextual = bool(self._context_modes)
        # Context source: an EXTERNAL/exogenous signal (set via set_context, e.g. the local drag
        # the robot senses) if context_dim is given; otherwise the running output estimate
        # (autoregressive, = x0 at t=0). An exogenous context is NOT autoregressive, so run()
        # can still use the fast parallel scan.
        self._context_dim = int(context_dim) if context_dim is not None else self.output_dim
        self._exogenous = context_dim is not None
        # x0 input augmentation: keep it UNLESS the context already carries x0. The autoregressive
        # context (= the running output, which equals x0 at t=0) does carry it, so augmentation is
        # off there; an EXOGENOUS context (e.g. the friction signal) does NOT contain x0, so we
        # must still feed x0 as input augmentation.
        self.augment_x0 = bool(augment_x0) and not (self._contextual and not self._exogenous)

        d_model = d_model if d_model is not None else (dim_nl if dim_nl is not None else max(8, self.output_dim))
        d_in_ssm = self.input_dim + (self.output_dim if self.augment_x0 else 0)

        if self._contextual:
            # DeepSSM core gated/selected by a context channel. The L2 gain certificate is
            # preserved for ANY context (bounded gates / renormalised transitions), so the ICI
            # closed-loop stability guarantee still holds. The disturbance is the (optionally
            # x0-augmented) input; the context enters separately.
            self.ssm = ContextualDeepSSM(
                d_input=d_in_ssm, d_context=self._context_dim, d_output=self.output_dim,
                context_modes=self._context_modes,
                d_model=int(d_model), d_state=int(state_dim), n_layers=int(n_layers),
                param=param, ff=ff, gamma=gamma, train_gamma=self.train_gamma,
                **(context_kwargs or {}),
            )
        else:
            self.ssm = DeepSSM(
                d_input=d_in_ssm, d_output=self.output_dim,
                d_model=int(d_model), d_state=int(state_dim), n_layers=int(n_layers),
                param=param, ff=ff, gamma=gamma, train_gamma=self.train_gamma,
            )
        # small random perturbation of the initialised parameters (keeps runs distinct)
        if initialization_std and initialization_std > 0:
            with torch.no_grad():
                for p in self.ssm.parameters():
                    p.add_(torch.randn_like(p) * float(initialization_std) * 0.1)

        # fixed parameter order for the SVGD particle vector
        self._param_names = [n for n, _ in self.ssm.named_parameters()]
        self._param_shapes = OrderedDict((n, p.shape) for n, p in self.ssm.named_parameters())
        self.num_params = sum(p.numel() for p in self.ssm.parameters())

        # runtime state (single-step rollout) and SVGD transient params
        self._state = None        # per-block SSM state carried across forward() calls
        self._x0 = None           # stored initial condition (for input augmentation)
        self._last_y = None       # running output estimate used as context (autoregressive mode)
        self._ext_context = None  # exogenous context sequence (B, T, context_dim), set per rollout
        self._ctx_t = 0           # time cursor into the exogenous context (single-step rollout)
        self.x = None             # initial output, read by ClosedLoopSystem via y0_from_x0
        self._fparams = None      # OrderedDict of particle-derived params (SVGD mode only)

    def set_context(self, ctx):
        """Provide the exogenous context sequence (B, T, context_dim) for the next rollout
        (e.g. the local drag the robot senses). Used when the operator was built with
        context_dim set; ignored otherwise."""
        self._ext_context = ctx

    # ------------------------------------------------------------------ helpers
    def _augment(self, u):
        """Concatenate the stored x0 onto the input channels (broadcast over time)."""
        if not self.augment_x0:
            return u
        x0 = self._x0
        if x0 is None:
            x0 = torch.zeros(u.shape[0], 1, self.output_dim, device=u.device, dtype=u.dtype)
        x0 = x0.reshape(x0.shape[0], 1, self.output_dim).expand(u.shape[0], u.shape[1], self.output_dim)
        return torch.cat([u, x0.to(u.device)], dim=-1)

    def _call(self, u_aug, state, mode, context=None):
        """Run the SSM (functional in SVGD mode), returning (outputs, new_state).

        reset_state=True is the canonical stateful pattern (it clears any stale
        internal runtime state and seeds the recurrence from the passed `state`);
        with it, full-sequence `scan`, full-sequence `loop`, and one-step-at-a-time
        stepping all agree (verified ~1e-7), so `run` and `forward` stay consistent.
        """
        kwargs = dict(mode=mode, state=state, reset_state=True, detach_state=False)
        if context is not None:                             # contextual SSM: pass the context channel
            kwargs['context'] = context
        if self._fparams is not None:                       # SVGD: particle-derived params
            return torch.func.functional_call(self.ssm, self._fparams, args=(u_aug,), kwargs=kwargs)
        return self.ssm(u_aug, **kwargs)                    # ERM: module's own nn.Parameters

    # --------------------------------------------------------------- ICI interface
    def reset(self, x0_sys=None, batch_size=1):
        """Reset the rollout: clear SSM state, store x0 (initial output + augmentation)."""
        if x0_sys is None:
            x0_sys = torch.zeros(batch_size, 1, self.output_dim)
        x0_sys = x0_sys.reshape(x0_sys.shape[0], 1, -1)
        if x0_sys.shape[-1] > self.output_dim:     # full state given but output is smaller (position-only)
            x0_sys = x0_sys[..., :self.output_dim]
        self._x0 = x0_sys
        self.x = x0_sys
        self._last_y = x0_sys          # autoregressive context starts at the initial output x0
        self._ctx_t = 0                # rewind the exogenous-context cursor
        self._state = None

    def y0_from_x0(self, x0):
        """Initial output = the measured part of the initial state (position only if partially observed)."""
        x0 = x0.reshape(x0.shape[0], 1, -1)
        if x0.shape[-1] > self.output_dim:
            x0 = x0[..., :self.output_dim]
        return x0

    def forward(self, u_in):
        """Single step; updates the carried state. Shape (B,1,output_dim).

        Contextual mode feeds the running output estimate (= x0 at t=0, then the model's own
        prediction) as the context that gates the dynamics, so S adapts by operating region.
        """
        if self._contextual:
            if self._exogenous:                              # exogenous context: index by time cursor
                ctx = self._ext_context[:, self._ctx_t:self._ctx_t + 1, :].to(u_in.device)
                self._ctx_t += 1
            else:                                            # autoregressive: running output estimate
                ctx = self._last_y.to(u_in.device)
            y, self._state = self._call(self._augment(u_in), self._state, mode='loop', context=ctx)
            self._last_y = y
            return y
        y, self._state = self._call(self._augment(u_in), self._state, mode='loop')
        return y

    def run(self, x0_sys, u_in):
        """Open-loop rollout with the strict-causal one-step lag (y_0 = x0, y_t = f(u_0:t-1, x0)).
        Non-contextual: one fast parallel scan. Contextual: the context is the running output
        estimate (autoregressive), which precludes a parallel scan, so we step (same as the REN)."""
        self.reset(x0_sys=x0_sys, batch_size=u_in.shape[0])
        if self._contextual and self._exogenous:
            # exogenous context is a fixed input → use the fast scan, then the one-step lag
            ctx = self._ext_context[:, :u_in.shape[1], :].to(u_in.device)
            y_scan, _ = self._call(self._augment(u_in), None, mode='scan', context=ctx)
            y0 = self.x.reshape(self.x.shape[0], 1, -1).to(y_scan.device).expand(y_scan.shape[0], 1, self.output_dim)
            return torch.cat([y0, y_scan[:, :-1, :]], dim=1)
        if self._contextual:                                 # autoregressive context → must step
            y = self.y0_from_x0(self.x).to(u_in.device)
            out = []
            for t in range(u_in.shape[1]):
                out.append(y)
                y = self.forward(u_in[:, t:t + 1, :])
            return torch.cat(out, dim=1)
        y_scan, _ = self._call(self._augment(u_in), None, mode='scan')   # (B, T, output_dim)
        y0 = self.x.reshape(self.x.shape[0], 1, -1).to(y_scan.device)
        y0 = y0.expand(y_scan.shape[0], 1, self.output_dim)
        return torch.cat([y0, y_scan[:, :-1, :]], dim=1)

    def __call__(self, x0_sys, u_in):
        return self.run(x0_sys, u_in)

    # --------------------------------------------------------------- SVGD interface
    def get_parameter_shapes(self):
        # Report 0-dim (scalar) parameters as shape (1,): the prior builder and
        # CatDist need a 1-D event shape. set_parameters_as_vector reshapes the
        # slice back to the parameter's true shape for functional_call.
        return OrderedDict((n, (s if len(s) > 0 else torch.Size([1]))) for n, s in self._param_shapes.items())

    def get_named_parameters(self):
        params = dict(self.ssm.named_parameters())
        return OrderedDict((n, params[n]) for n in self._param_names)

    def set_parameters_as_vector(self, value):
        """Slice a flat particle vector into the SSM's parameters (SVGD).

        The grad-carrying slices are stored and used via functional_call in `_call`,
        so autograd connects the particle vector to the operator output.
        """
        v = value.flatten() if value.nelement() == self.num_params else value.reshape(-1)
        fparams, idx = OrderedDict(), 0
        for name in self._param_names:
            shape = self._param_shapes[name]
            n = int(torch.empty(shape).numel())
            fparams[name] = v[idx:idx + n].reshape(shape)
            idx += n
        assert idx == self.num_params, f'expected {self.num_params} params, consumed {idx}'
        self._fparams = fparams
