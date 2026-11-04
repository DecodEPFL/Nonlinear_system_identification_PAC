"""Experiment 3 (Section 6.4) --- generalization across environments via context-aware ICI.

The stable point-mass robot operates in a family of environments whose friction field is a
superposition of random "sticky patches",

    s_e(p) = 1 + sum_i w_i exp(-||p - c_i||^2 / (2 sigma_i^2)),

with w_i ~ U(2,8), sigma_i ~ U(2,4), c_i ~ U([-9,9]^2): twelve fields for training and six
held-out fields for testing. Two indirect-ICI models share the same certified deep SSM core
and differ only in whether they receive the local drag scale c_t = s_e(p_t) as context.

Context cannot simply be appended to the inputs: contextual signals are bounded but
generally not in l_p, so feeding one to an l_p-stable operator does not preserve membership
in L_p^SC and the certificate of Theorem 1 is lost. The context therefore enters only
through uniformly bounded, strictly causal channels, which leaves the certified gain finite.
Both channels are driven by the context ALONE: letting them see the disturbance as well
costs about 4 points of unseen-field FIT, because the disturbance offers a shortcut that
lowers the training loss without transferring to new fields.

At test time the context is recomputed sequentially at the model's OWN predicted position,
so no oracle access to the environment is involved; the one-step lag of the modulation keeps
the recursion well posed.

Two training regimes share a budget of 60 trajectories: Case A trains on a single field,
Case B jointly on the twelve. Both are tested on the training fields and on the six unseen
ones.

Run it:

    python simulations/exp3_context_aware_ici.py

With TRAINING = False (default) the saved models are loaded; set it to True to retrain the
two arms (2 arms x 2 cases x 3 seeds, roughly an hour on CPU). Either way the script then
evaluates and writes Figures 7, 8 and 9 into saved_results/exp3_context_aware_ici/figures/.
"""
import glob
import json
import os
import random
import sys
import time

os.environ.setdefault('PYTORCH_FORCE_CPU', '1')

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.config import device
from models import (RobotsSystem, Proportional_Controller, ClosedLoopSystem, SSMOperator)
from utils import figures_exp3 as F

# ==============================================================================
TRAINING = False      # False: load the saved models.  True: retrain the two arms.
# ==============================================================================

# ========================== Setup --- edit these ============================
CTX_KW = dict(mixer_bound=1.0, d_features=12, mixer_include_disturbance=False)
SEEDS_RUN = (0, 1, 2)
CASES = ('A', 'B')

# Capacity control quoted in the text: the context-free model enlarged to (and beyond) the
# contextual parameter budget. Trained only when TRAINING is True.
CAPACITY_CONTROL = [(48, 48, 3)]      # (state dim, width, layers) -> 42249 parameters

# ============================== environment family, data, metrics and figures ==========
"""
context_family.py — Experiment 3, context vs no-context on spatial friction,
in TWO training regimes:

  Case A  — train on a SINGLE fixed friction field; test on (i) the same field
            with new trajectories and (ii) an unseen field.
  Case B  — train ACROSS many fields; test on (i) seen fields, new trajectories
            and (ii) unseen fields.

Arms (indirect ICI, deep SSM operator) — all context injected through the
OFFICIAL ContextualDeepSSM (DecodEPFL/SSM, contextual.py), each mode gain-safe:
  SSM no-ctx  — plain L2-bounded DeepSSM, no context.
  SSM input   — context concatenated to the input after an L2-admissible filter
                (finite-horizon window). Filtering is REQUIRED: the context here
                is an endogenous, feedback signal (the model's own predicted
                position), so the raw channel would break the gain certificate.
  SSM gate    — context drives bounded multiplicative gates in the residual
                blocks (endogenous-safe: gains stay <= 1).
  SSM mixer   — context passed through a norm-bounded MLP->matrix (certified MLP).

Context = local drag scale s_e(p) = 1 + sum_i w_i exp(-|p-c_i|^2/2 sig_i^2)
sampled at the MODEL-PREDICTED position (px, py) — a scalar per step, position only
(offline predictor; found by fixed-point iteration, no privileged output access).

Outputs (into saved_results/context/):
  results_ab.json, snapshot_ab.pt,
  fig_metrics_fit_caseA.pdf, fig_metrics_fit_caseB.pdf,
  fig_field_paths_caseA.pdf, fig_field_paths_caseB.pdf,
  fig_channels_caseA_OL.pdf, fig_channels_caseA_CL.pdf,
  fig_channels_caseB_OL.pdf, fig_channels_caseB_CL.pdf
Existing figures are NOT touched.
"""

os.environ.setdefault('PYTORCH_FORCE_CPU', '1')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

matplotlib.use('Agg')

RES = os.path.join(BASE_DIR, 'saved_results', 'exp3_context_aware_ici')

os.makedirs(RES, exist_ok=True)

mse = nn.MSELoss()

H            = 50

IN_STD       = 20.0

OUT_STD      = 0.1

N_PATCHES    = 3

W_RANGE      = (2.0, 8.0)

SIG_RANGE    = (2.0, 4.0)

C_RANGE      = (-9.0, 9.0)

FIELD_SCALE  = 1.0

N_TRAIN_ENVS = 12

N_UNSEEN_ENVS = 6

H_TRAIN      = int(os.environ.get('H_TRAIN', '50'))    # training horizon (tests stay at H)

N_TOTAL      = int(os.environ.get('N_TOTAL', '60'))    # training budget, both cases

N_TRAJ_A     = N_TOTAL                                 # single-env training (case A)

B_ALLOC      = [N_TOTAL // N_TRAIN_ENVS + (1 if i < N_TOTAL % N_TRAIN_ENVS else 0)
                for i in range(N_TRAIN_ENVS)]

TRAJ_TEST    = int(os.environ.get('TRAJ_TEST', '20'))  # test traj per env (multi-env sets: 120-240 total)

TRAJ_TEST_SINGLE = int(os.environ.get('TRAJ_TEST_SINGLE', '100'))  # single-field test set (case A, same field)

N_XI, L      = 12, 12

INIT_STD     = 0.1

SSM_CFG      = dict(n_layers=3, param='l2n', ff='LGLU2', gamma=10.0)

LR           = 0.01

EPOCHS       = int(os.environ.get('EPOCHS', '2000'))

LOG_EVERY    = 500

SEEDS        = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]

FAMILY_SEED  = 777







N_SHOW_CH   = 3      # trajectories shown per channel panel


SUF = {'sensor': '', 'pred': '_pred'}

MODETTL = {'sensor': 'online: terrain sensor at measured position',
           'pred': 'offline predictor: context at model-predicted position'}

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 12, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'legend.fontsize': 11,
                      'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'grid.alpha': 0.25, 'grid.linestyle': '--'})

def make_family(family_seed):
    gen = torch.Generator().manual_seed(family_seed)
    def draw():
        c = torch.rand(N_PATCHES, 2, generator=gen) * (C_RANGE[1] - C_RANGE[0]) + C_RANGE[0]
        w = torch.rand(N_PATCHES, generator=gen) * (W_RANGE[1] - W_RANGE[0]) + W_RANGE[0]
        s = torch.rand(N_PATCHES, generator=gen) * (SIG_RANGE[1] - SIG_RANGE[0]) + SIG_RANGE[0]
        return dict(centers=c, weights=w, sigmas=s)
    return [draw() for _ in range(N_TRAIN_ENVS)], [draw() for _ in range(N_UNSEEN_ENVS)]

def field_scale(pos, env):
    c = env['centers'].to(pos.device); w = env['weights'].to(pos.device); s = env['sigmas'].to(pos.device)
    d2 = ((pos.unsqueeze(-2) - c) ** 2).sum(-1)
    return 1.0 + FIELD_SCALE * (w * torch.exp(-0.5 * d2 / s ** 2)).sum(-1, keepdim=True)

def make_plant(env):
    return RobotsSystem(n_agents=1, spatial_friction=True, spatial_centers=env['centers'],
                        spatial_weights=env['weights'], spatial_sigmas=env['sigmas'], spatial_scale=FIELD_SCALE)

def build_env_data(env, n_traj, seed, h=None):
    h = h or H
    gen = torch.Generator().manual_seed(seed)
    plant, ctrl = make_plant(env), Proportional_Controller(n_agents=1)
    cl = ClosedLoopSystem(plant, ctrl)
    x0 = torch.zeros(n_traj, 1, 4); x0[:, :, :2] = torch.rand(n_traj, 1, 2, generator=gen) * 20 - 10
    r = torch.randn(n_traj, h, 2, generator=gen) * IN_STD
    v = torch.randn(n_traj, h, 4, generator=gen) * OUT_STD
    with torch.no_grad():
        _, y = cl(x0, r, v); y_OL = plant(x0, r, None)
    return dict(x0=x0, r=r, v=v, y=y, y_OL=y_OL,
                ctx_CL=field_scale(y[:, :, :2], env), ctx_OL=field_scale(y_OL[:, :, :2], env),
                envs=[env], env_of_traj=[0] * n_traj)

def cat_envs(envs, n_traj, seed_base, h=None):
    ns = n_traj if isinstance(n_traj, (list, tuple)) else [n_traj] * len(envs)
    parts = [build_env_data(e, ns[i], seed_base + 1009 * i, h=h) for i, e in enumerate(envs)]
    out = {k: torch.cat([p[k] for p in parts], 0).to(device)
           for k in ['x0', 'r', 'v', 'y', 'y_OL', 'ctx_CL', 'ctx_OL']}
    out['env_of_traj'] = sum([[i] * ns[i] for i in range(len(envs))], [])
    out['envs'] = envs
    return out

def to_dev(d):
    for k in ['x0', 'r', 'v', 'y', 'y_OL', 'ctx_CL', 'ctx_OL']:
        d[k] = d[k].to(device)
    return d

def train_indirect(op, tr, use_ctx, seed, tag):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.Adam(op.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)
    t0 = time.time()
    for ep in range(EPOCHS):
        op.train(); opt.zero_grad()
        if use_ctx:
            op.set_context(tr['ctx_CL_n'])
        loss = mse(op.run(tr['x0'], tr['r']), tr['y'])
        loss.backward(); opt.step(); sch.step()
        if (ep + 1) % LOG_EVERY == 0:
            print(f'    [{tag}] ep {ep+1}/{EPOCHS} loss {loss.item():.4f} ({time.time()-t0:.0f}s)', flush=True)

def pertraj_metric(yt, yp, ch=None, kind='fit'):
    yt = yt.detach().cpu().numpy(); yp = yp.detach().cpu().numpy()
    if ch is not None:
        yt, yp = yt[..., ch], yp[..., ch]
    out = []
    for i in range(yt.shape[0]):
        m = yt[i].mean(0, keepdims=True)
        num = np.linalg.norm((yt[i] - yp[i]).reshape(-1))
        den = np.linalg.norm((yt[i] - m).reshape(-1))
        if kind == 'mse':
            out.append(float((num ** 2) / yt[i].size)); continue
        if den <= 1e-9:
            out.append(0.0)
        elif kind == 'fit':
            out.append(100.0 * (1 - num / den))
        elif kind == 'mse':
            out.append(float((num ** 2) / yt[i].size))
        else:  # r2
            out.append(1.0 - (num / den) ** 2)
    return out

def evaluate(op, data, use_ctx):
    ctrl = Proportional_Controller(n_agents=1)
    Gh = ClosedLoopSystem(op, ctrl, negative=True)
    cl = ClosedLoopSystem(Gh, ctrl)
    op.eval()
    with torch.no_grad():
        if use_ctx:
            op.set_context(data['ctx_OL_n'])
        _, yOL = Gh(data['x0'], data['r'], None)
        if use_ctx:
            op.set_context(data['ctx_CL_n'])
        _, yCL = cl(data['x0'], data['r'], data['v'])
    return dict(ol_fit=pertraj_metric(data['y_OL'], yOL, kind='fit'),
                cl_fit=pertraj_metric(data['y'], yCL, kind='fit'),
                ol_r2=pertraj_metric(data['y_OL'], yOL, kind='r2'),
                cl_r2=pertraj_metric(data['y'], yCL, kind='r2'),
                ol_mse=pertraj_metric(data['y_OL'], yOL, kind='mse'),
                cl_mse=pertraj_metric(data['y'], yCL, kind='mse'),
                yOL=yOL.cpu(), yCL=yCL.cpu())

def norm_ctx(tr, *tests):
    mu, sd = tr['ctx_CL'].mean(), tr['ctx_CL'].std()
    for d in (tr,) + tests:
        d['ctx_CL_n'] = (d['ctx_CL'] - mu) / sd
        d['ctx_OL_n'] = (d['ctx_OL'] - mu) / sd
    return mu, sd

def field_per_env(pos, data):
    """Query the friction field at position `pos` using each trajectory's own env."""
    envs, eot = data['envs'], torch.as_tensor(data['env_of_traj'])
    out = torch.zeros(pos.shape[0], pos.shape[1], 1, device=pos.device, dtype=pos.dtype)
    for ei, env in enumerate(envs):
        m = (eot == ei)
        if m.any():
            out[m] = field_scale(pos[m], env)
    return out














# ============================== deployment-consistent causal-context protocol ==========
"""
context/causal.py — Experiment 3 add-on: STRICTLY CAUSAL context protocol.

Replaces the whole-trajectory fixed-point (5 Picard iterations) of
context_family.evaluate_pred with the exact one-pass recursion

    c_t = s_e(p_hat_{t-1}),     y_hat_{t+1} = S(xi_t, r_t, c_t)

i.e. the context fed at step t is the terrain map queried at the position the
model itself predicted at the PREVIOUS step. No fixed point exists to solve:
the recursion is explicit, so the existence/uniqueness question of Remark 7
disappears and the context channel is strictly causal by construction
(the SSM already applies a one-step output lag, so ctx index t only
influences outputs from t+1 on).

Two things this script does:

  1. causal_eval (default, no retraining): loads the weights saved by
     context_family (saved_results/context/models/{case}_{kind}_s{seed}.pt)
     and re-evaluates them under the causal protocol. no-ctx arms are
     re-evaluated identically to the original — their numbers must reproduce
     results_ab.json, which doubles as a check that the data rebuild matches.

  2. causal_train (RETRAIN=1): retrains the context arms from the SAME init
     (same seed) but with the causal PREDICTED-position context in training
     too — this removes both the measurement noise entering the context
     regressor (training used c_t = s_e(measured y_t)) and the
     teacher-forcing/test mismatch. Training must step through time (the
     context is autoregressive), so it is slower than the scan
     (~5-10 min/arm-seed on CPU).

Env knobs: CASES='A,B', RETRAIN=0/1, REGEN=0/1, SELFTEST=0/1, plus the
context_family ones (SEEDS, EPOCHS, ...). REGEN=1: where the context_family
weights were never saved (Case B predates the weight-saving line), retrain them
with the ORIGINAL protocol — the seeding sequence mirrors run_case exactly, so
the weights are the deterministic reproduction of the original run — and save
them under the standard name. Outputs (never overwriting context_family files):
  saved_results/context/results_causal.json
  saved_results/context/table_causal.md
  saved_results/context/models/{case}_{kind}_causal_s{seed}.pt   (RETRAIN=1)
"""

CASES   = os.environ.get('CASES', 'A,B').split(',')

RETRAIN = os.environ.get('RETRAIN', '0') == '1'

REGEN   = os.environ.get('REGEN', '0') == '1'

ONLY_ARMS = [a.strip() for a in os.environ['ONLY_ARMS'].split(',')] if 'ONLY_ARMS' in os.environ else None

SHARD = os.environ.get('SHARD', '')

MODELS_DIR = os.path.join(RES, 'models')

class CausalContextOperator(nn.Module):
    """Wraps a contextual SSMOperator so that, at every step, the exogenous context is
    the (normalized) terrain field queried at the operator's OWN previous predicted
    position: c_t = s_e(p_hat_{t-1}). Exposes the operator interface ClosedLoopSystem
    steps through (reset / y0_from_x0 / forward / x), so the OL reconstruction
    (negative=True) and the re-closed loop work unchanged. Gradients flow through the
    context channel across time (BPTT), so the same wrapper serves causal training."""

    def __init__(self, op, mu, sd):
        super().__init__()
        self.op = op
        self.mu, self.sd = mu, sd
        self._data = None            # batch dict carrying envs / env_of_traj
        self._y_prev = None
        self.output_dim, self.input_dim, self.state_dim = op.output_dim, op.input_dim, op.state_dim

    def set_batch(self, data):
        self._data = data

    @property
    def x(self):
        return self.op.x

    def y0_from_x0(self, x0):
        return self.op.y0_from_x0(x0)

    def reset(self, x0=None, batch_size=1):
        self.op.reset(x0, batch_size)
        self._y_prev = self.op.y0_from_x0(self.op.x)

    def forward(self, u_in):
        ctx = (field_per_env(self._y_prev[:, :, :2], self._data) - self.mu) / self.sd
        self.op._ext_context = ctx.to(u_in.device)   # one-step context, cursor rewound
        self.op._ctx_t = 0
        y = self.op.forward(u_in)
        self._y_prev = y
        return y

    def run(self, x0_sys, u_in):
        """Same output convention as SSMOperator.run: [y0, f(u_0), f(u_0:1), ...]."""
        self.reset(x0_sys, u_in.shape[0])
        y = self.op.y0_from_x0(self.op.x).to(u_in.device)
        out = [y]
        for t in range(u_in.shape[1] - 1):
            y = self.forward(u_in[:, t:t + 1, :])
            out.append(y)
        return torch.cat(out, dim=1)

    def __call__(self, x0_sys, u_in):
        return self.run(x0_sys, u_in)

def evaluate_causal(op, data, use_ctx, mu, sd):
    """Causal-protocol evaluation. For no-ctx arms this is exactly context_family.evaluate."""
    if not use_ctx:
        return evaluate(op, data, use_ctx)
    w = CausalContextOperator(op, mu, sd)
    w.set_batch(data)
    ctrl = Proportional_Controller(n_agents=1)
    Gh = ClosedLoopSystem(w, ctrl, negative=True)
    cl = ClosedLoopSystem(Gh, ctrl)
    op.eval()
    with torch.no_grad():
        _, yOL = Gh(data['x0'], data['r'], None)
        _, yCL = cl(data['x0'], data['r'], data['v'])
    return dict(ol_fit=pertraj_metric(data['y_OL'], yOL, kind='fit'),
                cl_fit=pertraj_metric(data['y'], yCL, kind='fit'),
                ol_r2=pertraj_metric(data['y_OL'], yOL, kind='r2'),
                cl_r2=pertraj_metric(data['y'], yCL, kind='r2'),
                ol_mse=pertraj_metric(data['y_OL'], yOL, kind='mse'),
                cl_mse=pertraj_metric(data['y'], yCL, kind='mse'))

def train_causal_bptt(op, tr, mu, sd, seed, tag):
    """Exact variant: steps through time with full BPTT through the context channel.
    ~30-90 s/epoch on CPU — use TRAIN_MODE=bptt only for spot checks."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    w = CausalContextOperator(op, mu, sd)
    w.set_batch(tr)
    opt = torch.optim.Adam(op.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)
    t0 = time.time()
    for ep in range(EPOCHS):
        op.train(); opt.zero_grad()
        loss = mse(w.run(tr['x0'], tr['r']), tr['y'])
        loss.backward(); opt.step(); sch.step()
        if (ep + 1) % LOG_EVERY == 0:
            print(f'    [{tag}] ep {ep+1}/{EPOCHS} loss {loss.item():.4f} ({time.time()-t0:.0f}s)', flush=True)

def train_causal(op, tr, mu, sd, seed, tag):
    """Deployment-consistent training at scan speed: the exogenous context is refreshed
    once per epoch from the model's OWN predicted positions (Picard across epochs), so
    at convergence the training context coincides with the strictly causal context the
    model generates at test time. Gradients do not flow through the field (partial
    gradient, cf. scheduled sampling); the logged ctx-residual max|ctx - s_e(rollout)|
    certifies the train/deploy consistency reached."""
    if os.environ.get('TRAIN_MODE', 'picard') == 'bptt':
        return train_causal_bptt(op, tr, mu, sd, seed, tag)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.Adam(op.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)
    ctx = tr['ctx_CL_n']                              # warm start: measured-position context
    t0 = time.time()
    for ep in range(EPOCHS):
        op.train(); opt.zero_grad()
        op.set_context(ctx)
        yhat = op.run(tr['x0'], tr['r'])
        loss = mse(yhat, tr['y'])
        loss.backward(); opt.step(); sch.step()
        with torch.no_grad():                          # Picard refresh from own predictions
            ctx = (field_per_env(yhat.detach()[:, :, :2], tr) - mu) / sd
        if (ep + 1) % LOG_EVERY == 0:
            with torch.no_grad():
                op.set_context(ctx)
                y2 = op.run(tr['x0'], tr['r'])
                res_c = (ctx - (field_per_env(y2[:, :, :2], tr) - mu) / sd).abs().max()
            print(f'    [{tag}] ep {ep+1}/{EPOCHS} loss {loss.item():.4f} '
                  f'ctx-residual {res_c.item():.4f} ({time.time()-t0:.0f}s)', flush=True)

CASE_A_FIELD = int(os.environ.get('CASE_A_FIELD', '0'))

def build_case_data(case, seed, train_envs, unseen_envs):
    if case == 'A':
        env_a = train_envs[CASE_A_FIELD]
        tr = to_dev(build_env_data(env_a, N_TRAJ_A, 100 + 37 * seed, h=H_TRAIN))
        same = to_dev(build_env_data(env_a, TRAJ_TEST_SINGLE, 5000 + 37 * seed))
        new = cat_envs(unseen_envs, TRAJ_TEST, 9000 + 37 * seed)
    else:
        tr = cat_envs(train_envs, B_ALLOC, 100 + 37 * seed, h=H_TRAIN)
        same = cat_envs(train_envs, TRAJ_TEST, 5000 + 37 * seed)
        new = cat_envs(unseen_envs, TRAJ_TEST, 9000 + 37 * seed)
    return tr, same, new

def strip(r):
    return {k: v for k, v in r.items() if not torch.is_tensor(v)}

def pooled(entries, key):
    vals = [v for e in entries for v in e[key]]
    return np.mean(vals), np.std(vals)
# ========================== Training ========================================
def train_context(case='B', seed=0, ctxmode='gate,mixer', vartag='', **kw):
    """Train the contextual arm: the context modulates the certified core through bounded,
    strictly causal channels, so the operator stays in L_p^SC for every context."""
    CASE = case
    SEED = seed
    CTXMODE = ctxmode
    CTX_KW = dict(mixer_bound=float(os.environ.get('MIX_BOUND', '1.0')),
                  d_features=int(os.environ.get('MIX_FEAT', '12')))
    if 'MIX_HIDDEN' in os.environ:
        CTX_KW['mixer_hidden_dim'] = int(os.environ['MIX_HIDDEN'])
    if os.environ.get('MIX_NODIST') == '1':
        CTX_KW['mixer_include_disturbance'] = False
    if 'mixer' not in CTXMODE:                      # mixer-only kwargs are meaningless otherwise
        CTX_KW = {}
    VARTAG = vartag
    SLUG = CTXMODE.replace(',', '+').replace(' ', '')

    t0 = time.time()
    train_envs, unseen_envs = make_family(FAMILY_SEED)
    tr, same, new = build_case_data(CASE, SEED, train_envs, unseen_envs)
    mu, sd = norm_ctx(tr, same, new)

    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    op = SSMOperator(2, 4, N_XI, L, initialization_std=INIT_STD, **SSM_CFG,
                     context_mode=CTXMODE, context_dim=1,
                     context_kwargs=CTX_KW or None).to(device)
    npar = sum(p.numel() for p in op.parameters() if p.requires_grad)
    print(f'[{CASE}/s{SEED}] modes={op._context_modes} {CTX_KW} | {npar} params | '
          f'certified gain {float(op.ssm.certified_gain_bound()):.2f}', flush=True)

    train_causal(op, tr, mu, sd, SEED, f'{CASE}/{SLUG}/s{SEED}')

    mdir = os.path.join(RES, 'models'); os.makedirs(mdir, exist_ok=True)
    torch.save(op.state_dict(), os.path.join(mdir, f'{CASE}_{SLUG}{VARTAG}_causal_s{SEED}.pt'))

    r_same = evaluate_causal(op, same, True, mu, sd)
    r_new = evaluate_causal(op, new, True, mu, sd)
    strip = lambda r: {k: v for k, v in r.items() if not torch.is_tensor(v)}
    shard = os.path.join(RES, f'results_{SLUG}{VARTAG}.json.{CASE}s{SEED}')
    json.dump({'case': CASE, 'seed': SEED, 'modes': list(op._context_modes), 'ctx_kwargs': CTX_KW,
               'n_params': npar, 'same': strip(r_same), 'new': strip(r_new)}, open(shard, 'w'))
    print(f'[{CASE}/s{SEED}] seen OL {np.mean(r_same["ol_fit"]):.1f} CL {np.mean(r_same["cl_fit"]):.1f} | '
          f'unseen OL {np.mean(r_new["ol_fit"]):.1f} CL {np.mean(r_new["cl_fit"]):.1f} '
          f'({time.time()-t0:.0f}s) -> {os.path.basename(shard)}', flush=True)


def train_no_context(case='B', seed=0, xi=None, width=None, layers=None, vartag='base', **kw):
    """Train the context-free arm. With xi/width/layers it is enlarged to the contextual
    parameter budget: the capacity control quoted in the text."""
    CASE = case
    SEED = seed
    XI = N_XI if xi is None else xi                    # default: the base configuration
    LD = L if width is None else width
    NL = SSM_CFG['n_layers'] if layers is None else layers
    TAGV = vartag or f'xi{XI}_L{LD}_nl{NL}'

    t0 = time.time()
    train_envs, unseen_envs = make_family(FAMILY_SEED)
    tr, same, new = build_case_data(CASE, SEED, train_envs, unseen_envs)
    mu, sd = norm_ctx(tr, same, new)

    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    cfg = {**SSM_CFG, 'n_layers': NL}
    op = SSMOperator(2, 4, XI, LD, initialization_std=INIT_STD, **cfg).to(device)
    npar = sum(p.numel() for p in op.parameters() if p.requires_grad)
    print(f'[{CASE}/s{SEED}] no-ctx XI={XI} L={LD} n_layers={NL} | {npar} params', flush=True)

    # no context anywhere: the plain indirect trainer/evaluator (use_ctx=False)
    train_indirect(op, tr, False, SEED, f'{CASE}/noctx-{TAGV}/s{SEED}')

    r_same = evaluate_causal(op, same, False, mu, sd)
    r_new = evaluate_causal(op, new, False, mu, sd)
    strip = lambda r: {k: v for k, v in r.items() if not torch.is_tensor(v)}
    shard = os.path.join(RES, f'results_noctx_{TAGV}.json.{CASE}s{SEED}')
    json.dump({'case': CASE, 'seed': SEED, 'shape': dict(xi=XI, L=LD, n_layers=NL),
               'n_params': npar, 'same': strip(r_same), 'new': strip(r_new)}, open(shard, 'w'))
    print(f'[{CASE}/s{SEED}] seen OL {np.mean(r_same["ol_fit"]):.1f} | '
          f'unseen OL {np.mean(r_new["ol_fit"]):.1f} CL {np.mean(r_new["cl_fit"]):.1f} '
          f'({time.time()-t0:.0f}s) -> {os.path.basename(shard)}', flush=True)


# ========================== Test, figures and tables ========================
def figures(arms_set='two'):
    """Regenerate the three Section 6.4 figures from the stored checkpoints."""
    CTX_KW = dict(mixer_bound=float(os.environ.get('MIX_BOUND', '1.0')),
                  d_features=int(os.environ.get('MIX_FEAT', '12')))
    if 'MIX_HIDDEN' in os.environ:
        CTX_KW['mixer_hidden_dim'] = int(os.environ['MIX_HIDDEN'])
    if os.environ.get('MIX_NODIST') == '1':
        CTX_KW['mixer_include_disturbance'] = False
    VARTAG = ''
    MIX, COMBO = 'SSM mixer', 'SSM gate+mixer'
    # The two arms were trained with DIFFERENT mixer kwargs, so they need different constructors:
    # the mixer checkpoint (VARTAG='') includes the disturbance in the mixer input, the combined
    # arm was trained context-only. Getting this wrong is a state_dict shape mismatch.
    COMBO_KW = {**CTX_KW, 'mixer_include_disturbance': False}
    # ARMS_SET=two -> contrast only the context-free baseline against the combined arm;
    # ARMS_SET=all (default) -> the four-arm comparison.
    ARMS_SET = arms_set
    OUT = os.path.join(RES, 'figures')
    os.makedirs(OUT, exist_ok=True)

    # ---- three arms, paper naming (gate = the paper's "SSM-context") ----
    F.FIG_ARMS = ([('SSM no-ctx', 'ssm', False), (COMBO, 'gate,mixer', True)] if ARMS_SET == 'two'
                  else [('SSM no-ctx', 'ssm', False), (MIX, 'mixer', True),
                        ('SSM gate', 'gate', True), (COMBO, 'gate,mixer', True)])
    # In the two-arm contrast there is only one contextual arm, so the injection mode does not
    # need naming in the legend; in the four-arm comparison it does.
    F.DISP = ({'SSM no-ctx': 'SSM-no-context', COMBO: 'SSM-context'} if ARMS_SET == 'two' else
              {'SSM no-ctx': 'SSM-no-context', MIX: 'SSM-context (mixer)',
               'SSM gate': 'SSM-context (gate)', COMBO: 'SSM-context (gate+mixer)'})
    F.LS[MIX] = '-.'
    F.LS[COMBO] = ':'
    # two-arm contrast: the gate arm is absent, so reuse the paper's green for the context arm;
    # four-arm comparison: keep it distinct from the gate's green.
    F.C[COMBO] = '#009E73' if ARMS_SET == 'two' else '#8c564b'
    F.set_output(OUT, H)                                      # figure functions save here

    # ---- metrics: merge the mixer shards, take the other arms as the paper does ----
    rc = json.load(open(os.path.join(BASE_DIR, 'saved_results', 'exp3_context_aware_ici', 'results_causal.json')))
    def _shards(pattern, what, how):
        out = {}
        for f in sorted(glob.glob(os.path.join(BASE_DIR, 'saved_results', 'exp3_context_aware_ici', pattern))):
            d = json.load(open(f))
            out.setdefault(d['case'], {})[d['seed']] = d
        miss = [(c, s) for c in ('A', 'B') for s in (0, 1, 2) if s not in out.get(c, {})]
        if miss:
            raise SystemExit(f'missing {what} cells: {miss} (run {how} for them)')
        return out

    combo = _shards(f'results_gate+mixer{VARTAG}.json.*', 'gate+mixer', 'exp3_combo_arm.py')
    # the mixer-only arm is needed only by the four-arm comparison
    mix = (_shards(f'results_mixerctx{VARTAG}.json.*', 'mixer', 'exp3_mixer_arm.py')
           if ARMS_SET != 'two' else None)

    all_metrics = {}
    for case in ('A', 'B'):
        all_metrics[case] = {
            'SSM no-ctx': rc[case]['SSM no-ctx']['causal_eval'],
            'SSM gate': rc[case]['SSM gate']['causal_train'],
            **({MIX: {sp: [mix[case][s][sp] for s in (0, 1, 2)] for sp in ('same', 'new')}}
               if mix else {}),
            COMBO: {sp: [combo[case][s][sp] for s in (0, 1, 2)] for sp in ('same', 'new')},
        }
        all_metrics[case] = {lab: all_metrics[case][lab] for lab, _, _ in F.FIG_ARMS}

    F.fig_ol_candles(all_metrics)
    print('fig_ol_candles.pdf written', flush=True)

    # ---- summary table over the same pooled values ----
    def pooled(recs, key):
        v = np.concatenate([np.asarray(r[key], float) for r in recs])
        v = v[np.isfinite(v)]
        return v.mean(), v.std()

    lines = ['Section 6.4: context-free vs. context-aware indirect ICI, causal protocol.',
             'Pooled per-trajectory OL FIT [%] mean+-std (traj x env x 3 seeds).', '',
             f'{"arm":22s}' + ''.join(f'{t:>18s}' for t in
                                      ('A: same', 'A: unseen', 'B: seen', 'B: unseen'))]
    for lab, _, _ in F.FIG_ARMS:
        row = f'{F.DISP[lab]:22s}'
        for case, sp in (('A', 'same'), ('A', 'new'), ('B', 'same'), ('B', 'new')):
            m, s = pooled(all_metrics[case][lab][sp], 'ol_fit')
            row += f'{m:11.1f}+-{s:<5.1f}'
        lines.append(row)
    open(os.path.join(OUT, f'table_{len(F.FIG_ARMS)}arms{VARTAG}.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)

    # ---- Case-B seed-0 snapshot: add the mixer rollouts, then the two trajectory figures ----
    snap = torch.load(os.path.join(BASE_DIR, 'saved_results', 'exp3_context_aware_ici', 'causal_train',
                                   'snapshot_causal_B.pt'), weights_only=False)
    tr, same, new = build_case_data('B', 0, *make_family(FAMILY_SEED))
    mu, sd = norm_ctx(tr, same, new)

    _specs = [(MIX, 'mixer', CTX_KW, f'B_mixerctx{VARTAG}_causal_s0.pt'),
              (COMBO, 'gate,mixer', COMBO_KW, f'B_gate+mixer{VARTAG}_causal_s0.pt')]
    for lab, mode, kw, wfile in [sp for sp in _specs if sp[0] in dict((l, 1) for l, _, _ in F.FIG_ARMS)]:
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        op = SSMOperator(2, 4, N_XI, L, initialization_std=INIT_STD, **SSM_CFG,
                         context_mode=mode, context_dim=1, context_kwargs=kw)
        op.load_state_dict(torch.load(os.path.join(BASE_DIR, 'saved_results', 'exp3_context_aware_ici', 'models',
                                                   wfile), map_location='cpu'))
        op.eval()
        snap['preds'][lab] = {}
        for which in ('same', 'new'):
            data = snap[which]
            w = CausalContextOperator(op, mu, sd); w.set_batch(data)
            ctrl = Proportional_Controller(n_agents=1)
            Gh = ClosedLoopSystem(w, ctrl, negative=True)
            cl = ClosedLoopSystem(Gh, ctrl)
            with torch.no_grad():
                _, yOL = Gh(data['x0'], data['r'], None)
                _, yCL = cl(data['x0'], data['r'], data['v'])
            snap['preds'][lab][which] = dict(yOL=yOL.cpu(), yCL=yCL.cpu())

    F.fig_channels(snap, 'B', 'OL', chs=(0, 2))
    os.replace(os.path.join(OUT, 'fig_channels_caseB_OL.pdf'),
               os.path.join(OUT, f'fig_channels_pxvx{VARTAG}.pdf'))
    print('fig_channels_pxvx.pdf written', flush=True)

    # fig_field_tests traces ONE contextual arm over the drag field; emit both the paper's
    # current arm and the new best one so the choice can be made on the picture.
    _fields = ([(COMBO, 'fig_field_tests.pdf')] if ARMS_SET == 'two'
               else [(COMBO, 'fig_field_tests_gatemixer.pdf'), ('SSM gate', 'fig_field_tests.pdf')])
    for arm, name in _fields:
        F.FIELD_ARM = arm
        F.fig_field_tests(snap)
        src = os.path.join(OUT, 'fig_field_tests.pdf')
        if name != 'fig_field_tests.pdf':
            os.replace(src, os.path.join(OUT, name))
        print(f'{name} written ({F.DISP.get(arm, arm)})', flush=True)
    print('->', OUT, flush=True)


if __name__ == '__main__':
    print(f'Experiment 3 --- {"TRAINING" if TRAINING else "loading saved models"}\n')
    if TRAINING:
        for case in CASES:
            for seed in SEEDS_RUN:
                train_context(case=case, seed=seed)
                train_no_context(case=case, seed=seed)
        for xi, width, layers in CAPACITY_CONTROL:
            for seed in SEEDS_RUN:
                train_no_context(case='B', seed=seed, xi=xi, width=width, layers=layers,
                                 vartag=f'cap{xi}x{width}x{layers}')
    figures()
