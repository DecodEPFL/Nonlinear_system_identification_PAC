"""Experiment 1 (Section 6.2) --- feedback-stabilized unstable scalar system.

Plant and data-collection controller (eq. 29 of the paper):

    x_{t+1} = 3 x_t + tanh(x_t) + u_t ,     y_t = x_t + v_t
    K(y)    = -3.5 y + 0.3 tanh(y)

K satisfies the hypotheses of Theorem 1 globally: K(0) = 0 and
|K'(y)| = |-3.5 + 0.3 sech^2(y)| <= 3.5 for every y, so K is incrementally l_p-stable
with gamma_K = 3.5, and K(0) in l_p gives K in L_p^C. The true loop has incremental
slope in (-0.5, 0.8] for every noise value: a uniform contraction.

The certificate holds for EVERY value of the parameters, hence for whatever model an
optimization returns; an uncertified method is stabilized or not depending on the model
that particular run produced. The randomization is therefore over TRAINING RUNS: every
strategy is trained from S independent seeds and each resulting model is redeployed in
feedback with K.

Two points of protocol that are easy to get wrong:
  * the redeployment test must inject a disturbance. With v = 0 the two copies of K
    inside the ICI model are driven by the same signal and cancel pathwise, the rollout
    collapses to the free response of S_hat, and the certificate is never exercised;
  * the initial condition must enter the operator as an initial STATE. A constant input
    channel carrying x0 is a persistent input, so S_hat(0) would not decay and S_hat
    would leave L_p^SC whenever x0 != 0 (hence augment_x0=False for the SSM; the
    contractive REN is correct by construction).

Run it:

    python simulations/exp1_unstable_scalar.py

With TRAINING = False (default) the saved models are loaded; set it to True to retrain
from scratch (4 arms x 40 seeds, several hours on CPU). Either way the script then runs
the test and writes Table 2 and Figure 4 into saved_results/exp1_unstable_scalar/.
"""
import glob
import json
import os
import random
import sys
import time

os.environ.setdefault('PYTORCH_FORCE_CPU', '1')   # these models are small: CPU is faster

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
from models import ClosedLoopSystem, ContractiveREN, SSMOperator, UnstableSSM, RNNModel
from models.unstable_scalar_example.tanh2_scalar_example import (
    Tanh2UnstablePlant as NonLinearModel,
    Tanh2Controller as NonLinearController,
)
from utils import figures_exp1 as F

# ==============================================================================
TRAINING = False      # False: load the saved models.  True: retrain from scratch.
# ==============================================================================

RES = os.path.join(BASE_DIR, 'saved_results', 'exp1_unstable_scalar')
MDIR = os.path.join(RES, 'seed_models')
os.makedirs(MDIR, exist_ok=True)
mse = nn.MSELoss()

# ========================== Setup --- edit these ============================
H, N_TRAIN, N_TEST = 100, 40, 100     # training horizon / trajectories, test trajectories
SIG_R, SIG_V = 0.5, 0.1               # excitation and measurement-noise levels
V_CLIP = 1e9                          # no truncation: with a globally Lipschitz K the noise
                                      # enters the loop additively, so a bounded support is
                                      # not needed for contraction
X0_TRAIN = 2.0                        # training initial conditions ~ U(-X0_TRAIN, X0_TRAIN)
X0_PROBE = 0.1                        # open-loop probe: x = 0 is an equilibrium of this
                                      # plant, so perturb off it
DIV = 1e6                             # |y| beyond this counts as a diverged rollout
SEED = 0                              # overwritten per run below
SEEDS = 40                            # independent training runs per strategy
SSM_CFG = dict(n_layers=3, param='l2n', ff='LGLU2', gamma=10.0, augment_x0=False)

# Redeployment: regulation (r = 0) from N_TEST initial conditions over H_CL steps, under a
# measurement disturbance of level sigma_v.
H_CL, X0_TEST = 200, 4.0
SIGMAS = (0.0, 0.3, 0.6)
SV_TABLE = 0.3                        # the disturbance level reported in Table 2

# (key, display name, certified by Theorem 1)
ARMS = [('indirect ICI (SSM)', 'Indirect ICI', True),
        ('direct ICI (SSM)', 'Direct ICI', True),
        ('CLOE (RNN)', 'CLOE', False),
        ('NOE (RNN)', 'Direct OE', False)]

# ========================== Shared helpers ==================================
def make_noise(n, h, gen):
    return (torch.randn(n, h, 1, generator=gen) * SIG_V).clamp(-V_CLIP, V_CLIP)


def build(n, seed):
    gen = torch.Generator().manual_seed(seed)
    plant, K = NonLinearModel(1, 1, 1), NonLinearController(1, 1)
    cl = ClosedLoopSystem(plant, K)
    r = torch.randn(n, H, 1, generator=gen) * SIG_R
    v = make_noise(n, H + 1, gen)
    x0 = (torch.rand(n, 1, 1, generator=gen) * 2 - 1) * X0_TRAIN
    with torch.no_grad():
        u, y = cl(x0, r, v)
    return dict(x0=x0, r=r, u=u, y=y, v=v)


def set_norm(op, tr):
    op.set_norm_stats(tr['u'].reshape(-1, 1).mean(0), tr['u'].reshape(-1, 1).std(0),
                      tr['y'].reshape(-1, 1).mean(0), tr['y'].reshape(-1, 1).std(0))


def new_model(kind, tr):
    if 'ICI' in kind:
        if '(SSM)' in kind:
            return SSMOperator(1, 1, 8, 8, initialization_std=0.1, **SSM_CFG).to(device)
        return ContractiveREN(1, 1, 8, 8, initialization_std=0.1).to(device)
    if '(RNN)' in kind:            # CLOE / [22] / NOE generic net
        op = RNNModel(1, 1, hidden_dim=64, num_layers=1, nonlinearity='relu').to(device)
    else:
        op = UnstableSSM(1, 1, state_dim=8, d_model=8, n_layers=3).to(device)
        with torch.no_grad():                       # conservative spectral init (see D.1)
            for l in op.layers:
                u = torch.rand_like(l.nu)
                l.nu.copy_(torch.log(0.5 + 0.3 * u))
    set_norm(op, tr)
    return op


def recovers_unstable(op, kind, h=25):
    """u = 0 from x0 = X0_PROBE: the true plant escapes within a few steps.
    x = 0 is an equilibrium of this plant, so the probe is perturbed off it."""
    x0, u0 = X0_PROBE * torch.ones(1, 1, 1), torch.zeros(1, h, 1)
    with torch.no_grad():
        try:
            if 'ICI' in kind:
                K = NonLinearController(1, 1)
                _, yh = ClosedLoopSystem(op, K, negative=True)(x0, u0, None)
            else:
                yh = op.run(x0, u0)
                yh = torch.cat([op.y0_from_x0(x0), yh[:, :-1, :]], 1)  # display-anchor y0=x0
        except Exception:
            return True, [float('inf')] * h
    t = yh[0, :, 0].cpu().numpy()
    m = float(np.nanmax(np.abs(t)))
    return bool(m > 1e3 or not np.isfinite(m)), [float(x) for x in t]


def m22_rollout(op, x0, u, y_meas):
    """Literal stabilized output-error predictor of [22], eq. (7):
    yhat = P_hat{ u + K_hat(y - yhat) } with K_hat = K. In this repo's sign
    convention (u_t = K(y_t) + r_t) the equivalent form is
    input_t = u_t - K(y_t - yhat_t); for a LINEAR K this reduces exactly to
    the closed-loop simulation on r. Driven by measured (u, y) only."""
    K = NonLinearController(1, 1)
    op.reset(x0=x0)
    yhat = op.y0_from_x0(x0)
    ys = [yhat]
    for t in range(u.shape[1] - 1):
        inj = u[:, t:t+1, :] - K.forward(y_meas[:, t:t+1, :] - yhat)
        yhat = op.forward(inj)
        ys.append(yhat)
    return torch.cat(ys, 1)


# ========================== Training ========================================
def train_arm(kind, tr):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    K = NonLinearController(1, 1)
    op = new_model(kind, tr)
    t0 = time.time()
    info = dict(train_ok=True, note='')

    if kind == 'direct ICI+sg (REN)':
        # direct-ICI criterion (free-run G_ICI on recorded u) WITH the same
        # curriculum + rescue safeguards given to CLOE/[22]: shows that the
        # safeguards make direct training converge, but to a WRONG STABLE model.
        Gh = ClosedLoopSystem(op, K, negative=True)
        lr = 1e-3
        opt = torch.optim.Adam(op.parameters(), lr=lr)
        best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        rescues = 0
        for n_ep, Htr in [(600, 15), (600, 30), (600, 60), (700, H)]:
            for ep in range(n_ep):
                op.train(); opt.zero_grad()
                loss = mse(Gh(tr['x0'], tr['u'][:, :Htr], None)[1], tr['y'][:, :Htr])
                if not torch.isfinite(loss):
                    op.load_state_dict(best); rescues += 1
                    lr = max(lr * 0.7, 1e-5); opt = torch.optim.Adam(op.parameters(), lr=lr)
                    continue
                loss.backward(); torch.nn.utils.clip_grad_norm_(op.parameters(), 5.0); opt.step()
                if ep % 20 == 0:
                    best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        info['note'] = f'direct ICI + curriculum ({rescues} rescues) -> trainable, wrong stable'
        info['rescues'] = rescues
        cl_eval = ClosedLoopSystem(Gh, K)

    elif 'ICI' in kind:
        Gh = ClosedLoopSystem(op, K, negative=True)
        opt = torch.optim.Adam(op.parameters(), lr=0.01)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-3)
        for ep in range(2500):
            op.train(); opt.zero_grad()
            yh = op.run(tr['x0'], tr['r']) if 'indirect' in kind else Gh(tr['x0'], tr['u'], None)[1]
            loss = mse(yh, tr['y'])
            if not torch.isfinite(loss):
                info.update(train_ok=False, note=f'training diverged at epoch {ep} (D.1)')
                break
            loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(op.parameters(), 1e6)):
                info.update(train_ok=False, note=f'gradient diverged at epoch {ep} (D.1)')
                opt.zero_grad(); break
            opt.step(); sch.step()
        cl_eval = ClosedLoopSystem(Gh, K)

    elif kind.startswith('CLOE'):
        # Closed-Loop Output Error: fit the SIMULATED closed loop of the generic
        # model with the known controller K, driven by the reference r, to the
        # measured y. Same criterion as indirect ICI (identity CL(G_ICI,K)(r)=S(r)),
        # but over an UNCERTIFIED model -> no Theorem-1 guarantee. Delivered model
        # is the bare net (open-loop plant), as in CLOE / dual-Youla.
        cl = ClosedLoopSystem(op, K)
        lr = 1e-3 if '(RNN)' in kind else 3e-4
        clip = 5.0 if '(RNN)' in kind else 1.0
        sched = ([(600, 15), (600, 30), (600, 60), (700, H)] if '(RNN)' in kind
                 else [(300, h) for h in [10, 14, 20, 28, 40, 56, 80, 100]])
        opt = torch.optim.Adam(op.parameters(), lr=lr)
        best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        rescues = 0
        for n_ep, Htr in sched:
            for ep in range(n_ep):
                op.train(); opt.zero_grad()
                loss = mse(cl(tr['x0'], tr['r'][:, :Htr], None)[1], tr['y'][:, :Htr])
                if not torch.isfinite(loss):
                    op.load_state_dict(best); rescues += 1
                    lr = max(lr * 0.7, 1e-5)
                    opt = torch.optim.Adam(op.parameters(), lr=lr)
                    continue
                loss.backward(); torch.nn.utils.clip_grad_norm_(op.parameters(), clip)
                opt.step()
                if ep % 20 == 0:
                    best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        info['note'] = f'closed-loop output error on r ({rescues} divergence rescues)'
        info['rescues'] = rescues
        cl_eval = ClosedLoopSystem(op, K)

    elif kind.startswith('[22]'):
        lr = 1e-3 if '(RNN)' in kind else 3e-4
        clip = 5.0 if '(RNN)' in kind else 1.0
        sched = ([(600, 15), (600, 30), (600, 60), (700, H)] if '(RNN)' in kind
                 else [(300, h) for h in [10, 14, 20, 28, 40, 56, 80, 100]])
        opt = torch.optim.Adam(op.parameters(), lr=lr)
        best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        rescues = 0
        for n_ep, Htr in sched:
            for ep in range(n_ep):
                op.train(); opt.zero_grad()
                loss = mse(m22_rollout(op, tr['x0'], tr['u'][:, :Htr], tr['y'][:, :Htr]),
                           tr['y'][:, :Htr])
                if not torch.isfinite(loss):
                    op.load_state_dict(best); rescues += 1
                    lr = max(lr * 0.7, 1e-5)
                    opt = torch.optim.Adam(op.parameters(), lr=lr)
                    continue
                loss.backward(); torch.nn.utils.clip_grad_norm_(op.parameters(), clip)
                opt.step()
                if ep % 20 == 0:
                    best = {k: v.detach().clone() for k, v in op.state_dict().items()}
        info['note'] = f'literal stabilized-OE fit on (u, y), horizon curriculum ({rescues} divergence rescues)'
        info['rescues'] = rescues
        cl_eval = ClosedLoopSystem(op, K)

    else:                                          # NOE (direct SEM on recorded u)
        lr = 3e-3 if '(RNN)' in kind else 1e-2
        opt = torch.optim.Adam(op.parameters(), lr=lr)
        for ep in range(2500):
            op.train(); opt.zero_grad()
            loss = mse(op.run(tr['x0'], tr['u']), tr['y'])
            if not torch.isfinite(loss):
                info.update(train_ok=False, note=f'training diverged at epoch {ep} (D.1)')
                break
            loss.backward(); torch.nn.utils.clip_grad_norm_(op.parameters(), 10.0)
            opt.step()
        if info['train_ok']:
            info['note'] = 'trains without diverging -> wrong stable surrogate (D.1, second face)'
        cl_eval = ClosedLoopSystem(op, K)

    info['train_time_s'] = time.time() - t0
    return op, cl_eval, info


# ========================== Test ============================================
def test_batch():
    """Initial conditions, zero reference and the disturbance realizations shared by every
    arm and every seed, so the comparison is on the models alone."""
    g = torch.Generator().manual_seed(777)
    x0 = (torch.rand(N_TEST, 1, 1, generator=g) * 2 - 1) * X0_TEST
    r = torch.zeros(N_TEST, H_CL, 1)
    wn = torch.randn(N_TEST, H_CL, 1, generator=torch.Generator().manual_seed(31))
    return x0, r, {sv: (None if sv == 0 else wn * sv) for sv in SIGMAS}


def redeploy(op, kind, x0, r, v):
    """Re-close the identified model with K and count the rollouts that leave the box. An
    ICI model is itself an interconnection of the operator with a copy of K, so the
    deployed loop nests two of them."""
    K = NonLinearController(1, 1)
    cl = (ClosedLoopSystem(ClosedLoopSystem(op, K, negative=True), K) if 'ICI' in kind
          else ClosedLoopSystem(op, K))
    with torch.no_grad():
        try:
            _, y = cl(x0, r, v)
        except Exception:                      # a model that overflows counts as divergent
            return 100.0
    bad = (~torch.isfinite(y)) | (y.abs() > DIV)
    return 100.0 * float(bad.any(1).any(1).float().mean())


def model_path(kind, seed):
    return os.path.join(MDIR, f'{kind}_s{seed}.pt'.replace(' ', '_'))


def run():
    """Train (optionally), then test every model and collect the quantities of Table 2 and
    Figure 4: whether the model reproduces the open-loop instability, and whether K still
    stabilizes it when the model is redeployed."""
    global SEED
    tr = build(N_TRAIN, 100)
    x0, r, VV = test_batch()
    out = {}
    for kind, disp, _ in ARMS:
        div = {sv: [] for sv in SIGMAS}
        ident, traj = [], []
        t0 = time.time()
        for s in range(SEEDS):
            SEED = s
            globals()['SEED'] = s
            path = model_path(kind, s)
            if TRAINING:
                op, _, _ = train_arm(kind, tr)
                torch.save(op.state_dict(), path)
            else:
                if not os.path.exists(path):
                    raise SystemExit(
                        f'Missing {path}.\nEither keep the shipped saved_results/, or set '
                        'TRAINING = True at the top of this file to retrain.')
                op = new_model(kind, tr)
                op.load_state_dict(torch.load(path, map_location='cpu'), strict=False)
            op.eval()
            for sv in SIGMAS:
                div[sv].append(redeploy(op, kind, x0, r, VV[sv]))
            ok, t = recovers_unstable(op, kind)
            ident.append(bool(ok)); traj.append(t)
        out[kind] = dict(div=div, ident=ident, traj=traj)
        print(f'  {disp:14s} identifies {sum(ident):2d}/{SEEDS}   ' +
              '  '.join(f'sv={sv:g}: {int(sum(d > 0 for d in div[sv])):2d}/{SEEDS}'
                        for sv in SIGMAS) + f'   [{time.time() - t0:.0f}s]', flush=True)
    return out








# ========================== Figures and tables ==============================
if __name__ == '__main__':
    print(f'Experiment 1 --- {"TRAINING" if TRAINING else "loading saved models"}, '
          f'{SEEDS} runs per strategy\n')
    results = run()
    F.set_output(RES)
    F.table(results, ARMS, SIGMAS, SV_TABLE)
    F.figure(results, ARMS, X0_PROBE)
