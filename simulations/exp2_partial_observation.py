"""Experiment 2 (Section 6.3) --- point-mass robot under partial observation.

A stable planar point mass is driven in closed loop by a proportional controller; only the
POSITION is measured, y_t = p_t + v_t, and the measurement noise is AR(1) with rho = 0.9.
This is the setting in which closed-loop identification is classically biased: the feedback
correlates the input with the measurement noise, so a criterion that simulates the candidate
model on the RECORDED INPUT absorbs part of that noise into the learned dynamics.

Four strategies are compared across two sweeps --- excitation level sigma_r (noise-free
training) and AR(1) noise level sigma_v at the nominal excitation:

    indirect ICI (SSM)   fits S_hat(r): the loop cancellation removes the input entirely
    direct ICI (SSM)     free-runs the ICI model on the recorded u
    CLOE (LSTM)          simulates the closed loop of an uncertified model on r
    Direct OE (LSTM)     free-runs an uncertified model on the recorded u

Run it:

    python simulations/exp2_partial_observation.py

With TRAINING = False (default) the saved campaign is loaded; set it to True to retrain it
(16 cells x 4 arms, about a day on CPU; the loop is resumable). Either way the script then
evaluates and writes Table 3 and Figures 5 and 6 into
saved_results/exp2_partial_observation/.
"""
import json
import math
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
from models import (RobotsSystem, Proportional_Controller, ClosedLoopSystem,
                    SSMOperator, LSTMModel)
from utils import figures_exp2 as F

# ==============================================================================
TRAINING = False      # False: load the saved campaign.  True: retrain it (~1 day on CPU).
# ==============================================================================

RES  = os.path.join(BASE_DIR, 'saved_results', 'exp2_partial_observation')
MDIR = os.path.join(RES, 'models_n200')
WDIR = os.path.join(RES, 'waveforms')
OUT  = os.path.join(RES, 'results_n200.json')
for d in (RES, MDIR, WDIR):
    os.makedirs(d, exist_ok=True)
mse = nn.MSELoss()
res = {}        # campaign results, loaded by the commands below


def _load_campaign():
    if not os.path.exists(OUT):
        raise SystemExit(
            f'No stored results at {OUT}.\n'
            'Either keep the shipped saved_results/, or retrain with\n'
            '    python simulations/exp2_partial_observation.py train\n'
            '(the full campaign takes about a day on CPU).')
    return json.load(open(OUT))

# ========================== Setup --- edit these ============================
H_TR,  N_TR   = 100, 200        # training horizon / trajectories
H_TEST, N_TEST = 50, 100        # test horizon / trajectories (fixed, comparable across cells)
EPOCHS, RHO = 1500, 0.9         # training epochs; AR(1) noise correlation
SEED_TR, SEED_TE = 100, 9000    # data seeds (train / test)
RESTARTS = 3                    # LSTM best-of-N restarts on the AR(1) cells

SRS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]      # excitation sweep (noise-free training)
SVS = [0.1, 0.2, 0.5, 1.0, 2.0]             # AR(1) noise sweep, at sigma_r in {5, 20}
CELLS = [('white', sr, 0.0) for sr in SRS] + \
        [('ar1', sr, sv) for sr in (5.0, 10.0, 20.0) for sv in SVS]
# Figure 5 of the paper is the (sigma_r = 20, sigma_v = 1) AR(1) cell. Set WAVEFORM_CELLS
# to None to regenerate the whole grid instead.
WAVEFORM_CELLS = [('ar1', 20.0, 1.0)]

SR_NS = 10.0                                # excitation of the noise-sweep column shown in the paper

SSM_CERT = dict(n_layers=3, param='l2n', ff='LGLU2', gamma=10.0)   # certified deep SSM

# (label, arch, strat) — strat: 'indirect' = S(r), 'direct_ici' = G_ICI(u),
#                               'cloe' = CL(G,K)(r), 'oloe' = G(u)
ARMS = [('indirect ICI (SSM)', 'ssm_c', 'indirect'),
        ('direct ICI (SSM)',   'ssm_c', 'direct_ici'),
        ('NOE (LSTM)',         'lstm',  'oloe'),
        ('CLOE (LSTM)',        'lstm',  'cloe')]

# display names for figures/tables (JSON keys unchanged): NOE -> Direct OE, capitalized




# ========================== Shared helpers ==================================
def build(n, sr, sv, seed, noise='white', h=H_TEST, x0_zero=False):
    """Closed-loop records of the position-only robot (y = p + v) under K = I.
    x0_zero=True: from rest (the OL validation record is purely input-driven).
    Returns r, the realized closed-loop (u, y), the noise v, and the noise-free
    open-loop response y_OL = G(r) used as the OL ground truth."""
    gen = torch.Generator().manual_seed(seed)
    plant = RobotsSystem(n_agents=1, output_dim_agent=2)
    K = Proportional_Controller(input_k_dim=2, output_k_dim=2, kp=torch.eye(2),
                                y_target=torch.zeros(2))
    cl = ClosedLoopSystem(plant, K)
    x0 = torch.zeros(n, 1, 4)
    if not x0_zero:
        x0[:, :, :2] = torch.rand(n, 1, 2, generator=gen) * 20 - 10
    r = torch.randn(n, h, 2, generator=gen) * sr
    e = torch.randn(n, h, 2, generator=gen)
    if noise == 'ar1':                          # AR(1), variance-matched to sv
        v = torch.zeros_like(e); v[:, 0] = e[:, 0]
        for t in range(1, h):
            v[:, t] = RHO * v[:, t - 1] + np.sqrt(1 - RHO ** 2) * e[:, t]
        v = v * sv
    else:
        v = e * sv
    with torch.no_grad():
        u, y = cl(x0, r, v); y_OL = plant(x0, r, None)
    return dict(x0=x0, r=r, u=u, y=y, v=v, y_OL=y_OL), K


def per_traj_fit(yt, yp):
    """FIT [%] per trajectory (MATLAB `compare` convention)."""
    yt = yt.detach().cpu().numpy(); yp = yp.detach().cpu().numpy(); out = []
    for i in range(yt.shape[0]):
        num = np.linalg.norm((yt[i] - yp[i]).reshape(-1))
        den = np.linalg.norm((yt[i] - yt[i].mean(0, keepdims=True)).reshape(-1))
        out.append(100.0 * (1 - num / den) if den > 1e-9 else 0.0)
    return out


def new_op(arch):
    if arch == 'ssm_c':
        return SSMOperator(2, 2, 8, 8, initialization_std=0.1, **SSM_CERT).to(device)
    return LSTMModel(2, 2, hidden_dim=24, num_layers=1).to(device)   # small: avoids noise memorization


# ========================== Training ========================================
def train_arm(arch, strat, tr, K, seed):
    """Train one arm on the training records `tr`; returns (model, train MSE)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    op = new_op(arch)
    if arch == 'lstm':
        op.set_norm_stats(tr['u'].reshape(-1, 2).mean(0), tr['u'].reshape(-1, 2).std(0),
                          tr['y'].reshape(-1, 2).mean(0), tr['y'].reshape(-1, 2).std(0))
    lr = 0.01 if arch == 'ssm_c' else (1e-3 if strat == 'cloe' else 3e-3)
    opt = torch.optim.Adam(op.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)
    ici = strat in ('indirect', 'direct_ici')
    Gh = ClosedLoopSystem(op, K, negative=True) if ici else None   # G_ICI = (I - op K)^{-1}-type loop
    clm = ClosedLoopSystem(op, K)
    tl = float('nan')
    for _ in range(EPOCHS):
        op.train(); opt.zero_grad()
        if strat == 'indirect':
            yh = op.run(tr['x0'], tr['r'])            # S(r): op models the closed-loop map
        elif strat == 'direct_ici':
            _, yh = Gh(tr['x0'], tr['u'], None)       # G_ICI(u)
        elif strat == 'cloe':
            _, yh = clm(tr['x0'], tr['r'], None)      # CL(G, K)(r)
        else:                                         # 'oloe' / NOE
            yh = op.run(tr['x0'], tr['u'])            # G(u)
        loss = mse(yh, tr['y'])
        if not torch.isfinite(loss):
            break
        loss.backward(); torch.nn.utils.clip_grad_norm_(op.parameters(), 1e3)
        opt.step(); sch.step(); tl = float(loss)
    op.eval()
    return op, tl


def ol_base(op, strat, K):
    """The object whose free run is the identified OPEN-LOOP model G-hat."""
    return ClosedLoopSystem(op, K, negative=True) if strat in ('indirect', 'direct_ici') else op


# ========================== Test ============================================
_teM = {}     # cached noise-free test records, one per excitation level
_reg = {}     # cached regulation-test batch (shared by every arm)


def matched_record(sr):
    """Fixed OL validation record at the training excitation (from rest, noise-free)."""
    if sr not in _teM:
        _teM[sr] = build(N_TEST, sr, 0.0, SEED_TE, 'white', x0_zero=True)[0]
    return _teM[sr]


def regulation_test(K):
    """Clean regulation ground truth: r = 0, v = 0, x0 ~ U(-10,10)^2 (100 rollouts)."""
    if not _reg:
        gen = torch.Generator().manual_seed(SEED_TE)
        x0 = torch.zeros(N_TEST, 1, 4); x0[:, :, :2] = torch.rand(N_TEST, 1, 2, generator=gen) * 20 - 10
        r0 = torch.zeros(N_TEST, H_TEST, 2)
        plant = RobotsSystem(n_agents=1, output_dim_agent=2)
        with torch.no_grad():
            ytr = ClosedLoopSystem(plant, K)(x0, r0, None)[1]
        _reg.update(x0=x0, r0=r0, ytr=ytr)
    return _reg


def eval_arm(op, strat, K, sr):
    """Noise-free tests -> (olm_list, clreg_list)."""
    base = ol_base(op, strat, K)
    teM, rg = matched_record(sr), regulation_test(K)
    with torch.no_grad():
        yF = base(teM['x0'], teM['r'], None)[1] if strat in ('indirect', 'direct_ici') \
             else op.run(teM['x0'], teM['r'])
        yR = ClosedLoopSystem(base, K)(rg['x0'], rg['r0'], None)[1]
    olm = per_traj_fit(teM['y_OL'], yF) if torch.isfinite(yF).all() else []
    clr = per_traj_fit(rg['ytr'], yR) if torch.isfinite(yR).all() else []
    return olm, clr


def load_arm(nz, sr, sv, arch, strat, K):
    p = os.path.join(MDIR, f'{nz}_sr{sr:g}_sv{sv:g}_{arch}_{strat}.pt')
    op = new_op(arch)
    sd = torch.load(p, weights_only=True)
    op.load_state_dict({k: v for k, v in sd.items() if k != 'x'}, strict=False)
    op.eval()
    return op


# ========================== Figures and tables ==============================




# ------------------------------- Table 3 -------------------------------------




# ------------------------------- Figure 5 ------------------------------------




# --------------------------- noise-absorption diagnostics ---------------------
# A model that only explains the plant cannot beat the noise floor on the TRAINING data:
# its residual against the measured y is at least the noise it cannot predict. Going below
# the floor means part of v has been absorbed into the learned dynamics.
#
# Caveat worth keeping in mind when reading these numbers: in CLOSED LOOP the noise-free
# output is itself driven by past noise, since u = K(x + v) + r. An r-driven model can
# therefore sit slightly below the floor just by approximating a state that correlates with
# v. The ratio is a diagnostic, not a clean measure of absorption.
DIAG_ARMS = [('ssm_c', 'indirect', 'Indirect ICI', 'r'),
             ('ssm_c', 'direct_ici', 'Direct ICI', 'u'),
             ('lstm', 'cloe', 'CLOE', 'r'),
             ('lstm', 'oloe', 'Direct OE', 'u')]


def cmd_diagnostics(args=None, sr=10.0, svs=(0.5, 1.0, 2.0)):
    print(f'AR(1) noise (rho={RHO}), sigma_r={sr:g}, training records '
          f'N={N_TR}, T={H_TR}\n')
    print(f'{"sigma_v":>8s}  {"arm":12s} {"driven":>6s} {"rms vs y":>10s} {"floor":>8s} {"ratio":>7s}')
    for sv in svs:
        tr, K = build(N_TR, sr, sv, SEED_TR, noise='ar1', h=H_TR)
        for arch, strat, lab, drv in DIAG_ARMS:
            torch.manual_seed(0); np.random.seed(0); random.seed(0)
            f = os.path.join(MDIR, f'ar1_sr{sr:g}_sv{sv:g}_{arch}_{strat}.pt')
            if not os.path.exists(f):
                print(f'{sv:8g}  {lab:12s} {drv:>6s}   (missing {os.path.basename(f)})')
                continue
            op = new_op(arch)
            if arch == 'lstm':
                op.set_norm_stats(tr['u'].reshape(-1, 2).mean(0), tr['u'].reshape(-1, 2).std(0),
                                  tr['y'].reshape(-1, 2).mean(0), tr['y'].reshape(-1, 2).std(0))
            op.load_state_dict(torch.load(f, map_location='cpu'), strict=False)
            op.eval()
            with torch.no_grad():
                if drv == 'u':                       # free run on the recorded input
                    yh = op.run(tr['x0'], tr['u'])
                else:                                # closed loop driven by the reference
                    cl = (ClosedLoopSystem(ClosedLoopSystem(op, K, negative=True), K)
                          if strat == 'indirect' else ClosedLoopSystem(op, K))
                    yh = cl(tr['x0'], tr['r'], None)[1]
            r = (yh - tr['y']).reshape(-1).numpy()
            r = r[np.isfinite(r)]
            rms = float(np.sqrt((r ** 2).mean()))
            print(f'{sv:8g}  {lab:12s} {drv:>6s} {rms:10.3f} {sv:8.2f} {rms / sv:7.2f}')
        print()


# ------------------------- retrain the whole campaign -------------------------
def cmd_train(args):
    """16 cells x 4 arms (plus LSTM restarts on the AR(1) cells). Resumable: keys
    already present in the results file are skipped."""
    res = _load_campaign() if os.path.exists(OUT) else {}
    t0 = time.time()
    for nz, sr, sv in CELLS:
        tr, K = build(N_TR, sr, sv, SEED_TR, nz, h=H_TR)
        for lab, arch, strat in ARMS:
            key = f'sr{sr:g}|sv{sv:g}|{lab}'
            if key in res:
                continue
            n_rs = RESTARTS if (arch == 'lstm' and nz == 'ar1') else 1
            best = None
            for k in range(n_rs):
                op_k, tl_k = train_arm(arch, strat, tr, K, seed=k)
                if best is None or (np.isfinite(tl_k) and tl_k < best[1]):
                    best = (op_k, tl_k)
            op, tl = best
            torch.save(op.state_dict(),
                       os.path.join(MDIR, f'{nz}_sr{sr:g}_sv{sv:g}_{arch}_{strat}.pt'))
            olm, clr = eval_arm(op, strat, K, sr)
            res[key] = dict(nz=nz, sr=sr, sv=sv, train_mse=tl,
                            olm_list=olm, clreg_list=clr)
            json.dump(res, open(OUT, 'w'))
            print(f'[sr={sr:g} sv={sv:g} {nz}] {lab:20s} OL {np.mean(olm) if olm else float("nan"):7.1f} '
                  f'CLreg {np.mean(clr) if clr else float("nan"):7.1f}  ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    mode = 'TRAINING' if TRAINING else 'loading the saved campaign'
    print(f'Experiment 2 --- {mode}\n')
    if TRAINING:
        cmd_train(None)
    F.set_data(_load_campaign(), dict(
        RES=RES, WDIR=WDIR, ARMS=ARMS, SRS=SRS, SVS=SVS, CELLS=CELLS, SR_NS=SR_NS,
        H_TEST=H_TEST, N_TEST=N_TEST, SEED_TR=SEED_TR, WAVEFORM_CELLS=WAVEFORM_CELLS,
        build=build, per_traj_fit=per_traj_fit, load_arm=load_arm, ol_base=ol_base))
    F.table()
    F.sweeps()
    F.waveform_figures()
    cmd_diagnostics()
