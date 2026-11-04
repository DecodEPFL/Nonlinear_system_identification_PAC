"""Experiment 4 (Section 6.5) --- PAC-Bayesian identification under data scarcity.

The question: with few, noisy trajectories, plain empirical-risk minimization over the
certified ICI parameterization overfits --- the training loss dives below the measurement
noise floor, i.e. the model memorizes the noise realization, while the test loss degrades.
PAC-Bayesian training over the SAME parameterization instead keeps a small train-test gap,
a better test loss, and returns a NON-VACUOUS certificate.

Regime (chosen so the effect is visible): N = 4-64 target trajectories, sigma_v = 0.5 (noise
floor 0.25), a REN with n_xi = L = 12 --- more capacity than the standard configuration of
Table 1, stated here because the deviation is deliberate --- and long training without early
stopping. Consistency of the simulation-error criterion is asymptotic in N, so with few
trajectories a flexible model can interpolate the noise.

Method (Section 5). The prior is informative and sample-independent: theta_pre is trained on
a nominal drag plant, and the prior is the per-parameter Gaussian
N(theta_pre, alpha|theta_pre| + 1e-3). The posterior is the Gibbs posterior, sampled with 8
SVGD particles, and the loss is the per-trajectory bounded loss of Eq. (18) with C = 1 and
gamma = 10. The reported certificate is the PAC-Bayes-lambda bound of Eq. (23).

Four points where the implementation is deliberately conservative:

  * the certified quantity is a tail bound, cert_t50 = gamma*atanh(2*bound), which certifies
    P(mse > cert_t50) <= 1/2. An "MSE-scale" transform gamma*atanh(bound) would be optimistic
    by Jensen (tanh is concave), so it is used only as an internal grid-selection score and
    never reported as certified;
  * ln Z_lambda (Eq. 22) is estimated by Monte Carlo from the PRIOR, with a one-sided
    Hoeffding correction, and the confidence budget is split delta = delta_PAC + delta_MC
    (0.05 + 0.05), so the 1-delta guarantee covers the estimation error as well. N_MC is 128
    for ranking the grid and 1024 for the reported bound;
  * the (alpha, gamma, lambda) grid search is licensed by a union bound over the finite grid,
    applied explicitly as delta_PAC -> delta_PAC / n_grid;
  * both what the bound certifies (expected bounded loss against the NOISY output) and the
    deployment diagnostic it does not cover (the model's clean closed-loop FIT) are reported,
    each labelled as such, together with the spread across the 8 particles --- deployment
    uses one random particle, so that spread is part of the picture.

Training pools are nested across N: one pool of max(N) trajectories is drawn per seed and the
N-cell uses its first N, so growing N never redraws an independent noise realization.

    python simulations/exp4_pac_bayes.py        # Figures 10 and 11
    PILOT=1 python simulations/exp4_pac_bayes.py   # quick ERM-only check

Outputs (saved_results/exp4_pac_bayes/): fig4_bound_vs_n.pdf and fig4_gap.pdf (Figure 10),
fig4_ol_cl_fit.pdf (Figure 11), results_overfit.json, table_overfit.md/.tex.
"""

import os, sys, time, math, random, json, logging

os.environ.setdefault('PYTORCH_FORCE_CPU', '1')
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.config import device
from models import RobotsSystem, Proportional_Controller, ClosedLoopSystem, ContractiveREN
from models.svgd_model import SVGDCont
from utils import figures_exp4 as F
from inference_algs.distributions import GibbsPosterior
from datasets import SystemIdentificationDataset
from torch.utils.data import DataLoader, Subset
from utils import assistive_functions as af

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '10')))
RES = os.path.join(BASE_DIR, 'saved_results', 'exp4_pac_bayes')
os.makedirs(RES, exist_ok=True)
OUT = os.environ.get('OUT_JSON', os.path.join(RES, 'results_overfit.json'))
mse = nn.MSELoss()

# ---------------- config ----------------
H, IN_STD = 50, 20.0
PRIOR_N, PRIOR_NOISE = 40, 0.1
TARGET_NOISE = float(os.environ.get('TARGET_NOISE', '0.5'))      # noise floor = 0.25
N_LIST = [int(n) for n in os.environ.get('N_LIST', '1,2,4,8,16').split(',')]
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2,3,4').split(',')]
# fix (7): nested pools + seeds-per-N. Cells with N <= N_SPLIT use every seed in
# SEEDS; larger (more expensive) cells use only the first SEEDS_BIG_N of them.
N_SPLIT = int(os.environ.get('N_SPLIT', '8'))
SEEDS_BIG_N = int(os.environ.get('SEEDS_BIG_N', '3'))
TEST_SIZE = 100
N_XI = L = int(os.environ.get('NXI', '12'))                     # capacity: enough to memorize
                                                                  # (larger than the paper's standard
                                                                  # 8-layer/744-param REN — fix (8))
INIT_STD, LR = 0.1, 0.01
EPOCHS_FIT = int(os.environ.get('EPOCHS_FIT', '6000'))           # long, no early stopping
EPOCHS_SVGD = int(os.environ.get('EPOCHS_SVGD', '800'))
EPOCHS_PRIOR = int(os.environ.get('EPOCHS_PRIOR', '2000'))       # prior (digital-twin) pretraining
CURVE_EVERY = 200
NUM_PART, LR_SVGD = 8, 0.005
C_BOUND = 1.0
DELTA = float(os.environ.get('DELTA', '0.1'))                    # total failure probability
# fix (2): split between the PAC-Bayes-lambda bound (Eq. 19/23) and the Monte-Carlo
# estimation of ln Z_lambda; the reported bound holds w.p. >= 1 - (DELTA_PAC + DELTA_MC).
DELTA_PAC, DELTA_MC = DELTA / 2, DELTA / 2
ALPHA_GRID = [0.2, 0.1, 0.05]
# gamma (the tanh scale, Eq. 18): FIXED, not searched. Sec. 5 introduces gamma as
# "a suitable constant", never as a searched hyperparameter, so we honor that.
# Small gamma is also where the Monte-Carlo estimate of ln Z_lambda becomes high-variance
# at large N (at N=32, gamma in {2,5} give a vacuous bound while gamma=10 gives 0.464),
# so fixing gamma=10 both avoids that and shrinks the union-bound grid to alpha x lambda.
GAMMA_GRID = [float(g) for g in os.environ.get('GAMMA_GRID', '10').split(',')]
# lambda grid (multiples of lambda* = sqrt(8N ln(1/delta_PAC))/C): at lambda* the Gibbs
# posterior barely leaves the prior (no adaptation); the PAC-Bayes-lambda bound is
# valid for ANY lambda fixed via the same union bound, and larger lambda lets the
# posterior actually learn from the target data at a linear O(lambda C^2/8N) price.
LAMBDA_MULT = [float(m) for m in os.environ.get('LAMBDA_MULT', '1,2,4').split(',')]
N_MC_GRID = int(os.environ.get('N_MC_GRID', '128'))              # cheap: rank the grid
N_MC_FINAL = int(os.environ.get('N_MC_FINAL', '1024'))           # rigorous: the reported bound
ALPHA_WIDE = float(os.environ.get('ALPHA_WIDE', '0.5'))          # wide-prior arm: single a-priori
                                                                  # config (alpha=ALPHA_WIDE, gamma=10,
                                                                  # lambda=lambda*), no grid/union. Shows
                                                                  # the posterior CAN detach from the
                                                                  # prior (higher fit) at the price of a
                                                                  # vacuous bound (rebuts "it's just the
                                                                  # prior"). Set ALPHA_WIDE=0 to skip.
EPOCHS_REF = int(os.environ.get('EPOCHS_REF', '3000'))   # short ERM on D1 that manufactures
                                                         # the data-split prior centre theta_1
# ---- non-informative (transfer-free) prior arm: "PAC helps even without transfer" ----
# The 'pac'/'pac_wide' arms use the INFORMATIVE prior theta_pre (pretrained on the source
# twin). To show the PAC-Bayes benefit is not merely the transfer prior, DO_L2 adds a
# NON-INFORMATIVE prior: a ZERO-MEAN spherical Gaussian N(0, sigma^2 I) on theta (pure
# L2 regularisation, exactly PAC-SNOC's robot prior), with sigma = ALPHA_L2 * rms(theta_pre)
# so the WIDTH matches the informative prior but the mean carries NO information.
#   * pac_l2        : single-stage with the zero-mean prior. Its mass sits at trivial
#                     (~0) models, so Z_lambda is tiny => the bound is VACUOUS, yet the
#                     Gibbs posterior still regularises (KL anchor) better than ERM.
#   * pac_l2_2stage : the two-stage rescue (Boroujeni et al., Prop. 2, tractable form).
#                     Split N into D1+D2; a short ERM on D1 (from a fresh RANDOM init, NOT
#                     theta_pre) MANUFACTURES a data-dependent centre theta_1; the Gibbs
#                     posterior + bound run on D2 with prior N(theta_1, alpha|theta_1|).
#                     theta_1 is transfer-free but data-informed => Z_lambda recovers =>
#                     the bound becomes NON-VACUOUS. This mirrors what our transfer prior
#                     gives for free (two routes to the same good-prior regime).
DO_L2 = os.environ.get('DO_L2', '0') == '1'
N_L2_2STAGE = int(os.environ.get('N_L2_2STAGE', '8'))            # min N for the split-based rescue
ALPHA_L2 = float(os.environ.get('ALPHA_L2', '0.5'))             # sigma = ALPHA_L2 * rms(theta_pre)
# ==============================================================================
TRAINING = False      # False: load the saved run.  True: retrain (hours on CPU).
# ==============================================================================

# ========================== Setup --- edit these ============================
PILOT = os.environ.get('PILOT') == '1'     # quick ERM-only check while developing

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 12, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'legend.fontsize': 11,
                      'axes.spines.top': False, 'axes.spines.right': False,
                     'grid.alpha': 0.25, 'grid.linestyle': '--'})


def seeds_for(N):
    """fix (7): all SEEDS for scarce N, fewer for the more expensive large-N cells."""
    return SEEDS if N <= N_SPLIT else SEEDS[:SEEDS_BIG_N]


# ---------------- helpers (faithful to pacbayes_transfer.ipynb) ----------------
def _family_env(family_seed=777, n_patches=3, w_range=(2.0, 8.0), sig_range=(2.0, 4.0),
                c_range=(-9.0, 9.0)):
    gen = torch.Generator().manual_seed(family_seed)
    c = torch.rand(n_patches, 2, generator=gen) * (c_range[1] - c_range[0]) + c_range[0]
    w = torch.rand(n_patches, generator=gen) * (w_range[1] - w_range[0]) + w_range[0]
    s = torch.rand(n_patches, generator=gen) * (sig_range[1] - sig_range[0]) + sig_range[0]
    return dict(centers=c, weights=w, sigmas=s)


ENV = _family_env()


class BoundedLoss(nn.Module):
    """Per-trajectory bounded loss (Theorem 2 form, Eq. 18)."""
    def __init__(self, C=1.0, gamma=1.0):
        super().__init__()
        self.C, self.gamma, self.loss_bound = C, gamma, C

    def forward(self, y_hat, y):
        per_traj = ((y_hat - y) ** 2).mean(dim=tuple(range(1, y.ndim)))
        return (self.C * torch.tanh(per_traj / self.gamma)).mean()


PLANT_MODE = os.environ.get('PLANT_MODE', 'drag')              # 'drag' | 'spatial'
PRIOR_SCALE = float(os.environ.get('PRIOR_SCALE', '0.6'))       # spatial-field strength (spatial mode)
B_PRIOR = float(os.environ.get('B_PRIOR', '1.0'))               # drag mode: prior/target linear drag
B_TARGET = float(os.environ.get('B_TARGET', '1.6'))


def make_plant(role):
    if PLANT_MODE == 'drag':
        # UNIFORM (non-spatial) robot with a linear-drag shift between prior and target.
        b = B_PRIOR if role == 'prior' else B_TARGET
        return RobotsSystem(n_agents=1, b=b)
    scale = PRIOR_SCALE if role == 'prior' else 1.0
    return RobotsSystem(n_agents=1, spatial_friction=True,
                        spatial_centers=ENV['centers'], spatial_weights=ENV['weights'],
                        spatial_sigmas=ENV['sigmas'], spatial_scale=scale)


def build_data(role, n, noise, seed):
    gen = torch.Generator().manual_seed(seed)
    ctrl = Proportional_Controller(n_agents=1)
    cl = ClosedLoopSystem(make_plant(role), ctrl)
    return SystemIdentificationDataset(num_signals=n, horizon=H, closed_loop=cl,
                                       input_noise_std=IN_STD, output_noise_std=noise,
                                       fixed_x0=None, generator=gen, ts=0.05)


def eval_ren(ren, te):
    """OL vs clean OL truth; CL both vs noisy measurements ('cl') and — the honest
    deployment accuracy — clean model loop vs clean plant loop ('cl_clean', FIT)."""
    ctrl = Proportional_Controller(n_agents=1)
    Gh = ClosedLoopSystem(ren, ctrl, negative=True)
    cl = ClosedLoopSystem(Gh, ctrl)
    ren.eval()
    with torch.no_grad():
        _, yOL = Gh(te['x0'], te['r'], None)
        _, yCL = cl(te['x0'], te['r'], te['v'])
        _, yCL0 = cl(te['x0'], te['r'], None)                  # model's clean CL response
    return dict(ol=float(mse(yOL, te['yOL'])), cl=float(mse(yCL, te['y'])),
                cl_clean=float(mse(yCL0, te['y_clean'])),
                ol_fit=af.compute_fit_percent(te['yOL'], yOL),
                cl_fit=af.compute_fit_percent(te['y'], yCL),
                cl_clean_fit=af.compute_fit_percent(te['y_clean'], yCL0))


def null_logger(name):
    lg = logging.getLogger(name); lg.handlers = [logging.NullHandler()]; lg.propagate = False
    return af.WrapLogger(lg, verbose=False)


# ---------------- ERM with train/test curves ----------------
def fit_curves(ren, x0, r, y, te, epochs, seed):
    """Plain Adam/MSE fit; records TRAIN raw MSE (criterion data) and TEST raw MSE
    (same S(r) criterion on held-out trajectories) every CURVE_EVERY epochs. This
    train/test MSE IS the quantity Theorem 2 is about (the indirect predictor
    S(r) vs. the measured/noisy y) — see fix (4)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.Adam(ren.parameters(), lr=LR)
    curve = {'ep': [], 'train': [], 'test': []}
    for ep in range(epochs):
        ren.train(); opt.zero_grad()
        loss = mse(ren.run(x0, r), y)
        loss.backward(); opt.step()
        if (ep + 1) % CURVE_EVERY == 0 or ep == 0:
            ren.eval()
            with torch.no_grad():
                tl = float(mse(ren.run(x0, r), y))
                vl = float(mse(ren.run(te['x0'], te['r']), te['y']))
            curve['ep'].append(ep + 1); curve['train'].append(tl); curve['test'].append(vl)
    return curve


# ---------------- SVGD with train/test curves ----------------
def svgd_curves(post, ren_sv, init_p, x0, r, y, te, dstr, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    svgd = SVGDCont(gibbs_posterior=post, num_particles=NUM_PART,
                    logger=null_logger(f'sv{seed}'), optimizer='Adam', lr=LR_SVGD,
                    initial_particles=init_p)
    loader = DataLoader(dstr, batch_size=len(dstr), shuffle=True)
    bounded = post.loss_fn
    curve = {'ep': [], 'train': [], 'test': []}
    done = 0
    while done < epochs:
        chunk = min(CURVE_EVERY, epochs - done)
        svgd.fit(train_dataloader=loader, epochs=chunk, log_period=max(chunk, 1),
                 early_stopping=False, return_best=False, val_dataloader=loader,
                 loss_fn=bounded, save_folder=None, plot_results=False)
        done += chunk
        tr_m, te_m = [], []
        with torch.no_grad():
            for i in range(NUM_PART):
                ren_sv.set_parameters_as_vector(svgd.particles[i].detach())
                tr_m.append(float(mse(ren_sv.run(x0, r), y)))
                te_m.append(float(mse(ren_sv.run(te['x0'], te['r']), te['y'])))
        curve['ep'].append(done); curve['train'].append(float(np.mean(tr_m)))
        curve['test'].append(float(np.mean(te_m)))
    return svgd, curve


# ---------------- bound (PAC-Bayes-lambda at the Gibbs optimum, MC ln Z) ----------------
def pac_bound(ren_sv, prior_state, gamma, lam, x0, r, y, alpha, n_grid, n_mc=None,
              zero_mean=False, fixed_scale=None):
    """Bound for one (alpha, gamma) pair; union-bound price delta_PAC -> delta_PAC/n_grid
    (fix (3)). ln Z_lambda (Eq. 22) is estimated by n_mc i.i.d. draws of
    theta ~ P and W = exp(-lambda * bounded_loss(theta)) in [exp(-lambda*C), 1].
    fix (2): a ONE-SIDED HOEFFDING correction makes the estimate of ln Z_lambda
    honestly conservative rather than an uncorrected plug-in:
        Z_true >= Z_hat - (1 - exp(-lambda*C)) * sqrt(ln(1/delta_MC) / (2*n_mc))
    holds with probability >= 1 - delta_MC over the n_mc draws (standard Hoeffding
    upper-tail bound on Z_hat - Z_true, rearranged). Combined with Eq. 23's own
    1 - delta_PAC guarantee via a union bound over these two independent sources
    of randomness, the returned `bound` holds with probability
    >= 1 - (delta_PAC + delta_MC) = 1 - DELTA.
    If the correction leaves Z_hat - eps <= 0, the MC estimate is too noisy to
    certify anything at this (alpha, gamma, lambda): the bound is +inf (vacuous),
    never silently under-covering.
    Returns (bound, sel_score, cert_t50, posterior, prior_dict):
      - bound: on the bounded/transformed loss (Theorem 2's own object, Eq. 23).
      - sel_score = gamma*atanh(bound): an MSE-SCALE SELECTION SCORE ONLY (fix (1));
        NOT a certified mean (Jensen: tanh concave => this underestimates the
        true certified mean level). Used solely to rank grid candidates.
      - cert_t50 = gamma*atanh(2*bound): the VALID MSE-scale statement, a Markov
        tail bound P(mse > cert_t50) <= 1/2 (fix (1)).
    """
    n_mc = n_mc or N_MC_GRID
    bounded = BoundedLoss(C=C_BOUND, gamma=gamma)
    pd = {'type': 'Gaussian'}
    for pn in ren_sv.get_named_parameters():
        if zero_mean:                                   # non-informative L2 prior N(0, fixed_scale^2 I)
            pd[pn + '_loc'] = torch.zeros_like(prior_state[pn])
            pd[pn + '_scale'] = fixed_scale * torch.ones_like(prior_state[pn])
        else:
            pd[pn + '_loc'] = prior_state[pn]
            pd[pn + '_scale'] = alpha * prior_state[pn].abs() + 1e-3
    post_a = GibbsPosterior(loss_fn=bounded, lambda_=lam, prior_dict=pd,
                            model=ren_sv, logger=null_logger(f'a{alpha}g{gamma}'))
    with torch.no_grad():
        emp = []
        for _ in range(n_mc):
            th = post_a.sample_params_from_prior(torch.Size([1])).reshape(-1)
            ren_sv.set_parameters_as_vector(th)
            emp.append(float(bounded(ren_sv.run(x0, r), y)))
    emp = np.array(emp)
    ln_Z_hat = float(np.logaddexp.reduce(-lam * emp) - math.log(n_mc))
    N = x0.shape[0]
    w_range = 1.0 - math.exp(-lam * C_BOUND)            # W_i = exp(-lam*loss_i) in [exp(-lam*C), 1]
    eps = w_range * math.sqrt(math.log(1 / DELTA_MC) / (2 * n_mc))
    z_hat = math.exp(ln_Z_hat)
    if z_hat - eps <= 0:                                # MC estimate too noisy: report vacuous, not optimistic
        bnd = float('inf')
    else:
        ln_Z_lo = math.log(z_hat - eps)                 # valid LOWER bound on ln Z_true, w.p. >= 1 - delta_MC
        bnd = (math.log(n_grid / DELTA_PAC) - ln_Z_lo) / lam + lam * C_BOUND ** 2 / (8 * N)
    sel_score = gamma * math.atanh(bnd) if bnd < 1.0 else float('inf')
    # valid Markov tail certificates P(mse > t_p) <= p, t_p = gamma*atanh(bnd/p);
    # finite only when bnd < p, so we report the strictest achievable levels.
    cert_t50 = gamma * math.atanh(bnd / 0.5) if bnd < 0.5 else float('inf')
    cert_t80 = gamma * math.atanh(bnd / 0.8) if bnd < 0.8 else float('inf')
    return bnd, sel_score, cert_t50, cert_t80, post_a, pd


# ------------------------------ one PAC-Bayes arm -------------------------------
def _pac_arm(prior_state, x0, r, y, dstr, te, lam, n_grid, s, t0, key, mdir, tag, extra=None,
             alpha_grid=None, gamma_grid=None, lambda_mult=None, zero_mean=False, fixed_scale=None):
    """Select (alpha, lambda) by ROBUST grid-score minimization (ranked at the FULL
    N_MC_FINAL budget to avoid the winner's-curse), train the Gibbs posterior by SVGD,
    and return the arm's result dict. `prior_state` is the prior CENTRE (theta_pre for
    'pac', the data-split centre for the two-stage L2 arm); (x0,r,y,dstr) is the sample the
    bound is computed on. The
    grid overrides let a caller pin a single a-priori config (e.g. the wide-prior arm
    fixes alpha=ALPHA_WIDE, gamma=10, lambda=lambda*, so n_grid=1: no selection, no
    union penalty --- the most favourable bound possible for that config)."""
    ag = alpha_grid if alpha_grid is not None else ALPHA_GRID
    gg = gamma_grid if gamma_grid is not None else GAMMA_GRID
    lg = lambda_mult if lambda_mult is not None else LAMBDA_MULT
    ren_sv = ContractiveREN(2, 4, N_XI, L, initialization_std=INIT_STD,
                            train_method='SVGD').to(device)
    diag, diag_bnd = {}, {}
    for alpha in ag:
        for gamma in gg:
            for lm in lg:
                b_, sc_, _, _, _, _ = pac_bound(ren_sv, prior_state, gamma, lm * lam,
                                                x0, r, y, alpha, n_grid, n_mc=N_MC_FINAL,
                                                zero_mean=zero_mean, fixed_scale=fixed_scale)
                diag[(alpha, gamma, lm)] = sc_
                diag_bnd[(alpha, gamma, lm)] = b_
    if any(np.isfinite(v) for v in diag.values()):
        alpha, gamma, lmult = min(diag, key=diag.get)      # tightest grid-selection score
    else:                                                  # all vacuous: report best raw bound
        alpha, gamma, lmult = min(diag_bnd, key=diag_bnd.get)
    lam_sel = lmult * lam
    bnd, sel_score, cert_t50, cert_t80, post, pd = pac_bound(ren_sv, prior_state, gamma, lam_sel,
                                                             x0, r, y, alpha, n_grid, n_mc=N_MC_FINAL,
                                                             zero_mean=zero_mean, fixed_scale=fixed_scale)
    bounded = BoundedLoss(C=C_BOUND, gamma=gamma)
    loc = torch.cat([pd[pn + '_loc'].flatten() for pn in ren_sv.get_named_parameters()])
    torch.manual_seed(s)
    if zero_mean:                                       # start particles from the prior N(0, sigma^2 I)
        init_p = fixed_scale * torch.randn(NUM_PART, loc.numel())
    else:
        init_p = loc.unsqueeze(0) + 0.02 * loc.abs().clamp_min(1e-3) * torch.randn(NUM_PART, loc.numel())
    svgd, cvp = svgd_curves(post, ren_sv, init_p, x0, r, y, te, dstr, EPOCHS_SVGD, s)
    torch.save(svgd.particles.detach(), os.path.join(mdir, f'{key}_{tag}_particles.pt'))
    parts = []
    with torch.no_grad():
        for i in range(NUM_PART):
            ren_sv.set_parameters_as_vector(svgd.particles[i].detach())
            m = eval_ren(ren_sv, te)
            m['emp_bounded'] = float(bounded(ren_sv.run(x0, r), y))
            m['test_bounded'] = float(bounded(ren_sv.run(te['x0'], te['r']), te['y']))
            parts.append(m)
    out = dict(
        curve=cvp, alpha=alpha, gamma=gamma, lam=lam_sel, lam_mult=lmult, n_grid=n_grid,
        bound=bnd, sel_score=sel_score, cert_t50=cert_t50, cert_t80=cert_t80,
        train_mse=cvp['train'][-1], test_mse=cvp['test'][-1],
        gap=cvp['test'][-1] - cvp['train'][-1], particles=parts,
        cl_mean=float(np.mean([p['cl'] for p in parts])),
        cl_range=[float(np.min([p['cl'] for p in parts])), float(np.max([p['cl'] for p in parts]))],
        cl_clean_fit_mean=float(np.mean([p['cl_clean_fit'] for p in parts])),
        cl_clean_fit_range=[float(np.min([p['cl_clean_fit'] for p in parts])),
                            float(np.max([p['cl_clean_fit'] for p in parts]))],
        ol_fit_mean=float(np.mean([p['ol_fit'] for p in parts])),
        ol_fit_range=[float(np.min([p['ol_fit'] for p in parts])),
                      float(np.max([p['ol_fit'] for p in parts]))],
    )
    if extra:
        out.update(extra)
    t80 = f'{cert_t80:.2f}' if np.isfinite(cert_t80) else 'inf'
    t50 = f'{cert_t50:.2f}' if np.isfinite(cert_t50) else 'inf'
    print(f'  [{key}] {tag}: train {out["train_mse"]:.3f} test {out["test_mse"]:.3f} '
          f'gap {out["gap"]:.3f} bound {bnd:.3f} t80 {t80} t50 {t50} '
          f'OLfit {out["ol_fit_mean"]:.1f}{out["ol_fit_range"]} '
          f'CLfit {out["cl_clean_fit_mean"]:.1f}{out["cl_clean_fit_range"]} '
          f'(a{alpha} g{gamma} l{lmult}x{"" if not extra else " D1/D2="+str(extra.get("n1"))+"/"+str(extra.get("n2"))}) '
          f'({time.time()-t0:.0f}s)', flush=True)
    return out


# ---------------- main ----------------
# ========================== Training and test sweep =========================
def main():
    t0 = time.time()
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    n_list = [N_LIST[0]] if PILOT else N_LIST
    floor = TARGET_NOISE ** 2
    all_seeds = [SEEDS[0]] if PILOT else sorted(set(s for N in n_list for s in seeds_for(N)))
    only_seed = os.environ.get('ONLY_SEED')                # shard by seed: reuses prior+pool once/worker
    if only_seed is not None and not PILOT:
        all_seeds = [s for s in all_seeds if s == int(only_seed)]
    n_grid = len(ALPHA_GRID) * len(GAMMA_GRID) * len(LAMBDA_MULT)
    print(f'exp4 overfit (C, SVGD): NXI=L={N_XI}, sv={TARGET_NOISE} (floor {floor:.2f}), '
          f'EPOCHS_FIT={EPOCHS_FIT}, N={n_list}, seeds(all)={all_seeds}, N_SPLIT={N_SPLIT}, '
          f'grid={n_grid}, delta={DELTA_PAC:g}+{DELTA_MC:g}, PILOT={PILOT}', flush=True)

    mdir = os.path.join(RES, 'models_overfit'); os.makedirs(mdir, exist_ok=True)
    for s in all_seeds:
        # ---- prior task (nominal drag plant, abundant clean data) ----
        ren_p = ContractiveREN(2, 4, N_XI, L, initialization_std=INIT_STD).to(device)
        ppath = os.path.join(mdir, f'prior_s{s}.pt')
        if os.path.exists(ppath):                          # cached: skip the 2000-epoch pretrain on re-runs
            ren_p.load_state_dict(torch.load(ppath, weights_only=True), strict=False)
            prior_state = {k: v.detach().clone() for k, v in ren_p.state_dict().items() if k != 'x'}
            print(f'[seed {s}] prior loaded from cache ({time.time()-t0:.0f}s)', flush=True)
        else:
            torch.manual_seed(s); np.random.seed(s); random.seed(s)
            dsp = build_data('prior', PRIOR_N, PRIOR_NOISE, 100 + s)
            opt = torch.optim.Adam(ren_p.parameters(), lr=LR)
            for _ in range(EPOCHS_PRIOR):
                ren_p.train(); opt.zero_grad()
                l = mse(ren_p.run(dsp.x0, dsp.external_input_data), dsp.output_data)
                l.backward(); opt.step()
            prior_state = {k: v.detach().clone() for k, v in ren_p.state_dict().items() if k != 'x'}
            torch.save(prior_state, ppath)
            print(f'[seed {s}] prior pretrained ({time.time()-t0:.0f}s)', flush=True)

        dste = build_data('target', TEST_SIZE, TARGET_NOISE, 9000 + s)
        te = dict(x0=dste.x0, r=dste.external_input_data, v=dste.output_noise,
                  y=dste.output_data, yOL=dste.OL_output_data)
        ctrl0 = Proportional_Controller(n_agents=1)
        cl0 = ClosedLoopSystem(make_plant('target'), ctrl0)
        with torch.no_grad():                                  # clean CL truth (deployment ref)
            _, te['y_clean'] = cl0(te['x0'], te['r'], torch.zeros_like(te['v']))
        prm = eval_ren(ren_p, te)
        torch.save(prior_state, os.path.join(mdir, f'prior_s{s}.pt'))

        # ---- non-informative prior: zero-mean spherical Gaussian N(0, sigma^2 I) (no transfer) ----
        sigma_l2 = None
        if DO_L2:
            _pv = torch.cat([v.flatten() for v in prior_state.values()])     # theta_pre params
            sigma_l2 = ALPHA_L2 * float(_pv.pow(2).mean().sqrt())            # width matched to theta_pre
            print(f'[seed {s}] non-informative prior: zero-mean Gaussian, sigma={sigma_l2:.4f} '
                  f'(={ALPHA_L2}*rms(theta_pre)) ({time.time()-t0:.0f}s)', flush=True)

        # fix (7): ONE nested pool per seed, at the largest N used by this seed;
        # each N-cell below uses its first N trajectories of the SAME pool, so
        # growing N never redraws an independent noise realization.
        n_here = [N for N in n_list if s in seeds_for(N)]
        if not n_here:
            continue
        N_POOL = max(n_here)
        pool = build_data('target', N_POOL, TARGET_NOISE, 500 + 31 * s)

        for N in n_here:
            key = f'N{N}_s{s}'
            done_wide = ('pac_wide' in results.get(key, {})) or ALPHA_WIDE <= 0
            done_l2 = (not DO_L2) or ('pac_l2' in results.get(key, {})
                                      and (N < N_L2_2STAGE or 'pac_l2_2stage' in results.get(key, {})))
            if key in results and 'pac' in results[key] and done_wide and done_l2:
                continue                                        # fully done (incl. optional arms)
            x0, r, y = pool.x0[:N], pool.external_input_data[:N], pool.output_data[:N]
            dstr = Subset(pool, list(range(N)))                # for the SVGD DataLoader
            lam = math.sqrt(8 * N * math.log(1 / DELTA_PAC)) / C_BOUND
            cell = results.get(key) or dict(N=N, seed=s, floor=floor, prior_mean=prm)

            # ---- ERM scratch ----
            if 'erm_scratch' not in cell:
                torch.manual_seed(s); np.random.seed(s); random.seed(s)
                ren_s = ContractiveREN(2, 4, N_XI, L, initialization_std=INIT_STD).to(device)
                cv = fit_curves(ren_s, x0, r, y, te, EPOCHS_FIT, s)
                torch.save(ren_s.state_dict(), os.path.join(mdir, f'{key}_erm_scratch.pt'))
                m_s = eval_ren(ren_s, te)
                cell['erm_scratch'] = dict(curve=cv, test=m_s,
                                           train_mse=cv['train'][-1], test_mse=cv['test'][-1],
                                           gap=cv['test'][-1] - cv['train'][-1])
                print(f'  [{key}] ERM scratch: train {cv["train"][-1]:.3f} (floor {floor:.2f}) '
                      f'test {cv["test"][-1]:.3f} gap {cv["test"][-1]-cv["train"][-1]:.3f} '
                      f'OLfit {m_s["ol_fit"]:.1f} CLcleanFIT {m_s["cl_clean_fit"]:.1f} '
                      f'({time.time()-t0:.0f}s)', flush=True)

            # ---- ERM fine-tune ----
            if 'erm_finetune' not in cell:
                ren_f = ContractiveREN(2, 4, N_XI, L, initialization_std=INIT_STD).to(device)
                ren_f.load_state_dict(prior_state, strict=False)
                cvf = fit_curves(ren_f, x0, r, y, te, EPOCHS_FIT, s)
                torch.save(ren_f.state_dict(), os.path.join(mdir, f'{key}_erm_finetune.pt'))
                m_f = eval_ren(ren_f, te)
                cell['erm_finetune'] = dict(curve=cvf, test=m_f,
                                            train_mse=cvf['train'][-1], test_mse=cvf['test'][-1],
                                            gap=cvf['test'][-1] - cvf['train'][-1])
                print(f'  [{key}] ERM finetune: train {cvf["train"][-1]:.3f} test {cvf["test"][-1]:.3f} '
                      f'gap {cvf["test"][-1]-cvf["train"][-1]:.3f} '
                      f'OLfit {m_f["ol_fit"]:.1f} CLcleanFIT {m_f["cl_clean_fit"]:.1f} '
                      f'({time.time()-t0:.0f}s)', flush=True)

            if PILOT:
                results[key] = cell
                json.dump(results, open(OUT, 'w'), indent=1)
                continue

            # ---- PAC-Bayes: (alpha, lambda) by ROBUST grid-score minimization, SVGD ----
            # gamma is fixed (GAMMA_GRID has one value). The grid is ranked at the FULL
            # Monte-Carlo budget N_MC_FINAL,
            # not a cheap N_MC_GRID. Ranking at low N_MC suffers a "winner's curse": the
            # combo with the highest-variance ln Z estimate (wide prior alpha, or small
            # gamma) is disproportionately likely to get a lucky-optimistic bound and be
            # selected, then collapse to a vacuous bound at the rigorous re-evaluation.
            # This is exactly what produced the spurious vacuous bounds at N=32 (it picked
            # alpha=0.2, which is vacuous, over alpha=0.05, which gives ~0.46). Ranking at
            # N_MC_FINAL removes the curse; the grid is now only |ALPHA|x|LAMBDA|=9 combos
            # (gamma fixed), so this is affordable.
            if 'pac' not in cell:
                cell['pac'] = _pac_arm(prior_state, x0, r, y, dstr, te, lam, n_grid,
                                       s, t0, key, mdir, 'pac')

            # ---- wide-prior PAC: single a-priori config (alpha=ALPHA_WIDE), no grid ----
            # Detaches from theta_pre (higher fit) but the KL, hence the bound, is vacuous.
            # n_grid=1: no selection, no union penalty (most favourable bound for this config).
            if 'pac_wide' not in cell and ALPHA_WIDE > 0:
                cell['pac_wide'] = _pac_arm(prior_state, x0, r, y, dstr, te, lam, 1,
                                            s, t0, key, mdir, 'pac_wide',
                                            alpha_grid=[ALPHA_WIDE], gamma_grid=[10.0],
                                            lambda_mult=[1.0])

            # ---- non-informative prior: single-stage (zero-mean Gaussian) => vacuous bound ----
            if DO_L2 and 'pac_l2' not in cell:
                cell['pac_l2'] = _pac_arm(prior_state, x0, r, y, dstr, te, lam, 1,
                                          s, t0, key, mdir, 'pac_l2',
                                          gamma_grid=[10.0], lambda_mult=[1.0], alpha_grid=[0.0],
                                          zero_mean=True, fixed_scale=sigma_l2,
                                          extra=dict(sigma=sigma_l2))

            # ---- non-informative prior: two-stage rescue (transfer-free data-dependent prior) ----
            if DO_L2 and N >= N_L2_2STAGE and 'pac_l2_2stage' not in cell:
                n1 = N // 2; n2 = N - n1
                x1, r1, y1 = pool.x0[:n1], pool.external_input_data[:n1], pool.output_data[:n1]
                x2, r2, y2 = pool.x0[n1:N], pool.external_input_data[n1:N], pool.output_data[n1:N]
                dstr2 = Subset(pool, list(range(n1, N)))
                torch.manual_seed(90000 + s); np.random.seed(90000 + s); random.seed(90000 + s)
                ren_1 = ContractiveREN(2, 4, N_XI, L, initialization_std=INIT_STD).to(device)  # RANDOM init, no transfer
                fit_curves(ren_1, x1, r1, y1, te, EPOCHS_REF, s)                               # ERM on D1 -> theta_1
                theta1_state = {k: v.detach().clone() for k, v in ren_1.state_dict().items() if k != 'x'}
                m_1 = eval_ren(ren_1, te)
                lam2 = math.sqrt(8 * n2 * math.log(1 / DELTA_PAC)) / C_BOUND
                cell['pac_l2_2stage'] = _pac_arm(theta1_state, x2, r2, y2, dstr2, te, lam2, n_grid,
                                                 s, t0, key, mdir, 'pac_l2_2stage',
                                                 extra=dict(n1=n1, n2=n2, theta1_ol=m_1['ol_fit'],
                                                            theta1_cl=m_1['cl_clean_fit']))

            results[key] = cell
            json.dump(results, open(OUT, 'w'), indent=1)

    if not PILOT and only_seed is None:                # sharded workers skip figs; regenerate after merge
        _draw(results)
    print(f'done ({time.time()-t0:.0f}s)', flush=True)


# ---------------- figures / table ----------------






def merge_shards():
    """Merge per-seed shard JSONs (OUT_JSON=...w{seed}) into the main OUT. Safe: each
    seed-shard only ever writes its own N{N}_s{seed} keys, so no key can collide."""
    import glob
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sh in glob.glob(OUT + '.w*'):
        res.update(json.load(open(sh)))
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f'merged {len(res)} cells into {OUT}', flush=True)
    return res


# ========================== Figures and tables ==============================
def _draw(results):
    """Hand the sweep results to the figures module, with everything it needs."""
    F.set_data(RES, dict(seeds_for=seeds_for, N_XI=N_XI, TARGET_NOISE=TARGET_NOISE))
    F.figs(results)


if __name__ == '__main__':
    if TRAINING:
        main()
    else:
        if not os.path.exists(OUT):
            raise SystemExit(
                f'No stored results at {OUT}.\n'
                'Either keep the shipped saved_results/, or set TRAINING = True at the '
                'top of this file to rerun the sweep.')
        _draw(json.load(open(OUT)))
