"""Figures of Experiment 3 (Section 6.4): candles, channel trajectories, field paths.

This module only draws. It owns the presentation choices --- which arms appear, their
display names, colours and line styles --- and receives the evaluated results and the
output directory from simulations/exp3_context_aware_ici.py, so changing how a figure
looks never touches how a number is produced.
"""
import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = None          # output directory, set by set_output() before drawing
H = 50              # test horizon, used for the time axis


def set_output(res_dir, horizon=None):
    """Point the figures at an output folder (and, optionally, a different horizon)."""
    global RES, H
    RES = res_dir
    if horizon is not None:
        H = horizon


ARMS = [('SSM no-ctx', 'ssm', False), ('SSM input', 'input', True),
        ('SSM gate', 'gate', True)]      # baseline + the two gain-safe context modes kept

FIG_ARMS = [a for a in ARMS if a[0] != 'SSM input']

DISP = {'SSM no-ctx': 'SSM no-ctx', 'SSM input': 'SSM input', 'SSM gate': 'SSM context',
        'SSM mixer': 'SSM mixer', 'SSM select': 'SSM select'}

C = {'true': '#000000', 'SSM no-ctx': '#E69F00', 'SSM input': '#56B4E9',
     'SSM gate': '#009E73', 'SSM mixer': '#CC79A7', 'SSM select': '#D55E00'}

LS = {'SSM no-ctx': '--', 'SSM input': ':', 'SSM gate': '-', 'SSM mixer': '-.',
      'SSM select': (0, (5, 1))}

STRONG_THR  = 2.5    # drag-scale above this = 'strong friction' (shaded)

FIELD_ARM = 'SSM gate'   # arm traced by fig_field_tests; override before calling

N_SHOW_PATH = 5      # trajectories shown per field-path panel

def field_grid(env, ext=16, n=160):
    xs = np.linspace(-ext, ext, n); X, Y = np.meshgrid(xs, xs); F = np.ones_like(X)
    for (cx, cy), w, s in zip(env['centers'].numpy(), env['weights'].numpy(), env['sigmas'].numpy()):
        F += w * np.exp(-0.5 * ((X - cx) ** 2 + (Y - cy) ** 2) / s ** 2)
    return X, Y, F

def _env_of(snap, which):
    return snap[which]['envs'][snap[which]['env_of_traj'][0]]

def _field_vmax(snap, whichs=('same', 'new')):
    """Shared colour-scale max over the fields shown (so one colorbar is valid)."""
    vmax = 1.0
    for which in whichs:
        vmax = max(vmax, float(field_grid(_env_of(snap, which))[2].max()))
    return vmax

def pick_trajs(snap, which, n=5):
    """indices of the n (first-env) trajectories with the largest context variation."""
    ctx = snap[which]['ctx_OL']
    eot = snap[which]['env_of_traj']
    idxs = [i for i, e in enumerate(eot) if e == eot[0]]
    idxs.sort(key=lambda i: float(ctx[i].std()), reverse=True)
    return idxs[:n]

def _square_window(snap, which, margin=0.18, cap=16.0):
    """Tight SQUARE (px, py) window around the shown trajectories (both OL and CL),
    so paths fill the panel instead of floating in the full +-16 field frame."""
    tis = pick_trajs(snap, which, n=N_SHOW_PATH)
    pts = np.concatenate([snap[which]['y_OL'][tis][:, :, :2].reshape(-1, 2).cpu().numpy(),
                          snap[which]['y'][tis][:, :, :2].reshape(-1, 2).cpu().numpy()], 0)
    xmin, ymin = pts.min(0); xmax, ymax = pts.max(0)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = min(cap, max(xmax - xmin, ymax - ymin) / 2 * (1 + margin))
    return cx, cy, half

def _runs_true(mask):
    """contiguous (start, end) index runs where a boolean mask is True."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    return runs

def pick_dynamic(snap, which):
    """first-env trajectory that crosses the most friction (max drag-scale excursion)."""
    ctx = snap[which]['ctx_OL'][:, :, 0]
    ctx = ctx.cpu().numpy() if torch.is_tensor(ctx) else np.asarray(ctx)
    eot = snap[which]['env_of_traj']
    idxs = [i for i, e in enumerate(eot) if e == eot[0]]
    return max(idxs, key=lambda i: float(ctx[i].max() - ctx[i].min()))


def pick_twoband(snap, which, loop):
    """Trajectory that most clearly crosses TWO separated strong-friction zones
    (two shaded time-bands with a low-friction valley between them), like the
    two-zones-with-a-white-gap panels of fig_family_traj. Scored by the width of
    the narrower band, the size of the white gap, and how deep the valley dips
    below threshold. Falls back to the max-excursion trajectory if none qualifies."""
    ck = 'ctx_OL' if loop == 'OL' else 'ctx_CL'
    ctx = snap[which][ck][:, :, 0]
    ctx = ctx.cpu().numpy() if torch.is_tensor(ctx) else np.asarray(ctx)
    best, bi = -1.0, None
    for i in range(ctx.shape[0]):
        r = _runs_true(ctx[i] > STRONG_THR)
        if len(r) < 2:
            continue
        (a0, a1), (b0, b1) = sorted(sorted(r, key=lambda ab: ab[1] - ab[0], reverse=True)[:2])
        gap = b0 - a1 - 1                                   # white steps between the two bands
        if gap < 2:                                         # need a visible white valley
            continue
        valley = float(ctx[i, a1 + 1:b0].min())
        score = min(a1 - a0 + 1, b1 - b0 + 1) + 0.5 * gap + 2.0 * max(0.0, STRONG_THR - valley)
        if score > best:
            best, bi = score, i
    return bi if bi is not None else pick_dynamic(snap, which)

def fig_ol_candles(all_metrics, save=True):
    """Unified candle figure: open-loop per-trajectory FIT only. Columns = Case A |
    Case B; rows = seen fields (top) | unseen fields (bottom); 3 arms per panel,
    all seeds pooled, Tukey whiskers, diamond = mean."""
    arms = [a[0] for a in FIG_ARMS]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2), sharex=True, sharey=True)
    col_titles = {'A': 'Case A (single training field)', 'B': 'Case B (family training)'}
    row_ylab = {'same': 'OL FIT on seen fields [%]', 'new': 'OL FIT on unseen fields [%]'}
    for ci, case in enumerate(['A', 'B']):
        for ri, cond in enumerate(['same', 'new']):
            ax = axes[ri][ci]
            data, cols = [], []
            for lab in arms:
                v = np.concatenate([np.array(r['ol_fit']) for r in all_metrics[case][lab][cond]])
                data.append(v[np.isfinite(v)]); cols.append(C[lab])
            bp = ax.boxplot(data, positions=range(len(arms)), widths=0.62, patch_artist=True,
                            whis=1.5, showmeans=True,
                            meanprops=dict(marker='D', mfc='k', mec='k', ms=3.5),
                            flierprops=dict(marker='.', ms=3, alpha=0.35))
            for patch, col, fl in zip(bp['boxes'], cols, bp['fliers']):
                patch.set(facecolor=col, alpha=0.75, edgecolor=col)
                fl.set(markerfacecolor=col, markeredgecolor=col)
            for med in bp['medians']:
                med.set(color='k', lw=1.3)
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels([DISP.get(a, a) for a in arms], rotation=12, ha='right')
            if ri == 0:
                ax.set_title(col_titles[case])
            if ci == 0:
                ax.set_ylabel(row_ylab[cond])
            ax.set_ylim(-40, 105)
            ax.grid(True, axis='y')
    fig.tight_layout()
    if save:
        fig.savefig(os.path.join(RES, 'fig_ol_candles.pdf'), bbox_inches='tight')
    plt.close(fig)

def fig_channels(snap, case, loop, chs=(0, 1, 2, 3), save=True):
    """One dynamic trajectory (max friction crossing) per env, with strong-friction
    shading, in the style of fig_family_traj. Rows = the channels in `chs`
    (0=px, 1=py, 2=vx, 3=vy); cols = same/new env."""
    plot_arms = [a[0] for a in FIG_ARMS]
    comps = ['$p_x$', '$p_y$', '$v_x$', '$v_y$']
    fig, axes = plt.subplots(len(chs), 2, figsize=(9.0, 2.2 * len(chs) + 0.6),
                             sharex=True, squeeze=False)
    col_titles = {'same': ('same field, new traj.' if case == 'A' else 'seen field, new traj.'),
                  'new': 'unseen field'}
    tt = np.arange(H)
    for cc, which in enumerate(['same', 'new']):
        ti = pick_twoband(snap, which, loop)
        truth = (snap[which]['y_OL'] if loop == 'OL' else snap[which]['y']).cpu().numpy()
        ctx = (snap[which]['ctx_OL'] if loop == 'OL' else snap[which]['ctx_CL'])[ti, :, 0]
        ctx = ctx.cpu().numpy() if torch.is_tensor(ctx) else np.asarray(ctx)
        strong = ctx > STRONG_THR
        for ri, ch in enumerate(chs):
            ax = axes[ri][cc]
            ax.fill_between(tt, 0, 1, where=strong, transform=ax.get_xaxis_transform(),
                            color='#B39CD0', alpha=0.35, lw=0,
                            label='strong-friction region' if (ri == 0 and cc == 0) else None)
            ax.plot(tt, truth[ti, :, ch], '-', color='k', lw=2.0,
                    label='true' if (ri == 0 and cc == 0) else None, zorder=5)
            for lab in plot_arms:
                yp = snap['preds'][lab][which]['yOL' if loop == 'OL' else 'yCL'].numpy()
                ax.plot(tt, yp[ti, :, ch], ls=LS[lab], color=C[lab], lw=1.5,
                        label=DISP.get(lab, lab) if (ri == 0 and cc == 0) else None, zorder=4)
            if cc == 0:
                ax.set_ylabel(comps[ch])
            if ri == 0:
                ax.set_title(col_titles[which])
            if ri == len(chs) - 1:
                ax.set_xlabel('time')
            ax.grid(True, axis='y')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center',
               bbox_to_anchor=(0.0, 0.05, 1.0, 0.0), mode='expand', ncol=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if save:
        fig.savefig(os.path.join(RES, f'fig_channels_case{case}_{loop}.pdf'), bbox_inches='tight')
    plt.close(fig)

def fig_field_tests(snap=None, save=True):
    """Case B: TRUE open-loop test trajectories (black) and the open-loop rollouts of
    the best contextual arm (SSM gate) on a seen field (left) and an unseen field
    (right); field shading in the background. Offline-predictor rollouts, i.e. the
    same predictions behind the reported metrics."""
    if snap is None:
        snap = torch.load(os.path.join(RES, 'snapshot_ab_B.pt'), weights_only=False)
    lab = FIELD_ARM        # which contextual arm to trace (see FIELD_ARM below)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    vmax = _field_vmax(snap)
    win = {which: _square_window(snap, which) for which in ['same', 'new']}
    for cc, (which, ttl) in enumerate([('same', 'seen field'), ('new', 'unseen field')]):
        ax = axes[cc]
        env = _env_of(snap, which)
        X, Y, F = field_grid(env)
        im = ax.pcolormesh(X, Y, F, cmap='Purples', shading='gouraud', alpha=0.55,
                           rasterized=True, vmin=1.0, vmax=vmax)
        tis = pick_trajs(snap, which, n=N_SHOW_PATH)
        truth = snap[which]['y_OL'].cpu().numpy()
        yp = snap['preds'][lab][which]['yOL'].numpy()
        for j, ti in enumerate(tis):
            ax.plot(truth[ti, :, 0], truth[ti, :, 1], '-', color='k', lw=2.2, alpha=0.8,
                    label='true' if (cc == 0 and j == 0) else None, zorder=4)
            ax.plot(yp[ti, :, 0], yp[ti, :, 1], '--', color=C[lab], lw=1.5, alpha=1.0,
                    label=DISP.get(lab, lab) if (cc == 0 and j == 0) else None, zorder=5)
        ax.set_title(ttl)
        ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$')
        cx, cy, half = win[which]
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
        ax.set_aspect('equal')
    fig.subplots_adjust(right=0.86, bottom=0.17)
    cax = fig.add_axes([0.88, 0.24, 0.02, 0.52])
    fig.colorbar(im, cax=cax, label='drag scale $s_e(p)$')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.46, 0.0), ncol=2)
    if save:
        fig.savefig(os.path.join(RES, 'fig_field_tests.pdf'), bbox_inches='tight')
    plt.close(fig)
