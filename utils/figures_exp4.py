"""Figures 10 and 11 of Experiment 4 (Section 6.5), and the run summary table.

This module only draws; it receives the sweep results and the output directory from
simulations/exp4_pac_bayes.py.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = None
seeds_for = None            # callback into the experiment (seed list per sample size)
N_XI = TARGET_NOISE = C_BOUND = DELTA_PAC = DELTA_MC = GAMMA_GRID = None


def set_data(res_dir, cfg):
    global RES
    RES = res_dir
    for k, v in cfg.items():
        globals()[k] = v


def figs(results):
    keys = [k for k in results if k.startswith('N')]
    Ns = sorted({results[k]['N'] for k in keys})

    def seed0_key(N):
        for s in seeds_for(N):
            if f'N{N}_s{s}' in results:
                return f'N{N}_s{s}'
        return None

    # gap bars: ONE seed per N, train (dark) vs test (light) MSE for ERM and PAC.
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    W = 0.38
    for j, N in enumerate(Ns):
        k0 = seed0_key(N)
        if k0 is None or 'pac' not in results[k0] or 'erm_scratch' not in results[k0]:
            continue
        cell = results[k0]
        for kk, (arm, col) in enumerate([('erm_scratch', '#D55E00'), ('pac', '#0072B2')]):
            a = cell[arm]
            xp = j - W / 2 + kk * W
            ax.bar(xp, a['test_mse'], W * 0.9, color=col, alpha=0.4,
                   label=('ERM test' if arm == 'erm_scratch' else 'PAC-Bayes test') if j == 0 else None)
            ax.bar(xp, a['train_mse'], W * 0.9, color=col,
                   label=('ERM train' if arm == 'erm_scratch' else 'PAC-Bayes train') if j == 0 else None)
    ax.axhline(TARGET_NOISE ** 2, color='k', ls=':', lw=1.3, label='noise floor $\\sigma_v^2$')
    ax.set_yscale('log'); ax.set_ylim(0.004, 60)      # headroom for the legend
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([str(N) for N in Ns])
    ax.set_xlabel('$N$'); ax.set_ylabel('MSE (log scale)')
    ax.legend(ncol=2, loc='upper right'); ax.grid(True, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'fig4_gap.pdf'))   # no tight crop: box == figsize
    plt.close(fig)

    # fix (6): OL FIT / CL-clean FIT vs N, one figure, all arms, particle range shaded for PAC.
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    # paper legend order: prior, the two ERM arms, then the three PAC-Bayes arms
    arms = [('prior_mean', 'prior only', '#999999', ':'),
            ('erm_scratch', 'ERM scratch', '#D55E00', '-'),
            ('erm_finetune', 'ERM fine-tuned', '#E69F00', '--'),
            ('pac_l2_2stage', 'PAC-Bayes (data-split prior)', '#009E73', '--'),
            ('pac', 'PAC-Bayes (transfer prior)', '#0072B2', '-'),
            ('pac_wide', 'PAC-Bayes (transfer prior, \u03b1 large)', '#CC79A7', '-.')]
    pacarms = ('pac', 'pac_wide', 'pac_l2_2stage')
    for ax, fld, ttl in [(axes[0], 'ol_fit', 'OL FIT [%]'),
                        (axes[1], 'cl_clean_fit', 'CL FIT [%]')]:
        for arm, lab, col, ls in arms:
            xs_, ms_, los, his = [], [], [], []
            for N in Ns:
                vals = []
                lo = hi = np.nan
                for s in seeds_for(N):
                    k = f'N{N}_s{s}'
                    if k not in results:                       # robust to arms defined only at some N
                        continue
                    cell = results[k]
                    if arm == 'prior_mean':
                        if 'prior_mean' in cell and fld in cell['prior_mean']:
                            vals.append(cell['prior_mean'][fld])
                    elif arm in pacarms:
                        if arm not in cell or f'{fld}_mean' not in cell[arm]:
                            continue                           # e.g. transfer bound-only cells at large N
                        vals.append(cell[arm][f'{fld}_mean'])
                        rng = cell[arm].get(f'{fld}_range')
                        if rng:
                            lo = np.nanmin([lo, rng[0]]) if not np.isnan(lo) else rng[0]
                            hi = np.nanmax([hi, rng[1]]) if not np.isnan(hi) else rng[1]
                    else:
                        if arm in cell and 'test' in cell[arm] and fld in cell[arm]['test']:
                            vals.append(cell[arm]['test'][fld])
                if not vals:
                    continue
                xs_.append(N); ms_.append(np.mean(vals)); los.append(lo); his.append(hi)
            if not xs_:
                continue
            ax.plot(xs_, ms_, ls, marker='o', ms=3.5, color=col, label=lab if ax is axes[0] else None)
            if arm in pacarms:
                ax.fill_between(xs_, los, his, color=col, alpha=0.15, lw=0)
        ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel('$N$'); ax.set_ylabel(ttl)
        ax.grid(True, axis='y')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(0.0, 0.06, 1.0, 0.0), mode='expand', ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(RES, 'fig4_ol_cl_fit.pdf'), bbox_inches='tight')
    plt.close(fig)

    # bound vs N: the certificate story (observation (c)) -- transfer prior single-stage
    # (non-vacuous from small N), L2 prior single-stage (vacuous everywhere), L2 prior
    # two-stage (rescued from N>=8). Two routes to a non-vacuous certificate.
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    CAP = 2.0
    ax.axhspan(1.0, CAP + 0.15, color='#D55E00', alpha=0.06, lw=0)
    Nsb = list(Ns)                                          # all N; see the gap rule below
    for arm, lab, col, mk, ls in [('pac', 'Transfer prior', '#0072B2', 'o', '-'),
                                  ('pac_l2_2stage', 'Data-split prior', '#56B4E9', '^', '--')]:
        xs_, bs_ = [], []
        for N in Nsb:
            vals = [results[f'N{N}_s{s}'][arm]['bound']
                    for s in seeds_for(N)
                    if f'N{N}_s{s}' in results and arm in results[f'N{N}_s{s}']
                    and results[f'N{N}_s{s}'][arm].get('bound') is not None]
            if not vals:
                continue                                    # arm not run at this N
            fin = [v for v in vals if np.isfinite(v)]
            # A non-finite bound means the Monte-Carlo lower bound on ln Z is not
            # resolvable, i.e. the certificate is UNKNOWN, not merely vacuous: cap the
            # seeds that are finite, and leave a gap when no seed is estimable (this is
            # what truncates the transfer curve beyond N = 32).
            xs_.append(N)
            bs_.append(float(np.mean([min(v, CAP) for v in fin])) if fin else np.nan)
        if xs_:
            ax.plot(xs_, bs_, ls, marker=mk, ms=6, color=col, label=lab)
    ax.axhline(1.0, color='k', ls=':', lw=1.3, label='vacuous threshold (C = 1)')
    ax.text(Nsb[0], 1.03, 'vacuous', ha='left', va='bottom', fontsize=7.5, color='#D55E00')
    ax.set_xscale('log'); ax.set_xticks(Nsb); ax.set_xticklabels([str(n) for n in Nsb])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(0, CAP + 0.15)
    ax.set_xlabel('$N$')
    ax.set_ylabel('PAC-Bayes bound')
    ax.legend(loc='upper right'); ax.grid(True, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'fig4_bound_vs_n.pdf'))   # no tight crop: box == figsize
    plt.close(fig)

    print(make_table(results, Ns), flush=True)

def make_table(results, Ns=None, save=True):
    if Ns is None:
        Ns = sorted({results[k]['N'] for k in results if k.startswith('N')})
    lines = [f'Exp4 overfit vs PAC-Bayes, SVGD (NXI=L={N_XI}, sv={TARGET_NOISE}, '
             f'floor={TARGET_NOISE**2:.2f}). Capacity note: this REN is LARGER '
             f'than the paper\'s standard 8-layer/744-param REN (deliberately, to make '
             f'overfitting possible).', '',
             'train/test = raw MSE of the CERTIFIED quantity S(r) vs. noisy y (Theorem 2\'s '
             'own object); gap = test - train.',
             'OL FIT / CL-clean FIT = DEPLOYMENT diagnostics (free-run vs. the noise-free '
             'plant / clean closed loop) -- NOT the certified quantity; PAC values '
             'are mean [min, max] over the 8 SVGD particles.',
             'bound = Theorem-2/Eq.23 bound on the bounded loss (certified, incl. Hoeffding '
             'MC correction); t80/t50 = VALID Markov tail statements '
             'P(mse > t_p) <= p at p=0.8/0.5, t_p = gamma*atanh(bound/p) (replaces the '
             'the optimistic gamma*atanh(bound) transform; t_p is finite only when '
             'bound < p, so t80 fires from N>=8 and t50 only where bound<0.5). '
             'gamma is fixed at 10.', '']
    tex = [r'% Auto-generated by simulations/exp4_pac_bayes.py',
           r'\begin{table*}[t]\centering',
           r'\caption{Scarce-data re-identification of a drag-shifted plant ($b{:}1\to1.6$), '
           r'SVGD-based PAC-Bayes (Sec.~5.3). Certified quantity: MSE of $S(r)$ vs.\ noisy $y$ '
           r'(train/test, gap); deployment diagnostics (not certified): OL FIT and CL-clean '
           r'FIT, mean [min,max] over the 8 SVGD particles for PAC-Bayes. Certificate: bound '
           r'on the bounded loss (Eq.~23, Hoeffding-corrected) and the valid tail statements '
           r'$t_{80},t_{50}$ with $P(\mathrm{mse}>t_p)\le p$, $p\in\{0.8,0.5\}$ '
           r'($t_p=\gamma\,\mathrm{arctanh}(\mathrm{bound}/p)$, finite only when '
           r'$\mathrm{bound}<p$).}',
           r'\label{tab:pac_overfit}\small\setlength{\tabcolsep}{4pt}',
           r'\begin{tabular}{llccccc}', r'\toprule',
           r'$N$ & method & train MSE & test MSE & gap & OL/CL-clean FIT [\%] & bound~/~$t_{80}$/$t_{50}$\\',
           r'\midrule']
    for N in Ns:
        seeds_here = seeds_for(N)
        avail = [s for s in seeds_here if f'N{N}_s{s}' in results and 'pac' in results[f'N{N}_s{s}']
                 and 'erm_scratch' in results[f'N{N}_s{s}']]
        if not avail:
            continue
        pm_ol = np.mean([results[f'N{N}_s{s}']['prior_mean']['ol_fit'] for s in avail])
        pm_cl = np.mean([results[f'N{N}_s{s}']['prior_mean']['cl_clean_fit'] for s in avail])
        lines.append(f'N={N:<3d} {"prior only":14s} train  ---     test  ---     gap  ---     '
                     f'OL {pm_ol:5.1f} / CL {pm_cl:5.1f}     bound --- / --- / ---')
        tex.append(f'{N} & prior only & --- & --- & --- & ${pm_ol:.1f}$ / ${pm_cl:.1f}$ & ---\\\\')
        for arm, nm in [('erm_scratch', 'ERM scratch'), ('erm_finetune', 'ERM fine-tune')]:
            tr = np.mean([results[f'N{N}_s{s}'][arm]['train_mse'] for s in avail])
            te_ = np.mean([results[f'N{N}_s{s}'][arm]['test_mse'] for s in avail])
            gap = np.mean([results[f'N{N}_s{s}'][arm]['gap'] for s in avail])
            ol = np.mean([results[f'N{N}_s{s}'][arm]['test']['ol_fit'] for s in avail])
            cl = np.mean([results[f'N{N}_s{s}'][arm]['test']['cl_clean_fit'] for s in avail])
            lines.append(f'N={N:<3d} {nm:14s} train {tr:.3f}  test {te_:.3f}  gap {gap:6.3f}  '
                         f'OL {ol:5.1f} / CL {cl:5.1f}     bound --- / --- / ---')
            tex.append(f'{N} & {nm} & ${tr:.3f}$ & ${te_:.3f}$ & ${gap:.3f}$ & '
                       f'${ol:.1f}$ / ${cl:.1f}$ & ---\\\\')
        for arm, nm in [('pac', 'PAC-Bayes (a small)'), ('pac_wide', 'PAC-Bayes (a large)'),
                        ('pac_l2', 'PAC (L2 prior, 1-stage)'), ('pac_l2_2stage', 'PAC (L2, 2-stage)')]:
            av = [s for s in avail if arm in results[f'N{N}_s{s}']]
            if not av:
                continue
            g = lambda f: [results[f'N{N}_s{s}'][arm] for s in av]
            tr = np.mean([c['train_mse'] for c in g(0)])
            te_ = np.mean([c['test_mse'] for c in g(0)])
            gap = np.mean([c['gap'] for c in g(0)])
            ol_m = np.mean([c['ol_fit_mean'] for c in g(0)])
            ol_lo = np.min([c['ol_fit_range'][0] for c in g(0)])
            ol_hi = np.max([c['ol_fit_range'][1] for c in g(0)])
            cl_m = np.mean([c['cl_clean_fit_mean'] for c in g(0)])
            cl_lo = np.min([c['cl_clean_fit_range'][0] for c in g(0)])
            cl_hi = np.max([c['cl_clean_fit_range'][1] for c in g(0)])
            bnd = np.mean([c['bound'] for c in g(0)])
            def _tavg(fld, _av=av, _arm=arm):
                v = [results[f'N{N}_s{s}'][_arm].get(fld, float('inf')) for s in _av]
                return 'inf' if any(not np.isfinite(x) for x in v) else f'{np.mean(v):.2f}'
            t80s, t50s = _tavg('cert_t80'), _tavg('cert_t50')
            lines.append(f'N={N:<3d} {nm:20s} train {tr:.3f}  test {te_:.3f}  gap {gap:6.3f}  '
                         f'OL {ol_m:5.1f}[{ol_lo:.0f},{ol_hi:.0f}] / CL {cl_m:5.1f}[{cl_lo:.0f},{cl_hi:.0f}]'
                         f'  bound {bnd:.3f} / t80 {t80s} / t50 {t50s}')
            tex.append(f'{N} & {nm} & ${tr:.3f}$ & ${te_:.3f}$ & ${gap:.3f}$ & '
                       f'${ol_m:.1f}\\,[{ol_lo:.0f},{ol_hi:.0f}]$ / ${cl_m:.1f}\\,[{cl_lo:.0f},{cl_hi:.0f}]$ & '
                       f'${bnd:.3f}$ / ${t80s}$ / ${t50s}$\\\\')
        lines.append('')
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    t = '\n'.join(lines)
    if save:
        open(os.path.join(RES, 'table_overfit.md'), 'w').write(t + '\n')
        open(os.path.join(RES, 'table_overfit.tex'), 'w').write('\n'.join(tex) + '\n')
    return t