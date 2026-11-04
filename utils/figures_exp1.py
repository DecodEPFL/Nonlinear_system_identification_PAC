"""Table 2 and Figure 4 of Experiment 1 (Section 6.2).

This module only draws. It owns the presentation choices --- colours and legend labels ---
and receives the evaluated results plus the output directory from
simulations/exp1_unstable_scalar.py.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = None          # output directory, set by set_output() before drawing


def set_output(res_dir):
    global RES
    RES = res_dir


PAPER_STYLE = {'axes.spines.top': True, 'axes.spines.right': True, 'axes.linewidth': 1.6,
               'axes.titleweight': 'bold', 'axes.titlesize': 13, 'axes.labelsize': 12,
               'font.size': 10, 'legend.fontsize': 11, 'xtick.labelsize': 10,
               'ytick.labelsize': 10, 'grid.alpha': 0.0}

COLORS = {'indirect ICI (SSM)': '#0072B2', 'direct ICI (SSM)': '#009E73',
          'CLOE (RNN)': '#56B4E9', 'NOE (RNN)': '#CC79A7'}

LEGEND = {'indirect ICI (SSM)': 'Indirect ICI (SSM)', 'direct ICI (SSM)': 'Direct ICI (SSM)',
          'CLOE (RNN)': 'CLOE (RNN)', 'NOE (RNN)': 'Direct OE (RNN)'}

def table(out, arms, sigmas, sv_table):
    print(f'\n{"strategy":14s} {"OL-id":>8s} {"cert":>5s} ' +
          ' '.join(f'sv={sv:g}'.rjust(7) for sv in sigmas))
    print('-' * 52)
    lat = ['\\begin{tabular}{l c c c}', '\\toprule',
           'Strategy & \\shortstack{Identifiability\\\\of unstable $\\mathbf G$} & '
           '\\shortstack{Certified \\\\CL stability} & '
           '\\shortstack{Runs with unstable\\\\CL trajectories}\\\\', '\\midrule']
    for kind, disp, cert in arms:
        d = out[kind]
        n = len(d['ident'])
        cells = [f'{int(sum(x > 0 for x in d["div"][sv])):2d}/{n}' for sv in sigmas]
        print(f'{disp:14s} {sum(d["ident"]):3d}/{n:<4d} {"YES" if cert else " no":>5s} ' +
              ' '.join(c.rjust(7) for c in cells))
        pct = 100.0 * np.mean(np.array(d['div'][sv_table]) > 0)
        lat.append(f'{disp} & {"\\checkmark" if sum(d["ident"]) > n // 2 else "---"} & '
                   f'{"\\textbf{\\checkmark}" if cert else "---"} & ${pct:g}\\%$\\\\')
    lat += ['\\bottomrule', '\\end{tabular}']
    p = os.path.join(RES, 'table_seed.tex')
    open(p, 'w').write('\n'.join(lat) + '\n')
    print('\n' + '\n'.join(lat))
    print('\nwrote', p)

def figure(out, arms, x0_probe, steps=8):
    """Open-loop free response from x0 = X0_PROBE of the models returned by every training
    run: median over runs, 10-90 percentile band. Only the indirect strategies follow the
    true plant; the direct ones return an inert surrogate."""
    xt, true = x0_probe, [x0_probe]
    for _ in range(steps - 1):
        xt = 3 * xt + np.tanh(xt)
        true.append(xt)
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(7.4, 4.0))
        ax.semilogy(np.abs(true), '-', color='k', lw=2.8, label='True system', zorder=6)
        for kind, _, _ in arms:
            A = np.abs(np.array([t[:steps] for t in out[kind]['traj']], dtype=float))
            A = np.where(np.isfinite(A), A, np.nan)
            ax.semilogy(np.nanmedian(A, 0), '-', color=COLORS[kind], lw=2.2,
                        label=LEGEND[kind], zorder=5)
            ax.fill_between(range(steps), np.nanpercentile(A, 10, 0),
                            np.nanpercentile(A, 90, 0), color=COLORS[kind], alpha=0.16,
                            lw=0, zorder=2)
        ax.set_xlabel('Time'); ax.set_ylabel('Outputs (log scale)')
        ax.set_title('Open-loop'); ax.legend(loc='upper left', framealpha=0.95)
        fig.tight_layout()
        p = os.path.join(RES, 'fig1_ol_bands.pdf')
        fig.savefig(p, bbox_inches='tight')
    print('wrote', p)
