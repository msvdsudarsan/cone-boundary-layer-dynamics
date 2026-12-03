# Code for the manuscript "Interfacial Thermal Resistance and Volumetric Heat Capacity Bound the Wall Heat Flux of an Aqueous Ternary Nanoparticle Dispersion over a Stretching Cone"
# submitted to Thermophysics and Aeromechanics.
# Repository: https://github.com/msvdsudarsan/cone-boundary-layer-dynamics
# Archived release (Zenodo): https://doi.org/10.5281/zenodo.24753327
"""
Generate publication-quality figures (vector PDF + 1000 DPI PNG) for the
cone-boundary-layer manuscript, from the verified Python computations in
cone_dynamics.py. Draws the following figure files (fig7_nusselt_ceiling and fig8_regime_map are drawn by
interface_bounds.py; see README.md for the mapping to manuscript numbering):

  fig1_thermal_eigenloci      fig2_local_phase_portraits
  fig3_spectral_admissibility fig4_loading_robustness
  fig5_continuation_branch    fig6_slip_schematic
  fig7_nusselt_ceiling

Section, table, proposition and figure numbers used in this file and in the saved
logs follow the internal numbering of the code; README.md gives the mapping to the
numbering of the submitted manuscript.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cone_dynamics import (baseline, ratios, solve_state, table3_qcS,
                            table4_branch)

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTDIR, exist_ok=True)

DPI = 1000
plt.rcParams.update({
    "font.size": 9,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def save(fig, name):
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"  wrote {name}.pdf / {name}.png")

P = ratios(baseline())
s15 = solve_state(P, 15, 0.005)
finf = s15['finf']
Qc = P['Pr']*P['A4']**2*finf**2 / (16*P['A5Rd'])

# ---------------------------------------------------------------- Figure 1
Qv = np.linspace(0, 0.30, 800)
re = np.empty_like(Qv); im = np.empty_like(Qv); rp = np.empty_like(Qv)
for i, Q in enumerate(Qv):
    D = (P['Pr']*P['A4']*finf)**2 - 16*P['A5Rd']*P['Pr']*Q
    if D >= 0:
        re[i] = (-P['Pr']*P['A4']*finf - np.sqrt(D)) / (8*P['A5Rd'])
        rp[i] = (-P['Pr']*P['A4']*finf + np.sqrt(D)) / (8*P['A5Rd'])
        im[i] = 0
    else:
        re[i] = -P['Pr']*P['A4']*finf / (8*P['A5Rd'])
        rp[i] = re[i]
        im[i] = np.sqrt(-D) / (8*P['A5Rd'])

fig, axs = plt.subplots(1, 2, figsize=(6.89, 3.0))
ax = axs[0]
ax.plot(re, im, 'o', color='tab:blue', ms=2, markevery=6)
ax.plot(re, -im, 'o', color='tab:blue', ms=2, markevery=6)
ax.plot(rp, im, 'x', color='tab:red', ms=3, markevery=6)
ax.plot(rp, -im, 'x', color='tab:red', ms=3, markevery=6)
ax.plot(-P['Pr']*P['A4']*finf/(8*P['A5Rd']), 0, '*', color='k', ms=12,
        label='collision at $Q=Q_c$')
ax.set_xlabel(r'Re $m_\theta$'); ax.set_ylabel(r'Im $m_\theta$')
ax.text(0.03, 0.94, '(a)', transform=ax.transAxes, fontsize=9, va='top'); ax.legend(fontsize=7, loc='lower left')


ax = axs[1]
ax.plot(Qv, re, ':', color='tab:blue', lw=1.8, label=r'Re $m_\theta^-$')
ax.plot(Qv, rp, color='tab:red', lw=1.3, label=r'Re $m_\theta^+$')
ax.plot(Qv, im, '--', color='0.45', lw=1.1, label=r'Im $m_\theta^+$')
ax.axvline(Qc, ls='-.', color='0.3', lw=0.8)
ax.set_xlabel('Q'); ax.set_ylabel('eigenvalue')
ax.text(0.03, 0.94, '(b)', transform=ax.transAxes, fontsize=9, va='top'); ax.legend(fontsize=7, loc='lower left')

fig.tight_layout()
save(fig, "fig1_thermal_eigenloci")

# ---------------------------------------------------------------- Figure 2
fig, axs = plt.subplots(1, 2, figsize=(6.89, 3.0))
for pane, (Q, ttl) in enumerate([(0.05, r'(a) Q=0.05 $<Q_c$: stable node'),
                                  (0.25, r'(b) Q=0.25 $>Q_c$: stable spiral')]):
    A = np.array([[0, 1], [-P['Pr']*Q/(4*P['A5Rd']), -P['Pr']*P['A4']*finf/(4*P['A5Rd'])]])
    ax = axs[pane]
    for th0 in [0.2, 0.5, 0.8, 1.0]:
        z = np.array([th0, -0.30])
        traj = [z.copy()]
        for _ in range(4000):
            z = z + 0.01*(A @ z)
            traj.append(z.copy())
        traj = np.array(traj)
        ax.plot(traj[:, 0], traj[:, 1], color='tab:red', lw=0.9)
    if pane == 0:
        w, V = np.linalg.eig(A)
        for j in range(2):
            v = V[:, j].real
            v = v / np.max(np.abs(v))
            ax.plot([-0.7*v[0], 1.0*v[0]], [-0.7*v[1], 1.0*v[1]], color='tab:blue', lw=0.8)
    ax.plot(0, 0, 'o', color='k', ms=5)
    ax.axhline(0, ls=':', color='0.3', lw=0.7)
    ax.axvline(0, ls='-.', color='0.3', lw=0.7)
    ax.set_xlabel(r'$\theta$'); ax.set_ylabel(r'$d\theta/d\eta$')
    ax.text(0.03, 0.94, ttl[:3], transform=ax.transAxes, fontsize=9, va='top')
fig.tight_layout()
save(fig, "fig2_local_phase_portraits")

# ---------------------------------------------------------------- Figure 3
t3 = table3_qcS(P)
Sv = np.array([r[0] for r in t3])
fv = np.array([r[1] if r[1] is not None else np.nan for r in t3])
qv = np.array([r[2] if r[2] is not None else np.nan for r in t3])
g = ~np.isnan(qv)

fig, ax = plt.subplots(figsize=(6.79, 4.6))
ax.fill_between(Sv[g], 0, qv[g], facecolor='none', edgecolor='0.55', hatch='///', lw=0)
ax.plot(Sv[g], qv[g], color='tab:red', lw=1.8, label=r'$Q_c(S)$: node$\to$spiral')
ax.plot(1.0, 0.05, 'o', color='tab:blue', ms=7, label='reference state (1.0, 0.05)')
ax.plot(-0.5, 0.10, 'x', color='k', ms=10, mew=2.5, label='original case (-0.5, 0.10)')
ax.axvline(0, ls='-.', color='0.3', lw=0.8)
ax.set_xlabel('suction parameter S'); ax.set_ylabel('heat-source parameter Q')
pass  # no title inside the artwork
ax.legend(fontsize=7, loc='upper left')

fig.tight_layout()
save(fig, "fig3_spectral_admissibility")

# ---------------------------------------------------------------- Figure 4 (loading robustness)
phis = np.linspace(0.02, 0.15, 40)
fvals, qcvals = [], []
for phi in phis:
    Pp = ratios(P, phi, phi, phi)
    s = solve_state(Pp, 15, 0.005)
    fvals.append(s['finf'])
    qcvals.append(Pp['Pr']*Pp['A4']**2*s['finf']**2 / (16*Pp['A5Rd']))
fvals, qcvals = np.array(fvals), np.array(qcvals)

fig, axs = plt.subplots(1, 2, figsize=(6.89, 3.0))
ax = axs[0]
ax.plot(phis, qcvals, color='tab:red', lw=1.6)
ax.plot(0.10, Qc, 'o', color='tab:blue', ms=7, label=f'reference (0.10, {Qc:.6f})')
ax.set_xlabel(r'$\varphi_1=\varphi_2=\varphi_3$'); ax.set_ylabel(r'$Q_c$')
ax.text(0.03, 0.94, '(a)', transform=ax.transAxes, fontsize=9, va='top')
ax.legend(fontsize=7)
ax = axs[1]
ax.plot(phis, fvals, color='tab:blue', lw=1.6)
ax.plot(0.10, finf, 'o', color='tab:red', ms=7)
ax.set_xlabel(r'$\varphi_1=\varphi_2=\varphi_3$'); ax.set_ylabel(r'$f_\infty$')
ax.text(0.03, 0.94, '(b)', transform=ax.transAxes, fontsize=9, va='top')

fig.tight_layout()
save(fig, "fig4_loading_robustness")

# ---------------------------------------------------------------- Figure 5 (continuation branch)
branch, _continuation_diag = table4_branch(P)
# Interpolated crossing f_inf=0 between the last two accepted points, matching the
# manuscript's own treatment (Section 5.2): the raw last computed point already lies
# past the crossing (f_inf<0), so the terminus marker plotted below is this
# interpolated point, not branch[-1] itself.
lam1, fpp1, finf1 = branch[-2]
lam2, fpp2, finf2 = branch[-1]
t_cross = (0.0 - finf1) / (finf2 - finf1)
lam_c = lam1 + t_cross * (lam2 - lam1)
fpp_c = fpp1 + t_cross * (fpp2 - fpp1)
fig, axs = plt.subplots(1, 2, figsize=(6.89, 3.0))
ax = axs[0]
ax.plot(branch[:, 0], branch[:, 1], color='tab:red', lw=1.8, label='branch')
ax.plot(branch[0, 0], branch[0, 1], 'o', color='tab:blue', ms=7, label=r'baseline $\lambda=0.2$')
ax.plot(lam_c, fpp_c, 's', color='k', ms=7,
        label=fr'pre-projection estimate $\lambda\approx{lam_c:.3f}$')
ax.axvline(-0.46252, ls='--', color='tab:green', lw=1.0,
           label=r'projected $\lambda_c=-0.46252\pm0.00002$')
ax.set_xlabel(r'$\lambda$'); ax.set_ylabel(r"$f''(0)$")
ax.text(0.03, 0.06, '(a)', transform=ax.transAxes, fontsize=9, va='bottom')
ax.legend(fontsize=7)
ax = axs[1]
ax.plot(branch[:, 0], branch[:, 2], color='tab:red', lw=1.8)
ax.plot(lam_c, 0.0, 's', color='k', ms=7, zorder=5)
ax.axhline(0, ls=':', color='0.3', lw=0.8)
ax.axvline(-0.46252, ls='--', color='tab:green', lw=1.0)
ax.set_xlabel(r'$\lambda$'); ax.set_ylabel(r'$f_\infty$')
ax.text(0.03, 0.94, '(b)', transform=ax.transAxes, fontsize=9, va='top')

fig.tight_layout()
save(fig, "fig5_continuation_branch")

# ---------------------------------------------------------------- Figure 6 (schematic, no data)
# Qualitative sketch only. Both profiles decrease monotonically from the wall,
# consistent with the positivity/monotonicity theorem of the manuscript.
fig, ax = plt.subplots(figsize=(6.79, 4.4))
eta = np.linspace(0, 6, 600)
th_noslip = 0.72*np.exp(-eta/0.16) + 0.28*np.exp(-eta/1.6)
th0 = 0.80
th_slip = th0*(0.62*np.exp(-eta/0.22) + 0.38*np.exp(-eta/1.6))
ax.axvline(0.6, ls='-.', color='0.5', lw=0.8)  # edge of the inner layer (outline only, no fill)
ax.axhline(1.0, ls=':', color='0.55', lw=0.8)
ax.plot(eta, th_noslip, '--', color='0.35', lw=1.3, label=r'no thermal slip: $\theta(0)=1$')
ax.plot(eta, th_slip, color='tab:blue', lw=1.7,
        label=r"thermal slip: $\theta(0)=1-L_2|\theta'(0)|<1$")
ax.plot([0], [1.0], 'o', color='0.35', ms=3.5)
ax.plot([0], [th0], 'o', color='tab:blue', ms=4)
ax.annotate('wall value depressed\nin proportion to the flux', xy=(0.0, th0),
            xytext=(1.2, 0.86), fontsize=7,
            arrowprops=dict(arrowstyle='->', lw=0.6))
ax.text(0.3, -0.10, 'inner layer', fontsize=7, ha='center')
ax.text(0.62, 0.52, 'thickness:\n' + r'$O(\varepsilon^{1/2})$ without suction' + '\n'
        + r'$O(\varepsilon)$ with suction $S>0$ (this work)', fontsize=7, ha='left')
ax.text(3.6, -0.10, 'outer region', fontsize=7, ha='center')
ax.set_xlabel(r'$\eta$'); ax.set_ylabel(r'$\theta$')
pass  # no title inside the artwork
ax.set_ylim(-0.17, 1.12); ax.set_xlim(-0.05, 6)
ax.set_xticks([]); ax.set_yticks([0, 1])
ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.0, 0.80), frameon=False)
fig.tight_layout()
save(fig, "fig6_slip_schematic")

# fig7_nusselt_ceiling is produced by interface_bounds.py, which adds the
# series-resistance lower bound of the manuscript.
