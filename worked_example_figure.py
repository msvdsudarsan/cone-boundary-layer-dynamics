# Code for the manuscript "Interfacial Thermal Resistance and Volumetric Heat Capacity Bound the Wall Heat Flux of an Aqueous Ternary Nanoparticle Dispersion over a Stretching Cone"
# submitted to Thermophysics and Aeromechanics.
# Repository: https://github.com/msvdsudarsan/cone-boundary-layer-dynamics
# Archived release (Zenodo): https://doi.org/10.5281/zenodo.24753327
"""Figure for the dimensional worked example: (a) temperature excess profile of the
main case (3 vol%, l_K=12 nm, c=1 s^-1, lambda=1, S=1); (b) wall heat flux against
total loading at the same dimensional inputs, with the suction-exact and lower-bound fluxes."""
import numpy as np, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import worked_example as we
prof = np.loadtxt('verification_output/worked_example_profile.csv', delimiter=',', skiprows=1)
phis = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
rows = []
for p in phis:
    d, _, _ = we.report(we.dims(p, c=1.0, S=1.0, B0=1.0, N1=0.0, lK=12e-9), f"sweep phi={p}")
    rows.append(d)
with open('verification_output/worked_example_loading_sweep.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9})
fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.7))
y_mm = prof[:, 0]/np.sqrt(8/we.nu)*1e3
ax[0].plot(y_mm, prof[:, 4]*we.DT, 'k-', lw=1.2, label='$T-T_\\infty$')
ax[0].plot(y_mm, prof[:, 2]/prof[0, 2]*we.DT, 'k--', lw=1.0, label='$20\\,u/u_{\\mathrm{wall}}$')
ax[0].set_xlim(0, 2.5); ax[0].set_xlabel('$y$ (mm)'); ax[0].set_ylabel('K'); ax[0].legend(frameon=False, loc='center right')
ax[0].text(0.02, 0.92, '(a)', transform=ax[0].transAxes)
tot = [3*r['phi_total']/3*100 for r in rows]
ax[1].plot(tot, [r['qw']/1e3 for r in rows], 'ko-', ms=3, lw=1.0, label='$q_w$, full problem')
ax[1].plot(tot, [r['q_suction_exact']/1e3 for r in rows], 'ks--', ms=3, lw=0.8, mfc='w', label='suction layer ($\\lambda=0$, exact)')
ax[1].plot(tot, [r['q_low']/1e3 for r in rows], 'k^:', ms=3, lw=0.8, mfc='w', label='lower bound (Theorem 4)')
ax[1].set_xlabel('total loading (vol%)'); ax[1].set_ylabel('$q_w$ (kW m$^{-2}$)'); ax[1].set_ylim(20, 92); ax[1].legend(frameon=False, fontsize=7, loc='center right', bbox_to_anchor=(1.0,0.62))
ax[1].text(0.02, 0.92, '(b)', transform=ax[1].transAxes)
fig.tight_layout(); fig.savefig('figures/fig9_worked_example.pdf'); fig.savefig('figures/fig9_worked_example.png', dpi=600)
for r in rows: print(r['phi_total'], r['A4'], r['A5'], r['Nu'], r['qw'], r['q_suction_exact'], r['q_low'], r['Qmin'])
