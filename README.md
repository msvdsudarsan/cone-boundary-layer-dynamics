# cone-boundary-layer-dynamics

Reproducibility code and numerical data for "Interfacial Thermal Resistance and Volumetric Heat Capacity Bound the Wall Heat Flux of an Aqueous Ternary Nanoparticle Dispersion over a Stretching Cone" (Sri Venkata Durga Sudarsan Madhyannapu, K.G.R. Deepthi,
Kankipati Subbarao, A. Kiran Kumar, G. Ravi, Nimmala Gouthami), submitted to Thermophysics and Aeromechanics.

**Repository:** https://github.com/msvdsudarsan/cone-boundary-layer-dynamics  
**Zenodo DOI (this release):** https://doi.org/10.5281/zenodo.24753327

## Additions in release v1.6.0

This release adds the dimensional worked example of Section 5 of the manuscript:

- `worked_example.py` derives every dimensionless group from dimensional inputs (water near 25 C, Delta T = 20 K,
  3 vol% Cu-Al2O3-TiO2, c = 1 s^-1, lambda = 1, |v_w| = 0.675 mm/s, B0 = 1 T, molecular Kapitza lengths 3 and 12 nm,
  R_d = 0, Q = 0), solves the full coupled problem with scipy.integrate.solve_bvp and with cold-start RK4 shooting,
  checks eta_inf/step refinement, the exact lambda = 0 suction benchmark, Q_min, the heat-flux bounds and the
  magnetic-field sensitivity, and writes `verification_output/worked_example_results.csv/.json`,
  `worked_example_profile.csv` and `worked_example_log.txt`;
- `worked_example_figure.py` repeats the example over total loadings 0-30 vol% and draws
  `figures/fig9_worked_example.pdf` (Fig. 3 of the manuscript), writing `worked_example_loading_sweep.csv`.

All figures are drawn without background grids or shading (hatching marks regions), as required for black-and-white print.

Run: `python3 worked_example.py` then `python3 worked_example_figure.py` (NumPy, SciPy, Matplotlib).

**Zenodo DOI for this release (v1.6.0):** https://doi.org/10.5281/zenodo.24753327 (adds the dimensional worked example and the journal-format figures). The previous release, v1.5.0, remains available at https://doi.org/10.5281/zenodo.22834618.

**Zenodo concept DOI (all versions, resolves to the latest):** https://doi.org/10.5281/zenodo.22070673

Release v1.5.0 was the first release after v1.4.0 and accompanied an earlier submission of this work. Compared with v1.4.0 it:

- adds `interface_bounds.py`, which checks the series-resistance bounds on the wall heat
  flux, repeats the dispersion sweeps at fixed interfacial (Kapitza) resistance, calibrates
  the thermal slip parameter against measured Kapitza lengths, verifies the exact
  asymptotic-suction solution used as a solver benchmark, computes the high-Prandtl
  saturation defect against the proved bound, and draws the two interfacial figures;
- extends `dispersion_sensitivity.py` with the dilute 3 vol% state, a thermal-slip-length
  sweep and a check that A3 is insensitive to the particle electrical conductivities;
- extends `additional_verification.py` with the f_inf and Qc sweep at M = 1.5;
- corrects the slip schematic so that both temperature profiles decrease monotonically from
  the wall, with both inner-layer scalings marked, and sets the apparent-Kapitza-length band
  of the regime map to 4-150 um to match the values tabulated in the manuscript;
- regenerates all figures and verification outputs from a single clean run of the six
  scripts, and updates the docstrings and this README to the current manuscript title, with
  a table mapping the internal code numbering to the manuscript numbering.

Two numbers quoted in an earlier draft of the manuscript text (0.4938 and 0.9586 for the
high-Prandtl defect and its bound at Pr = 2000) were wrong; the values produced by this
release are 0.464454 and 0.901602.

This archive contains only the reproducibility code and data. The
manuscript LaTeX source is submitted separately through the journal's
own submission system.

## Contents

```
cone_dynamics.py            hand-rolled RK4 shooting/Newton solver +
                             pseudo-arclength continuation
make_figures.py              regenerates the remaining figures from computed data
residual_diagnostics.py      independent scipy.integrate.solve_bvp
                              collocation cross-check and residual table
interface_bounds.py          series-resistance bounds, fixed-interface sweeps,
                              Kapitza calibration, Figures 1-2
dispersion_sensitivity.py    shape-factor, unequal-loading, mixing-order,
                              dilute-loading, slip-length and sigma checks
worked_example.py            dimensional worked example (Section 5,
                              Tables 6-7): full problem, bounds, checks
worked_example_figure.py     loading sweep and Figure 3
additional_verification.py   verifies the generality dichotomy (Sec. S2.3),
                              the projected far-field condition and resolved
                              lambda_c (Sec. S7.3), the M=0 centre-manifold
                              reduction (Sec. S5.2), and the variational-
                              sensitivity check (Proposition S9)
figures/                     regenerated figure output (PDF + PNG)
verification_output/         saved numerical output backing the paper's
                              tables (continuation_diagnostics.csv,
                              branch_multiplicity_scan.csv,
                              residual_diagnostics.txt,
                              python_output_values.json/.txt,
                              additional_verification_log.txt,
                              additional_verification_values.json)
LICENSE                       MIT
```

**Note on `branch_multiplicity_scan.csv`:** the momentum multiplicity search itself always covers the full 2001-point grid on $a\in[-30,30]$ quoted in Online Resource 1 (Section S7.2). The `bounded_range_lo`/`bounded_range_hi` columns record the narrower sub-interval of that grid on which the RK4 shooting trajectory stays numerically finite rather than overflowing; a sign change (and hence a candidate second root) can only be detected inside that finite sub-interval, which is why it is reported alongside the crossing list.

## Reproducing the numerics

```
python3 cone_dynamics.py             # shooting/continuation solver
python3 residual_diagnostics.py      # independent solve_bvp cross-check
python3 make_figures.py              # regenerates figures/*.pdf and *.png
python3 dispersion_sensitivity.py    # fixed-slip dispersion and loading sweeps
python3 interface_bounds.py          # series-resistance bounds, Figures 1-2
python3 additional_verification.py   # generality, projected BC/lambda_c,
                                      # M=0 centre manifold, variational check
python3 worked_example.py            # dimensional worked example, Tables 6-7
python3 worked_example_figure.py     # loading sweep and Figure 3
```

Requires Python 3 with numpy, scipy and matplotlib. Tested with Python 3.12.3, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.8; no version-specific features are used, so nearby versions should also work.

**Quick verification** (checks the paper's key numerical claims without regenerating figures): run `additional_verification.py` alone (~2 minutes on a single core) -- it independently verifies the generality dichotomy, the projected far-field condition and resolved $\lambda_c=-0.46252\pm0.00002$, the $M=0$ centre-manifold coefficient, and the variational-sensitivity positivity check, printing a pass/fail-style log to `verification_output/additional_verification_log.txt`.

**Full reproduction** (regenerates every figure and diagnostic file from scratch): run all eight scripts in the order listed above. Measured single-core runtimes: `cone_dynamics.py` ~5 minutes (the continuation branch is the slow part), `residual_diagnostics.py` under 1 minute, `make_figures.py` ~4 minutes (re-solves several parameter sweeps to regenerate the remaining main and supplementary figure files; internal file names map to the submitted manuscript numbering in the table below), `dispersion_sensitivity.py` under 2 minutes, `interface_bounds.py` a few minutes, `additional_verification.py` ~2 minutes, `worked_example.py` and `worked_example_figure.py` a few minutes each. Total expected runtime for a full reproduction is roughly twenty minutes on a single core; none of the scripts require a GPU or parallel hardware.

## Citing this archive

[dataset] S.V.D.S. Madhyannapu, K.G.R. Deepthi, K. Subbarao, A. Kiran Kumar,
G. Ravi, N. Gouthami, cone-boundary-layer-dynamics: reproducibility
code and numerical verification data, Zenodo, 2026.
https://doi.org/10.5281/zenodo.24753327

## Companion manuscript

A companion manuscript with an overlapping set of authors, covering the parametric
heat-transfer survey and entropy-generation analysis for the same
physical model, is a separate unpublished manuscript. No numerical results,
tables, or figures in this archive are shared with that manuscript.

## License

MIT. See LICENSE.


## Numbering used in code comments and logs

Table, section and proposition numbers printed by the scripts and stored in
`verification_output/` follow the internal numbering used while the code was
written. They correspond to the submitted manuscript as follows:

| Code / log label | Manuscript (S = Online Resource 1) |
|---|---|
| Table 2 (property ratios) | Table 1 |
| Table 3 (reference-state classification) | Table S3 |
| Table 6 (f_inf and Qc against S) | Table S5 |
| Table 7 (nanoparticle loadings) | Table S12 |
| Table 8 (residual diagnostics) | Table S8 |
| Table 9 (pseudo-arclength continuation) | Table S6 |
| Table 10 (direct march in lambda) | Table S9 |
| Table 11 (lambda_c sensitivity) | Table S10 |
| Table 12 in cone_dynamics.py (approach to the ceiling) | Table 3 |
| Table 12 in additional_verification.py (projected condition) | Table S7 |
| Section 2.4 / Proposition 1 (generality dichotomy) | Section S2.3 / Proposition S1 |
| Section 3.2 / Proposition 4 (M=0 reduction) | Proposition S6 (Section S5.2) |
| Section 5.2 (methods, multiplicity scan) | Sections S7.1-S7.2 |
| Section 5.6 / Proposition 7 (variational sensitivity) | Proposition S9 |
| Section 5.7 / Proposition 8 (projected condition) | Section S7.3 / Proposition S8 |

| Figure file | Manuscript (S = Online Resource 1) |
|---|---|
| fig7_nusselt_ceiling | Fig. 1 |
| fig8_regime_map | Fig. 2 |
| fig9_worked_example | Fig. 3 |
| fig1_thermal_eigenloci | Fig. S1 |
| fig3_spectral_admissibility | Fig. S2 |
| fig5_continuation_branch | Fig. S3 |
| fig2_local_phase_portraits | Fig. S4 |
| fig4_loading_robustness | Fig. S5 |
| fig6_slip_schematic | Fig. S6 |

## interface_bounds.py

Checks the series-resistance bounds of Theorem 3 and hypothesis Q <= Q_min along every
computed profile (Pr sweep, slip-length sweep, loadings, shape factors, compositions and
mixing orders), repeats the dispersion sweeps at fixed interfacial resistance Bi_K
(Tables 4 and S12), converts published Kapitza lengths into the scaled slip length (Table 5),
draws Figures 1 and 2, checks the exact asymptotic-suction solution used as a benchmark
(Section 3.2), compares the computed Nusselt number with that series estimate (Table 3), and
records the truncation check of the reference state (Section S7.1), and compares the high-Prandtl
saturation defect with the bound proved in Theorem 2 (Section 3 of the manuscript).
Output: verification_output/interface_bounds.txt.
Run time is a few minutes on a single core.

## dispersion_sensitivity.py

Reproduces the fixed-slip columns of Table 4 and Table S12 (equal loadings including the dilute
3 vol% state; shape factor, unequal loadings and mixing order), the thermal-slip-length
sweep quoted in Section 4.1, and the insensitivity of A3 to the particle electrical
conductivities quoted in Section S8 of Online Resource 1. Output: verification_output/dispersion_sensitivity.txt.
Run time is under two minutes on a single core.
