# Diagnostic plots and retained shared inputs

Current main-text generators are `publication/plotting/fig02_*.py` through
`fig05_*.py`. This directory is not an alternative main-figure entry point.

| Retained script | Purpose |
| --- | --- |
| `diagnose_harmonet_patch_seams.py` | Full saved-output patch-seam diagnostic, not the retired epoch39 smoke |
| `plot_benzonitrile_solvents.py` | Full-range solution prediction/experimental comparison |
| `plot_qme14s_property_comparison.py` | SI property comparison and a loader required by the current Figure 4 |
| `plot_vib2mol_paired_spectra.py` | Paired pseudo/experimental domain diagnostic |
| `plot_cyclohexyl_acid_series.py` | Held-out acid homologues: harmonic, seam+SG and experimental IR |
| `plot_harmonet_acid_perturbations.py` | Fixed-checkpoint harmonic/metadata/graph intervention plots; run `scripts/diagnostics/perturb_harmonet_acid_series.py` first |

The final seam comparison and Figure 3 case exporter remain in
`scripts/diagnostics/`. Formal manuscript plotting follows
`publication/plotting/STYLE_GUIDE.md`.

Historical/SI scripts from the earlier cleanup remain under
`archive/plotting_20260916/`. Additional fixed metadata/peak examples, SG
exploration, old Figure 2/3/4 previews and seam epoch39 plots now live under
`archive/scripts_20261003/scripts/plotting/`. Both dated archives have a
manifest mapping original paths to preserved paths. Experimental inputs and
generated outputs were not deleted or moved.
