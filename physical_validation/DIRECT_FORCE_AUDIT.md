# Independent energy + direct-force relaxation audit

Run from the outer repository root. Existing production datasets/checkpoints
are read-only; this audit does not switch deployment defaults.

```bash
python -m physical_validation.compare_force_relaxation \
  --num-molecules 16 --max-steps 1000 --fmax 0.02 \
  --jacobian-molecules 3 --jacobian-eps 0.001 0.003 \
  --device cuda:0 \
  --output-dir physical_validation/results/direct_force_paired_16
```

The script pins existing QMe14S-sp energy and direct-force checkpoints, the
production energy-gradient-force checkpoint, and the production QMe14S-opt
Hi/Hij pair. Models load strictly; missing or unexpected weights abort.
Checkpoint hashes, dataset hashes, initialization settings and selected IDs
are written into `manifest.json`. Existing nonempty outputs are never replaced.

## Controlled comparison

- Unique HarmoSpec test molecules are sampled with seed 624. Both arms start
  from the same primary RDKit/MMFF(UFF) candidate reconstructed from the
  production cache's initialization settings. Neither DFT coordinates nor the
  cached optimized endpoint selects the initial candidate.
- Both arms use identical, force-driven ASE FIRE, no energy descent check,
  line search, LBFGS or alternate-conformer rescue. ASE's energy-requesting log
  is overridden. This isolates the force model but is **not** the full
  production optimization protocol.
- Independent energy predictions monitor initial/final geometries outside the
  relaxation timer. No fake energy is supplied. Absolute energies from the two
  models must not be compared without accounting for their references.
- Both force models evaluate both arms' final structures. Self-reported force
  convergence is not equivalent to DFT force convergence.
- Geometry errors use the existing symmetry-aware DFT-reference mapping. Mapping
  truncation, diagnostic exceptions, nonconvergence and initialization failures
  remain visible. Per-metric counts accompany means to expose missing results.
- Net force/torque and one fixed rotation+translation check quantify basic
  physical consistency. They are diagnostics, not exhaustive equivariance tests.
- Central finite differences at shared initial coordinates measure force-Jacobian
  antisymmetry and disagreement with the negative gradient of each arm's energy.
  Two displacement sizes probe numerical sensitivity in float32. Nonzero values
  can include numerical and cutoff errors; energy+force joint availability does
  not establish integrability. These checks cost roughly 6N perturbed evaluations
  per molecule, model and displacement size.
- A common, separately predicted Hi/Hij Hessian is evaluated at each endpoint.
  Stability uses explicit mass-weighted rigid-body projection, signed frequencies,
  thresholds 0/-20/-50/-100 cm^-1, **no** lowest-5/6 clipping and **no** 0.965 scaling.
  This is not the Hessian of either force field and does not certify a PES minimum.
- Warm single-molecule FIRE time excludes model loading, RDKit, energy monitoring,
  geometry scoring and physical diagnostics. It is not total HARMONY latency.

## Outputs and next step

`per_molecule.csv`, `force_consistency.csv`, `summary.json`, starting/final XYZs,
and stepwise maximum-force traces are retained. A completed script does not mean
all molecules converged: inspect the summary's failure and convergence counts.

If the pilot is satisfactory, repeat with `--num-molecules 100` and a new output
directory. Use `--jacobian-molecules 0` for the expanded relaxation/stability pass
if the pilot numerical checks are sufficient. Zero `--num-molecules` selects all
test molecules. Current sampling is random rather than size-stratified.

Before changing production, test the full rescue policy and final spectral
predictions as well. Existing production accuracy/latency must not be attributed
to these new force-model runs. No HarmoNet inference is performed in this audit.

Analytic unit tests (no checkpoints/GPU):
```bash
python -m unittest physical_validation.test_compare_force_relaxation
```
