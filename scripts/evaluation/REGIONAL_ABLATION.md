# Region-wise input ablation

Uses the explicit non-seam HarmoSpec-v3 checkpoints selected for Fig.3, not the
production seam+SG model. No retraining and no changes to dataset or checkpoint.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  scripts/evaluation/regional_ablation.py --device cuda:0 --batch-size 64
python scripts/plotting/plot_regional_ablation.py
```

Use `--device cpu --threads 4` without a GPU. Prediction caches are reused only
when checkpoint/data SHA256, sample indices and inference protocol match. Use a
new `--output` directory if inputs change. A limited smoke run must use a separate
directory (`--limit 8 --bootstrap 50 --output results/regional_ablation_smoke`).
The plotting entry rejects smoke cohorts.

Outputs: `results/regional_ablation_v1/{per_record_regions.csv,summary.csv,manifest.json}`
and PNGs in `publication/generated/regional_ablation/`. No manuscript sync.

## Protocol

- Fixed disjoint bins: 400–1000, 1000–1500, 1500–1800, 1800–2500,
  2500–4000 cm-1. Left-inclusive, right-exclusive except final bin.
- All four models use the same target/mask/records. Nonfinite valid values are
  errors; regional coverage below 90% is reported and excluded, identically for
  every model.
- Primary: regional raw nonnegative masked MSE. Secondary: full-mask minmax
  normalized shape MSE and cosine, with no regional rescaling. Regional cosine
  requires target peak >=0.05 on that full-mask scale and nonzero vector norms.
- Positive benefit is ablated-minus-full MSE or full-minus-ablated cosine.
- Average repeated records within molecule (InChIKey first block), then average
  molecules. 5,000 molecule-paired percentile bootstrap draws, seed 624.
- Confidence intervals are pointwise and exclude training-seed uncertainty.
  Inspect CI and effect size, not post hoc selected significant regions.
- `without_graph` also removes the graph fusion module. These are conditional
  ablation gains, not additive causal contributions or per-atom attribution.
- Region labels do not identify functional groups. Low-signal regions remain
  in the primary metric, so quiet-area/background effects are part of its result.

Array-level tests:
```bash
python -m unittest scripts.evaluation.test_regional_ablation
```
