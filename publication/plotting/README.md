# Manuscript figure generators

These scripts consume separately generated evaluation results, model checkpoints and cohort manifests. The source checkout includes plotting code and selected aggregate tables. To reproduce the example in the project README from the included CSV, run `python examples/plot_ethanol.py` instead.

| Module under `publication.plotting` | Analysis |
| --- | --- |
| `fig02_accuracy_efficiency` | Matched molecular panel and spectral examples |
| `fig03_ablation` | Inputs, conditioning and fusion ablations |
| `fig04_direct_harmonic` | Direct tensor predictions and workflow latency |
| `fig05_inverse_enablement` | Inverse generation, ranking and agent comparisons |
| `fig06_peptide_raman` | Peptide Raman experiments |

Run each module from the source root, for example `python -m publication.plotting.fig03_ablation`. Check its input paths and frozen cohort requirements first. Paper figure generation requires Arial, supplied separately. Refer to [the style guide](STYLE_GUIDE.md) for layout and typography.

Keep different candidate pools and measurement protocols separate. A larger candidate pool changes the search space. Historical joint SDBS comparisons use SG(7,3), while the single-channel and general forward protocols use SG(14,3). The reported matching aggregates are distinct from local reruns. Inspect the per-panel provenance and the evaluation denominator before comparing values.
