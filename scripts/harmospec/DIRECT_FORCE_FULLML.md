# Frozen-HarmoNet direct-force experiment

Run from the repository root:

```bash
# Optional three-molecule GPU smoke. Successful caches are reusable.
bash scripts/harmospec/build_direct_force_test.sh --cache-only --limit-molecules 3
# Build all test molecules and materialize test.lmdb only.
bash scripts/harmospec/build_direct_force_test.sh
```

The new output is `datasets/harmospec-v3-eqv3-fullml-direct-force-test`, with
a separate `-cache` directory. Existing v3 and gradient-force FullML data are
not modified. No overwrite flags are used. Interrupted builds reuse compatible
molecule caches. Failures block assembly rather than dropping test records.
This is an evaluation-only dataset: it deliberately has no train/val LMDB.
Do not use the full-release three-split validator on this test-only artifact.

The independent QMe14S-sp energy and direct-force checkpoints are strictly
loaded. Batched FIRE evaluates only forces per step, then the independent
energy model at terminal geometries for conformer ranking. Deferred LBFGS
uses neither an energy line search nor per-step energy logging. Alternate
conformer rescue and the 0.02 eV/A convergence gate remain enabled.
This does not impose energy/force consistency or certify a physical minimum.
Direct-force checkpoint identities and the force protocol distinguish the
new cache signature from the existing gradient route.

All four tensor checkpoints, RDKit initialization settings, metadata, targets,
record order, and production renderer are held fixed (DetaNet convention,
0.965 frequency scale, IR/Raman linewidths 20/12 cm-1, Raman laser 532 nm).
Physical imaginary-mode audits must instead use rigid-body projection.

Evaluate the same frozen FullML-trained HarmoNet on the new test inputs:

```bash
python regression_eval.py \
  --ckpt checkpoints/harmospec-v3-eqv3-fullml/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes/2026-09-02-03-40-dc9472/epoch112.pth \
  --ds harmospec-v3-eqv3-fullml-direct-force-test \
  --task exp_ir exp_raman --split test --device cuda:0 --dft \
  --save-dir results/direct_force_fullml_test
```

Here the evaluator's legacy `--dft` option scores the stored harmonic input:
for this dataset that input is ML-generated, **not DFT**. Compare paired records
against the existing gradient FullML evaluation, separately for IR and Raman.
No retraining is needed for this controlled replacement experiment.

Batch-16 build time is throughput, not single-molecule deployment latency.
Use the builder's uncached `--benchmark-warm` mode with batch size 1 for
latency after the accuracy check. `predict_smiles.py` also accepts the same
mutually exclusive independent `--energy-ckpt` / `--force-ckpt` pair.

CPU checks:
```bash
python -m unittest scripts.harmospec.test_direct_fullml
```
