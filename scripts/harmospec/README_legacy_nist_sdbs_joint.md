# Old NIST + old SDBS HarmoNet experiment

This experiment preserves the original Vib2Mol-v1 NIST and SDBS spectral arrays
and source split membership. It does **not** alter either legacy LMDB. NIST
metadata are inferred from candidate HarmoSpec records by molecular identity
and spectral similarity; the old NIST LMDB has no image/file identifier, so
these labels must not be described as source-verified. Each NIST record has a
JSONL sidecar with candidate scores, common-mask coverage, assignment status,
and selected scientific metadata. Ambiguous or weakly supported assignments
remain `unknown`. SDBS uses its separate image-provenance sidecars.

The Stage-A harmonic input uses the existing strict direct-force FullML cache;
failed direct optimizations can use the explicitly recorded gradient-force
fallback. Multicomponent NIST records are excluded because this Stage-A route
represents a single molecule. The old NIST and SDBS targets have different
legacy preprocessing; the joint dataset preserves that difference rather
than silently replacing spectra with HarmoSpec arrays.

## Build

From the HARMONY root, the NIST metadata crosswalk is generated once:

```bash
python scripts/harmospec/match_legacy_nist_metadata.py
```

The crosswalk refuses to overwrite an existing output. To inspect its status,
read `datasets/legacy-nist-vib2mol-v1/metadata/summary.json` and individual
`{train,eval,test}.jsonl` files. The present thresholds are `0.90` cosine
for a unique candidate; `0.95` cosine plus a `0.05` runner-up margin for an
ambiguous candidate; both require `0.90` common-mask coverage. Candidate-
invariant metadata may also be retained when the exact measurement remains
ambiguous. These are inference rules, not proof of experimental provenance.
In the current sidecars, 9,227/12,144 records have a selected candidate or
candidate-invariant condition, and 8,999 have at least one informative
scientific metadata field; the rest remain `unknown`.

```bash
# Audit cache coverage; run missing Stage-A computations on a GPU host.
python scripts/harmospec/build_legacy_nist_harmonet.py --stage audit
python scripts/harmospec/build_legacy_nist_harmonet.py --stage generate \
  --device cuda:0 --skip-recorded-failures
python scripts/harmospec/build_legacy_nist_harmonet.py --stage audit
python scripts/harmospec/build_legacy_nist_harmonet.py --stage generate-gradient \
  --device cuda:0
python scripts/harmospec/build_legacy_nist_harmonet.py --stage audit
python scripts/harmospec/build_legacy_nist_harmonet.py --stage assemble

# Protect old NIST and SDBS validation/test molecules from Stage-B pretraining.
python scripts/harmospec/prepare_legacy_joint_harmonet.py --stage base

# After the complete NIST assembly, make the complete joint dataset.
python scripts/harmospec/prepare_legacy_joint_harmonet.py --stage joint \
  --source-nist harmospec-legacy-nist-fullml-v1 \
  --output-joint harmospec-legacy-nist-sdbs-joint-v1
python scripts/harmospec/prepare_legacy_joint_harmonet.py --stage verify \
  --output-joint harmospec-legacy-nist-sdbs-joint-v1
```

`generate` can be sharded with `--num-shards 4 --shard-index 0` through `3`,
one process per GPU (`--device cuda:0` through `cuda:3`). Start all direct
shards, wait for all to finish, then start the gradient shards. An individual
direct shard exits nonzero if it records molecule-level optimization failures;
the subsequent audit distinguishes these from molecules never attempted.
Proceed to gradient rescue only when `unattempted_direct_molecules` is zero.
After rescue, require `missing_after_fallback_molecules` to be zero before
assembly. A direct-force failure is not accepted as a harmonic
input; `generate-gradient` handles recorded failures. `assemble` refuses to
silently omit a missing harmonic. A deliberately partial dataset can be made
with `--allow-partial --output-ds <distinct-name>` for pipeline testing, but
should not be mistaken for the complete old NIST benchmark.
The current audit finds 378 single-component old NIST molecules without a
compatible direct-force harmonic cache. A partial, explicitly flagged joint
dataset has 13,630 train / 820 validation / 1,719 test records; it is for
pipeline validation only. There are also 119 multicomponent old NIST records
that the single-molecule Stage-A route cannot represent.

## Train on one GPU

Train a new, leakage-controlled HarmoSpec base model. Do **not** initialize
this run from the existing full-HarmoSpec HarmoNet checkpoint: that checkpoint
has seen molecules in the old benchmark test sets.
This clean-base training can start while the missing NIST harmonics are being
generated, because its inputs are already complete.

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-v3-fullml-legacy-both-clean-v1 \
  --task exp_ir-exp_raman --batch-size 64 --epoch 150 --lr 1e-4 \
  --seed 624 --device cuda:0
```

Select the checkpoint with the best validation cosine from this **clean**
pretraining run, then fine-tune it on the complete joint source:

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-legacy-nist-sdbs-joint-v1 \
  --task exp_ir-exp_raman --batch-size 64 --epoch 80 --lr 2e-5 \
  --base-model-path <clean-pretrain-epochN.pth> --base-model-strict \
  --seed 624 --device cuda:0

python regression_eval.py --ckpt <joint-finetuned-epochN.pth> \
  --ds harmospec-legacy-nist-sdbs-joint-v1 \
  --task exp_ir exp_raman --split test --device cuda:0
```

The final old benchmark is evaluated only after checkpoint selection on the
joint validation split. The base and joint datasets explicitly verify zero
train/validation/test molecular-identity overlap, using the first InChIKey
block. SDBS has IR and Raman, whereas old NIST contributes IR only; neither
source label is passed to HarmoNet as a feature. Stage-A tensor checkpoints
are quantum-data trained and are not retrained for this holdout.

## Same-candidate-pool SpecGNN forward reranking

To isolate the effect of the forward spectral model, train topology-only
SpecGNN on exactly the same clean-base and legacy-joint splits. Do not use the
existing `harmospec-v3` SpecGNN checkpoint for a fair comparison: many old
NIST test molecules occur in that training split.

```bash
python main.py --train --launch regression \
  --model specgnn_original --ds harmospec-v3-fullml-legacy-both-clean-v1 \
  --task exp_ir-exp_raman --batch-size 64 --epoch 150 --lr 1e-4 \
  --seed 624 --device cuda:0

python main.py --train --launch regression \
  --model specgnn_original --ds harmospec-legacy-nist-sdbs-joint-v1 \
  --task exp_ir-exp_raman --batch-size 64 --epoch 80 --lr 2e-5 \
  --base-model-path <clean-specgnn-pretrain-epochN.pth> --base-model-strict \
  --seed 624 --device cuda:0

python regression_eval.py --ckpt <joint-specgnn-epochN.pth> \
  --ds harmospec-legacy-nist-sdbs-joint-v1 \
  --task exp_ir exp_raman --split test --device cuda:0

python -m vib2mol_harmony.legacy_specgnn_rerank \
  --dataset nist \
  --candidates-dir results/vib2mol_legacy_nist/epoch725_b10_t35_k5 \
  --specgnn-ckpt <joint-specgnn-epochN.pth> \
  --checkpoint-scope clean-heldout \
  --harmony-dir results/vib2mol_legacy_nist/clean_joint_epoch22_b10_t35_k5 \
  --device cuda:0 --batch-size 64 \
  --output-dir results/vib2mol_legacy_nist/specgnn_clean_joint_b10_t35_k5
```

The paths above document the historical epoch725 comparison. New NIST
candidate exports default to the same generator run's `epoch999.pth`; keep
epoch725 and epoch999 pools in separate output directories, and compare
rerankers only on the same pool.

The reranker uses the same candidate file, original measured spectra,
record order, full-InChIKey evaluation, and cosine with fixed SG(7,3) for
both forward models. Single-candidate records need no forward call; only
ambiguous candidate sets are scored. The output includes the common-cohort
SpecGNN-versus-HARMONY top-1 comparison. With an older overlapping checkpoint,
run `--checkpoint-scope overlap-exploratory` and never interpret the contrast
as a leakage-controlled model comparison.

For held-out NIST records, the joint dataset feeds `unknown` scientific
metadata to HarmoNet. Their inferred labels remain in the separate NIST
sidecars for audit, but using a condition selected by comparing the held-out
target spectrum would leak test information into the predictor. NIST training
records may use their inferred conditions; old SDBS conditions are tied to
source-image provenance.
