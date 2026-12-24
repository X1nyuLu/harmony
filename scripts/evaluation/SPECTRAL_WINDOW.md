# HarmoNet restricted-window training

Purpose: test whether scientific metadata still helps when the model receives
and is supervised only on 400–2000 cm⁻¹. Use the same HarmoSpec-v3 split and
non-seam ablation factories as Fig.3. Train from scratch, not from a full-spectrum
checkpoint, to avoid importing learned high-frequency supervision.

## Data and interpretation

`datasets/harmospec-v3-below2000-v1` is a non-destructive derivative of
`datasets/harmospec-v3`. Train/val/test IDs, order and metadata remain unchanged.
No records are excluded or moved. Arrays keep the original 400–4000, 1024-point
grid and its spacing: the selected interval contains 455 points, ending at
1997.6539589442816 cm⁻¹ (the next native point lies above 2000).

- Harmonic inputs above 2000 are zeroed before the model's normalization.
- Supervision is `original_valid_mask AND selected_window`.
- Experimental values outside supervision are zero with a false mask, never
  treated as zero-intensity labels.
- Valid target amplitudes are preserved, with no additional window-wise
  normalization. Graph and scientific metadata inputs are not changed.
- The model retains its 1024-D head and 64-token architecture. Unsupervised
  high-frequency outputs are meaningless and must not be reported. This is an
  information-range ablation, not a smaller or faster model.

The existing training loss and validation checkpoint-selection cosine already
honor the sample mask. No production model, dataloader or MCP backend changes
are needed. The new dataset name keeps checkpoints/logs isolated.

## Build once

Already built in this workspace. For a new workspace only:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.evaluation.spectral_window build \
  --source-ds harmospec-v3 --output-ds harmospec-v3-below2000-v1 \
  --min-cm1 400 --max-cm1 2000
```

The builder refuses overwrites, records input/output SHA256 and copies the
frozen metadata contract. Insufficient measured coverage is an error, not a
silent sample exclusion. See `spectral_window_manifest.json` in the derivative.

## Train: essential metadata comparison (single GPU per run)

Same original Stage-B schedule: Adam, cosine LR, 150 epochs, batch 64, initial
LR 1e-4, seed 624. Joint IR/Raman training is retained. Neither run loads an old
checkpoint.

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes \
  --ds harmospec-v3-below2000-v1 --task exp_ir-exp_raman \
  --epoch 150 --batch-size 64 --lr 1e-4 --seed 624 --device cuda:0

python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_no_metadata \
  --ds harmospec-v3-below2000-v1 --task exp_ir-exp_raman \
  --epoch 150 --batch-size 64 --lr 1e-4 --seed 624 --device cuda:0
```

On one GPU, run sequentially. On separate GPUs change `--device`; no DDP is
needed. Native best validation checkpoints are named `epochN.pth`, not
`best.pth`, under `checkpoints/harmospec-v3-below2000-v1/exp_ir-exp_raman/`.

Optional remaining Fig.3 controls, with exactly the same schedule:

```bash
for MODEL in harmonet_graph_crossattn_all_heavy_nodes_no_theory harmonet_phase_preparation_matrix; do
  python main.py --train --launch regression --model "$MODEL" \
    --ds harmospec-v3-below2000-v1 --task exp_ir-exp_raman \
    --epoch 150 --batch-size 64 --lr 1e-4 --seed 624 --device cuda:0 || break
done
```

## Evaluate after training

Assign `FULL_CKPT` and `NO_METADATA_CKPT` to the actual best `epochN.pth` paths:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.evaluation.spectral_window evaluate \
  --ds harmospec-v3-below2000-v1 \
  --ckpt "$FULL_CKPT" "$NO_METADATA_CKPT" \
  --task exp_ir exp_raman --split test --device cuda:0 \
  --sg-window 14 --sg-order 3 \
  --output results/harmospec_below2000_sg14_v1
```

Do not apply the default full-grid SG and then crop: that can mix unconstrained
predictions above 2000 into the last supervised pixels. This evaluator crops
first, applies SG only to the 455-point interval, and computes native metrics
with the original grid spacing. Use a new output folder for `--sg-window 0`
if raw predictions are needed as a secondary audit. Validation selection
remains the native raw, masked cosine, as in the original training workflow.

Report IR/Raman separately before any molecule-weighted pooled summary. The
difference between the two retrained models answers metadata utility under
restricted-range training; it is distinct from evaluating an existing
full-spectrum model on a cropped test region.

## Full-spectrum training, restricted-window scoring

Use `--input-ds harmospec-v3` to preserve the full-spectrum model's original
harmonic input. `--ds` still defines the scoring window. The evaluator validates
the original split SHA256 and metadata contract against the restricted dataset
manifest, so records, targets and masks in the scoring window remain paired.
All four models use crop-before-SG(14,3) for this comparison.

```bash
FULL_RANGE_CKPT="checkpoints/harmospec-v3/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes/2026-08-31-11-36-68189c/epoch112.pth"
FULL_RANGE_NO_METADATA_CKPT="checkpoints/harmospec-v3/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_no_metadata/2026-09-01-07-19-07b8e5/epoch84.pth"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.evaluation.spectral_window evaluate \
  --ds harmospec-v3-below2000-v1 --input-ds harmospec-v3 \
  --ckpt "$FULL_RANGE_CKPT" "$FULL_RANGE_NO_METADATA_CKPT" \
  --task exp_ir exp_raman --split test --batch-size 64 --device cuda:0 \
  --sg-window 14 --sg-order 3 \
  --output results/harmospec_full4000_eval_below2000_sg14_v1
```

This compares complete training/input-range protocols. Full-range checkpoints
were selected on full-range validation, while restricted checkpoints were
selected on restricted validation. It does not isolate the effect of training
loss range alone: both harmonic input coverage and supervision range change.
Do not feed full-range models the zeroed high-frequency inputs unless explicitly
conducting an additional input-occlusion experiment, with a separate output.

## CPU contract tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest scripts/evaluation/test_spectral_window.py -q
```
