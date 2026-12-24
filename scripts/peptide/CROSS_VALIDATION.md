# Peptide Raman five-fold adaptation

This workflow adapts HarmoNet, using `main.py` on one GPU per fold. It does not
train Vib2Mol. Dataset name: `peptide-raman-cv5-v1`.

## Frozen design

- 111 unique sequence-labelled samples: 19 amino acids and 92 standard peptides.
- Stratified five-fold testing on 25 dipeptides, 22 tripeptides, 13 tetrapeptides.
- Each fold: 93 training, 6 validation and 12 test molecules. Every eligible
  short peptide appears in test exactly once. Seed 624.
- All 19 amino acids and 32 peptides of length 5–10 are training-only.
- New RKDV replaces the old measurement; repeated measurements never cross splits.
- Seven modified/alias/protein entries are excluded pending structure resolution.
- Sequence-to-SMILES assumes unmodified linear L-peptides with free termini.

Targets retain v7 preprocessing. New-batch repeats were averaged before v7
processing; old targets retain their original selection. The visualization-only
SG(31,3) treatment of 1900–2800 cm−1 is **not** applied to training labels, because
it attenuates narrow features, including the cysteine signal. The stored masks
preserve missing pixels and the detector cutoff. The model grid remains
400–4000 cm−1, 1024 points.

New-batch metadata retains the acquisition audit: solid/powder inferred, matrix
unknown; old metadata remains solid/powder/none. Vocabulary and normalization
are frozen from the base checkpoint's dataset, without fitting to CV test data.

## Models and evaluation scope

Each fold independently starts from the historical non-peptide-adapted SEAM
checkpoint:

```
checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth
```

Historical peptide settings are preserved: full-model adaptation, native
regression trainer/Adam, batch 8, 200 epochs, LR 1e-5, seed 624. The SEAM factory
uses masked MSE plus 0.1 times masked seam-difference MSE. Native validation
selects by raw masked cosine. Test predictions receive SG(14,3), and both raw
and smoothed predictions are saved. Test performance never selects checkpoints.

Stage A is frozen and peptide-adapted. Its historical direct-force `epoch8.pth`
was removed by later Monitor updates; this build pins the retained validation
checkpoint `epoch91.pth` from the same run. Other historical Stage-A checkpoints
remain fixed. All 111 harmonic inputs therefore need to be generated under the
new signature; old caches are not silently mixed. Full-ML settings retain
strict fmax=0.02 eV/Å, scale 0.965, 785 nm Raman, FWHM 12 cm−1, optimizer batch 4.

This measures **Stage-B experimental adaptation**, not a molecular holdout of
the entire pretrained system. The base HarmoSpec training contains GG/GGG;
both sequences remain in the 60-molecule result. The frozen peptide Stage-A model also has its own historical
quantum-data split, which is not refitted for these experimental folds.

## Commands (repository root)

Activate the scientific environment and provide the frozen measurements and
checkpoints before running preparation. Repeating this step validates the inputs.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.peptide.cross_validation prepare
```

On GPU, generate harmonic spectra once and automatically publish all five folds:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.peptide.cross_validation full-ml --device cuda:0
```

Generation resumes compatible molecule caches after interruption. Missing or
unconverged inputs stop publication; they are never silently dropped. If
generation succeeded but fold publication was interrupted, use `publish`.
`*-input/train.lmdb` is a staging pool, not a training-ready dataset.

Train all five folds sequentially on one GPU:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.peptide.cross_validation train --device cuda:0
```

`--fold 0 1` selects a subset, allowing independent machines/GPUs to train
different folds. Avoid running the same fold twice concurrently. Each training
invocation starts a new run; the wrapper does not resume an interrupted run.
Use the native `main.py --resume-path ...` mechanism when needed.

Evaluate validation-selected checkpoints, then aggregate all 60 out-of-fold predictions:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.peptide.cross_validation evaluate --device cuda:0

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.peptide.cross_validation summarize
```

Evaluation selects the last Monitor improvement in the latest run per fold;
keep one intended completed training run per fold. Predictions are not
overwritten on a repeated evaluation.

The frozen build, identities and split CSV are under
`datasets/peptide-raman-cv5-v1/`. Training-ready LMDBs are published as
`datasets/peptide-raman-cv5-v1-fold{0..4}/{train,val,test}.lmdb`.
Evaluation writes `results/peptide-raman-cv5-v1/foldN/test_sg14.npz`;
aggregation writes `out_of_fold.csv` and `summary.json`, including per-length
and per-fold cosine summaries. Fold SD is descriptive, not a confidence interval.
