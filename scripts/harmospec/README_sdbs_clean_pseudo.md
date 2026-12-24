# SDBS-clean HARMONY and VB-Mols pseudo spectra

This is a separate, non-destructive experiment. Do not initialize either
HarmoNet training stage from the old HarmoSpec/SDBS checkpoint: it has seen
some molecules from the original Vib2Mol SDBS test set. Exclusions use the
first InChIKey block, so stereoisomers sharing connectivity are withheld
together. Stage-A QMe14S checkpoints use only quantum-chemical labels and are
not retrained by this protocol; the exclusion concerns experimental-spectrum
training and pseudo-spectrum pretraining.

## 1. Audit and train the clean HarmoNet

The filtered LMDBs are separate from their sources. The legacy SDBS test LMDB
is kept for evaluation, not used for training or checkpoint selection.

```bash
python scripts/harmospec/prepare_sdbs_clean_sources.py --stage audit --kind all
python scripts/harmospec/prepare_sdbs_clean_sources.py --stage build --kind all
python scripts/harmospec/prepare_sdbs_clean_sources.py --stage verify --kind all
```

The build is deliberately non-overwriting; do not rerun `--stage build` if
the three clean dataset directories already exist. Check
`results/sdbs_clean_sources/verification.json` before GPU training. Train the
same seam-regularized architecture from random initialization on clean
HarmoSpec, then fine-tune on clean old SDBS:

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-v3-fullml-sdbs-clean-v1 --task exp_ir-exp_raman \
  --batch-size 64 --epoch 150 --lr 1e-4 --seed 624 --device cuda:0

python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-legacy-sdbs-fullml-clean-v1 --task exp_ir-exp_raman \
  --base-model-path <BEST_CLEAN_HARMOSPEC_EPOCH.pth> --base-model-strict \
  --batch-size 64 --epoch 80 --lr 2e-5 --seed 624 --device cuda:0
```

Select the base checkpoint using only the clean HarmoSpec validation split;
select the fine-tuned checkpoint using only the clean SDBS validation split.
The first run must not include `--base-model-path` or `--resume`.

## 2. Build VB-Mols FullML harmonics and generate pseudo spectra

The VB-Mols Gaussian extraction supplies validated molecular identities and
source split provenance. Its Gaussian spectra are **not** used as HarmoNet
inputs here. Instead, the filtered VB-Mols SMILES go through the same
SMILES → ETKDG/MMFF → direct-force EqV3 relaxation → direct tensor → harmonic
rendering route used for clean SDBS fine-tuning. This avoids an upstream
DFT-vs-FullML input mismatch.

First run a small GPU smoke test in the production cache, then process the
complete cohort. For multi-GPU sharding, launch one command per shard with
distinct `--shard-index` values:

```bash
bash scripts/harmospec/build_vbmols_fullml_sdbs_clean.sh \
  --cache-only --limit-molecules 3

bash scripts/harmospec/build_vbmols_fullml_sdbs_clean.sh \
  --cache-only --num-shards 4 --shard-index 0
```

Repeat shard indices 1–3. A resumed shard reuses successful caches. If any
direct-force optimizations fail, generate only their gradient-force fallback
caches (without silently accepting unconverged geometries):

```bash
bash scripts/harmospec/rescue_vbmols_fullml_sdbs_gradient.sh \
  --num-shards 4 --shard-index 0
```

Again repeat indices 1–3. The gradient rescue requires that every primary
cache miss has a recorded direct-force failure; first finish interrupted
direct shards. If there were direct-force failures, assemble after all rescue
shards finish:

```bash
bash scripts/harmospec/build_vbmols_fullml_sdbs_clean.sh \
  --assemble-only \
  --gradient-fallback-cache datasets/vbmols-eqv3-fullml-sdbs-clean-v1-gradient-cache
```

If there were no direct-force failures, omit `--gradient-fallback-cache` from
the assembly command. Do not add `--allow-failures` in either case.

Assembly refuses any remaining missing or unconverged molecule. It records
every force source (`direct` or `gradient_fallback`) in the FullML LMDB and
manifest. Do not use `--allow-failures` for the complete pretraining corpus.
This is a large Stage-A job (about 185,000 source records) and can require
substantial GPU time; cache sharding is resumable, while final assembly and
the pseudo-spectrum export each write one output and should run once.

After the clean SDBS HarmoNet checkpoint is selected and the VB-Mols FullML
manifest reports zero missing caches, run:

```bash
python -u scripts/harmospec/build_pseudo_experimental.py \
  --source datasets/vbmols-eqv3-fullml-sdbs-clean-v1 \
  --source-kind fullml-vbmols --name-prefix vbmols_sdbs_clean \
  --experiment datasets/harmospec-legacy-sdbs-fullml-clean-v1 \
  --ckpt <BEST_CLEAN_SDBS_EPOCH.pth> \
  --metadata-mode train-patterns --pattern-top-k 8 --pattern-min-count 20 \
  --sg-window 19 --sg-order 4 \
  --output datasets/vbmols_pseudo_sdbs_clean_v1 \
  --batch-size 32 --device cuda:0
```

The metadata patterns come only from the clean SDBS training split. `19/4`
is the current seam+SG figure protocol; lock or select this setting on
validation, never on the old SDBS test. The exporter writes IR/Raman pseudo
LMDBs, a manifest, exclusion/failure reports, and a harmonic-input companion
route. Its `dft_*` companion directory names are retained only for Vib2Mol
compatibility: spectra in this route are EqV3 FullML, **not Gaussian DFT**.
The pseudo splits are molecule-disjoint hash partitions, not the original
VB-Mols split assignment. Old SDBS eval/test identities are excluded from
every pseudo partition.

This finishes only the two upstream interventions. Vib2Mol pretraining and
HARMONY-based candidate reranking must be evaluated separately on the fixed
old SDBS test cohort before combining them.
