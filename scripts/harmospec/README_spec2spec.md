# Spec2Spec in HARMONY

Reference: <https://github.com/taoshijie111/Spec2SpecAug>, inspected commit
`af5c5bdf3de1217eb52ea4f99f5b506ace0682ab`.

This is a **HarmoSpec adaptation**, not a claimed reproduction of published
accuracy. It registers `spec2spec` in the normal `main.py` training framework,
supports `regression_eval.py`, and provides a fixed-panel batch=1 benchmark.
It does not alter existing datasets, checkpoints, figures or manuscript files.

## Input and method

The upstream `spec2spec` (not the separate augmentation pipeline) translates a
theoretical IR spectrum to experimental IR using a conditional 1D U-Net.
Atomic Uni-Mol representations condition FiLM residual blocks and cross-attention.
There is **no phase/preparation/matrix input** and this factory is **IR-only**.

The implementation follows upstream `spec2spec/configs/train.yaml`: base width
64, six resolutions with multipliers [1,1,2,2,4,4], two residual blocks, attention
at levels [0,1,3,5], zero dropout and a two-convolution output head. Input spectra
are L1-normalized. Training uses SID (trapezoidal-area normalization), with
lambda_grad=0. Outputs are clamped nonnegative for the common evaluation; no SG
filter or additional frequency scaling is applied.

Important adaptations and limitations:

- HarmoSpec's existing 1024-point grid, molecule split, records and valid masks
  replace the author's dataset and random split. The example upstream config
  uses **xTB spectra**, whereas the default command below uses HarmoSpec DFT
  harmonic spectra. A different source dataset can supply learned harmonics.
- Only measured/finite IR target bins contribute to SID. Raman records remain
  at their original indices but do not contribute to loss/validation cosine.
- The inspected repository supplies neither pretrained Spec2Spec weights nor
  its atomic-embedding generation pipeline. It expects a SMILES-keyed pickle
  with [N_atoms,1536] arrays. Use the authors' embeddings if available.
- The optional **Uni-Mol2 1.1B** generator matches the 1536-dimensional contract,
  but the authors' encoder identity is **not established**. This is an explicit
  encoder substitution. It uses SMILES-generated conformers, no experimental
  targets. See <https://github.com/deepmodeling/Uni-Mol/tree/main/unimol2>.
- AdamW uses lr=1e-4 and weight_decay=1e-6. `--config spec2spec` supplies the
  upstream 1000-epoch budget, batch128 and five warmup epochs. The shared HARMONY
  trainer uses **epoch-wise cosine scheduling**, rather than upstream update-wise
  scheduling. Spec2Spec alone now selects the best validation SID/loss checkpoint
  and stops after 15 consecutive validation checks without strict improvement
  (min_delta=0; nonfinite loss also stops). Other regression models are unchanged.
  `latest.pth` retains the patience state for resumption; old cosine-monitored
  checkpoints restart this counter. These are disclosed protocol differences; do not label this an
  exact reproduction. Hyperparameter selection must use validation, not panel45.

## 1. Prepare frozen atomic features (once)

If you have the authors' trusted SMILES-keyed embedding pickle:

```bash
python scripts/harmospec/prepare_spec2spec.py \
  --source-ds harmospec-v3 --output-ds harmospec-v3-spec2spec \
  --embedding-pkl /absolute/path/unimol_atomic_reprs.pkl \
  --encoder-provenance 'Describe encoder, weights and geometry provenance here'
```

Otherwise, generate a dimensionality-matched Uni-Mol2 adaptation. Prefer a
separate environment for the optional encoder to avoid changing e3nn/PyTorch
in your training environment. No encoder dependency is imported during model
training or evaluation. Model downloads require network access; 1.1B needs
substantial GPU memory (lower embedding batch size if necessary).

```bash
python -m venv --system-site-packages .venv-spec2spec-features
.venv-spec2spec-features/bin/python -m pip install unimol_tools lmdb tqdm
.venv-spec2spec-features/bin/python scripts/harmospec/prepare_spec2spec.py \
  --source-ds harmospec-v3 --output-ds harmospec-v3-spec2spec \
  --generate-unimol2 --device cuda:0 --batch-size 8
```

Features are cached per unique SMILES and reusable across splits/records.
Interrupted embedding generation resumes with the same command. `--cache-only`
stops before assembling LMDBs. A provenance mismatch fails rather than silently
mixing features. Dataset assembly refuses an existing output directory; after
an interrupted assembly, choose a new `--output-ds` while retaining the cache.
Do not run multiple writers against the same cache/output directory.
Record order and target arrays are unchanged; the resulting dataset contains
`spec2spec_manifest.json` documenting its source. Store the installed encoder
version and downloaded weight checksum with final benchmark artifacts.

## 2. Train

```bash
python main.py --train --launch regression --config spec2spec \
  --model spec2spec --ds harmospec-v3-spec2spec --task exp_ir \
  --seed 42 --grad-clip 1 --device cuda:0
```

For a one-epoch smoke test add `--debug`; for less GPU memory add
`--batch-size 32` (record this deviation). Checkpoints are under
`checkpoints/harmospec-v3-spec2spec/exp_ir/spec2spec/<run>/epoch<N>.pth`.
Select the validation-best checkpoint, never select by test performance.

## 3. Full-test accuracy

Replace the path below with that trained checkpoint:

```bash
SPEC2SPEC_CKPT='checkpoints/harmospec-v3-spec2spec/exp_ir/spec2spec/<run>/epoch<N>.pth'
python regression_eval.py --ckpt "$SPEC2SPEC_CKPT" \
  --ds harmospec-v3-spec2spec --task exp_ir --split test --device cuda:0 \
  --dft --save-dir results/spec2spec/full_test
```

## 4. Common 45 molecules: accuracy + serial latency

```bash
python scripts/harmospec/benchmark_spec2spec.py \
  --ckpt "$SPEC2SPEC_CKPT" --ds harmospec-v3-spec2spec \
  --cohort-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --device cuda:0 --warmup 20 --repeats 100 \
  --output-dir results/gas_phase_benchmark/v3_common_45/spec2spec
```

Outputs: `per_sample.csv`, `latency_raw.csv`, `spectra.npz`, `summary.json`.
Cosine/Pearson/SID use the existing HARMONY evaluator. Identities are checked
against the fixed cohort before inference. Every inference handles one molecule.
CUDA is synchronized around each timed stage. For CPU change `--device cpu`
and use a different output directory; CPU thread count defaults to one.

**This timing is spectral-converter latency only.** Input tensorization,
host/device transfer and forward inference are timed. Generating the harmonic
spectrum and atomic embedding, checkpoint loading and disk I/O are excluded.
It cannot be inserted as a SMILES-to-experimental-spectrum latency in Fig2A.
Such a comparison must additionally time and include both upstream branches
under the same single-molecule hardware/cache policy. Offline batched encoder
generation logs are not a substitute for serial deployment timings.

## Local xTB executable

xTB 6.7.1 (official Linux x86_64 release) is installed at
`.venv-spec2spec-features/opt/xtb-dist`; its launcher is
`.venv-spec2spec-features/bin/xtb`. The download was verified against the
official SHA256 file. This standalone CPU executable does not change any
Python, NumPy, PyTorch or e3nn packages.

```bash
.venv-spec2spec-features/bin/xtb --version
# Or activate the environment first:
source .venv-spec2spec-features/bin/activate
xtb --version
```

The launcher sets the parameter path and defaults OMP/MKL threads to one
unless explicitly configured. For a calculation, use a separate working
directory per molecule (xTB writes fixed-name output files):

```bash
# Run inside that molecule's working directory, with its input.xyz present.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 xtb input.xyz --gfn 2 --ohess
```

A water optimization/Hessian smoke test completed successfully and generated
`xtbopt.xyz`, `hessian` and `vibspectrum` (frequencies and IR intensities).
This verifies the installation, not the authors' exact spectrum preprocessing.
The existing dataset builder and converter benchmark still use the selected
source dataset's harmonic spectra; installing xTB does not switch their inputs.
The xTB dataset pipeline below is now available; full upstream-inclusive
deployment timing remains separate work. Training on DFT inputs and replacing them with xTB
only at test time is not a matched-input Spec2Spec benchmark.

## Explicit inclusion of imaginary-flagged xTB spectra

The strict cache is never relabelled. To use the separately exported positive-mode
spectra, pass both options to `build_xtb_spec2spec.py` at **embed and assemble**:

```bash
--flagged-ir-dir datasets/harmospec-v3-xtb-imaginary-flagged-ir \
--exclude-manifest scripts/harmospec/spec2spec_xtb_exclusions.json
```

Use `--stage embed` first, then `--stage assemble --output-ds
harmospec-v3-xtb-spec2spec-flagged`. Existing strict embeddings are reused; flagged
embeddings are saved alongside the flagged exports. The explicit exclusion list
contains three unresolved molecules, not a general skip-failures policy. All
records of those molecules are excluded without transferring any retained record
between splits. LMDB keys are compacted; use `source_record_index` (not the new
LMDB index) to match original panel records. `excluded_records.json` reports split,
modality, original index and reason. `spec2spec_xtb_quality` and flagged provenance
are retained in each active IR record; the dataset manifest reports quality counts.
These spectra must not be described as verified stable-minimum spectra. Original
metadata vocabularies and train statistics are retained for encoding compatibility.

Train with the standard `--config spec2spec --model spec2spec --task exp_ir`, setting
`--ds harmospec-v3-xtb-spec2spec-flagged`. Do not use Raman targets for this baseline.

## Build xTB-input training data

### Serial full-workflow latency

`benchmark_spec2spec_workflow.py` runs under the training Python and starts a
persistent Uni-Mol worker under `.venv-spec2spec-features/bin/python`. It rebuilds
each molecule from SMILES for every repetition, using GFN2 `--ohess tight`, and
never reuses dataset xTB/embedding caches. Default cohort is the fixed 45 gas-IR
molecules. Use `--ckpt PATH --limit 1 --repeats 1 --output-dir NEW_DIR` for a smoke
test, then omit `--limit` and use `--repeats 3` with another new output directory.
Neural models are warmed and resident; full totals include feature-process IPC
and xTB scratch I/O, but exclude model loading, warmup, and report writes. This is
not exactly the same I/O scope as an in-process HARMONY benchmark. Outputs are
`latency_raw.csv`, `latency_per_molecule.csv`, `summary.json`, and `failures.json`.
No automatic rescue or imaginary-mode acceptance is applied in this timing run;
failed attempts retain logs and must be reported with coverage, not silently
dropped from a claimed 45-molecule timing. This script does not evaluate accuracy.


`build_xtb_spec2spec.py` reads the existing three HarmoSpec splits, deduplicates
IR molecules, creates ETKDGv3/MMFF94 (UFF fallback) conformers, runs GFN2-xTB
`--ohess tight`, and passes **xTB optimized coordinates**, not SMILES-generated
replacement coordinates, to Uni-Mol2. The initial force-field optimization
status is recorded; final xTB optimization must converge. Frequencies below
-50 cm^-1 fail QC by default. No DFT-coordinate or DFT-spectrum rescue occurs.
Mode frequencies/intensities and calculation logs remain in each molecule cache.

Uni-Mol2 encodes **heavy atoms**, regardless of the older `remove_hs=False`
argument. We pass RDKit `ROMol` objects with SMILES-derived bonds and xTB
coordinates, because the package's raw atoms/coordinates constructor omits
bonds. Export uses the encoder atom mask; counts and atomic-number order are
checked against RDKit's hydrogen-stripped molecule. The feature protocol is
`unimolv2-romol-heavy-atom-mask-v2`, recorded in `encoder-v2.json` and per-molecule
embedding metadata. Rerunning `embed` rebuilds obsolete embeddings without
repeating xTB. Assembly rejects outdated feature caches.

Rendering defaults: Lorentzian FWHM 10 cm^-1, frequency scale 1.0, grid
400–4000 cm^-1 with 1024 points, unit-peak normalization. These are declared
adaptation choices, not verified original-author preprocessing. Changing them
requires a new cache directory. No rigid modes are removed by sorted-index
truncation: positive-frequency, positive-intensity contributions are rendered;
the significant-negative-frequency QC is applied to the entire xTB spectrum.

All source record indices, targets, metadata and split memberships are retained.
IR harmonic inputs are replaced by xTB spectra. Raman records retain their
original harmonics and receive a dummy atomic feature explicitly marked
inactive; **train/evaluate with `--task exp_ir` only**. This retains compatibility
with the common 45-molecule cohort without calculating unused Raman features.

First test two molecules (the CPU stage can be rerun safely):

```bash
.venv-spec2spec-features/bin/python scripts/harmospec/build_xtb_spec2spec.py \
  --stage xtb --limit-molecules 2 --workers 2
.venv-spec2spec-features/bin/python scripts/harmospec/build_xtb_spec2spec.py \
  --stage embed --limit-molecules 2 --batch-size 2 --device cuda:0
```

Then construct all training/validation/test IR molecules:

```bash
# CPU stage: four concurrent single-thread xTB subprocesses.
.venv-spec2spec-features/bin/python scripts/harmospec/build_xtb_spec2spec.py \
  --stage xtb --workers 4 --xtb-threads 1

# GPU stage: frozen atomic embeddings from the cached optimized coordinates.
.venv-spec2spec-features/bin/python scripts/harmospec/build_xtb_spec2spec.py \
  --stage embed --device cuda:0 --batch-size 8

# Run exactly once after all cache stages finish successfully.
.venv-spec2spec-features/bin/python scripts/harmospec/build_xtb_spec2spec.py \
  --stage assemble
```

Defaults are source `harmospec-v3`, output `harmospec-v3-xtb-spec2spec`, cache
`datasets/harmospec-v3-xtb-spec2spec-cache`. An alternative one-process command
is `--stage all --workers 4 --device cuda:0 --batch-size 8`.

Multi-GPU encoding: run separate processes with the same `--num-shards 4`,
distinct `--shard-index 0/1/2/3` and matching `--device cuda:0/1/2/3` (one
value per command, not the slash notation). CPU `xtb` stage supports the same
sharding options. Each shard is a disjoint slice of the globally sorted unique
IR SMILES. Avoid concurrently running overlapping shard configurations.

Successful molecules are skipped on rerun. Failures are recorded in
`<stage>-shard-<index>-failures.json`; rerun the same stage to retry only missing
outputs. Each xTB retry uses a fresh attempt directory, preventing stale restart
files from contaminating calculations. Assembly refuses incomplete caches and
existing output datasets. It publishes the output directory only on success.
Never delete the existing DFT or independent-SMILES Uni-Mol caches: these new
coordinate-conditioned features have their own cache.

Train with:

```bash
python main.py --train --launch regression --config spec2spec \
  --model spec2spec --ds harmospec-v3-xtb-spec2spec --task exp_ir \
  --seed 42 --device cuda:0
```

Evaluation/benchmark commands above also accept `--ds harmospec-v3-xtb-spec2spec`.
**Omit `regression_eval.py --dft` for this dataset**: its generic harmonic
baseline would otherwise be labeled DFT even though the IR input is now xTB.
Construction-stage timing logs include concurrency, encoder batches and first
use overhead; they are not equivalent to the warm serial deployment benchmark.

Checks: `python scripts/diagnostics/test_xtb_spec2spec.py`. A two-molecule real
xTB smoke test and Uni-Mol coordinate preprocessing succeeded. Actual encoder
GPU inference requires a CUDA-capable session and is not covered by those checks.

## Adapter tests

### Rescue failed xTB molecules

```bash
.venv-spec2spec-features/bin/python scripts/harmospec/rescue_xtb_spec2spec.py \
  --workers 4 --xtb-threads 1 --opt-cycles 2000 --conformers 5 --timeout 3600
```

Reads the original `xtb-shard-0-failures.json` (or `--failures FILE`), skips
successful caches, first continues the latest saved optimized geometry, then
tries up to five deterministic new random-coordinate conformers. Uses
`verytight` optimization followed by a separate Hessian calculation, keeping
the original spectral grid, scale and negative-frequency threshold. A
distance-based connectivity screen rejects evident graph changes (this is not
a full stereochemistry/bond-order validation). Selects the **first passing**
candidate, not a global minimum or an experimental-spectrum-selected geometry.
Does not yet implement displacement along imaginary eigenmodes. Each recovered
cache records its rescue settings, and timestamped reports preserve all errors.
Rerunning skips recovered molecules; remaining cases may require further work.
Offline rescue costs are recorded separately and must not be treated as warm
single-molecule deployment timings. Do not run overlapping rescue jobs.

```bash
python scripts/diagnostics/test_spec2spec.py
```

Tests cover ragged atomic batching, mixed-modality masking, SID, backward pass,
and checkpoint reconstruction. An additional development check loaded identical
weights into upstream SpectralUNet and the adapter network: max absolute forward
difference was zero for masked two-molecule CPU tests at both width32/context16
and the configured width64/context1536 (23,654,337 trainable parameters).
These checks establish implementation consistency, not trained predictive quality.
