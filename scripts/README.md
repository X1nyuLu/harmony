# Script Layout

Only reproducible command-line workflows belong here. Generated datasets and
one-off exploratory code are excluded.

| Directory | Purpose |
|---|---|
| `harmospec/` | Raw preprocessing, matching, scaffold splitting, schema generation, validation, audits, and DFT-opt/EqV3 or fully learned spectrum LMDB builds |
| `peptide/` | Peptide Raman preprocessing, XYZ generation, Gaussian/experiment LMDB assembly, zero-shot evaluation, and few-shot fine-tuning |
| `conformers/` | Multi-conformer harmonic-spectrum generation and visualization |
| `plotting/` | Reusable diagnostic and exploratory plotting CLIs; formal manuscript plots live in `publication/plotting/` |
| `diagnostics/` | Current contract tests, final seam audit and Figure 3 case-data preparation |
| `evaluation/` | Canonical structure-identity policy and frozen Codex/fixed-workflow comparisons |

Prefer the public entry points `harmospec/pipeline.py`,
`harmospec/audit.py`, and `conformers/visualize.py`. Files or packages whose
names begin with an underscore are shared implementations rather than CLIs.

## Optional research inputs

Run commands from the repository root. These data preparation and benchmark
scripts need external inputs beyond the forward model files. The paths below
refer to files you supply, and can be overridden on the command line.

| Script or workflow | Default input location | Override |
|---|---|---|
| `extract_vbmols_harmonic.py` | `datasets/gaussian/` with label and log directories for each family | `--hpc-root` |
| Gas IR timing and CP2K panel selection | `datasets/gaussian/nist_ir/` | `--nist-dir` |
| `collect_stage_replacement_dft_timing.py` | `datasets/gaussian/experimental_datasets/` with `nist_ir/theo/nist_ir_log/` and `sdbs/sdbs_log/` | `--nist-log-dir`, `--sdbs-log-dir` |
| `match_legacy_sdbs_image_provenance.py` | `../sdbs-scraper/` | `--scraper-root` |
| Peptide sample assembly | `datasets/peptide-dft-supplement/g16_logs/`, then `datasets/gaussian/harmo_pep/harmo_pep_log/` and `datasets/gaussian/peptide/peptide_log/` | Repeat `--g16-dir` in search order |
| Peptide Stage A | `datasets/gaussian/peptide/peptide_log/` | `--log-root` |

The source package omits historical archives. The fixed gas IR panel CSVs
list identifiers and structures for selection and timing comparisons. They
contain no measured intensities.

## Inverse workflows

The inverse benchmarks use a separate `../vib2mol-v1` checkout and its
tokenizers and weights. The default interpreter is
`.venv-vib2mol-v1/bin/python` under HARMONY. To use another environment,
set `HARMONY_VIB2MOL_PYTHON` to its absolute Python executable path. Keep
the virtual environment path even when that executable is a symlink.
`vib2mol_harmony/` provides v1 inference adapters and HARMONY/SpecGNN
verification.

Build the peptide Raman few-shot bundle after Gaussian calculations finish:

```bash
python scripts/peptide/build_dataset.py \
  --output-dir datasets/peptide-raman-finetune-v1
```

## Optional Codex experiments

The Codex experiments send the task prompt and associated inputs to a
configured model service and can incur charges. Use only inputs you are
authorized to share. Scientific inference alone needs no agent model.

Run the benchmark commands in the scientific environment with MCP installed.
Set `HARMONY_AGENT_MODEL` to an available Codex model ID supporting the
batch reasoning effort (`xhigh`). Offline question preparation may leave
this unset. Batch setup records the selected model in `selection.json`.
Replay and resume reject a different model. Keep each run in its own
directory and retain the selection when reporting results. For input
and evaluation details, see the [NIST protocol](evaluation/NIST_INFERRED_METADATA.md).
