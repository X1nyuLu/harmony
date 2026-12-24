# Vib2Mol–HARMONY inference bridge

This package now contains **inference/evaluation adapters only**. Production
Vib2Mol pretraining and NIST/SDBS fine-tuning use `../vib2mol-v1`, its native
trainers, tokenizers and checkpoints. Do not use the former local four-stage,
step-based training commands for the current experiments.

The package name remains `vib2mol_harmony` so existing candidate-export,
pool-merging and forward-reranking commands keep working. No decoding,
formula filtering, matching scores, smoothing or molecular-identity rules
were changed as part of this reorganization.

## Active code

| Module | Responsibility |
| --- | --- |
| `legacy_sdbs_rerank.py` | SDBS native candidate export, matching reranking, checkpoint-pool merging and forward verification |
| `legacy_nist_export.py` | Native NIST candidate export and matching results |
| `legacy_native_inference.py` | Observe the sibling v1's actual `infer_lm.py` pipeline without replacing its decoding/ranking algorithm |
| `legacy_clean_rerank.py` | Clean-cohort HARMONY verification with recovered per-modality metadata |
| `legacy_specgnn_rerank.py` | SpecGNN verification on the same frozen candidates |
| `rerank.py` | Shared HARMONY/SpecGNN scorers and paired summaries; no training model imports or training CLI |
| `utils.py` | Repository path, checksums and the preserved connectivity-identity helper |
| `sweep_legacy_*_beam.py`, `sdbs_factorial_999.py` | Candidate-generation sweeps and fixed-checkpoint comparisons |
| `tests/` | CPU contract tests of the active bridge |

The native v1 generator requires its own compatible environment. The candidate
export adapters use that environment and resolve the sibling repository
explicitly. Forward HARMONY inference uses this repository's Stage-A/Stage-B
implementations and checkpoint paths.

Existing entry points remain available, for example:

```bash
.venv-vib2mol-v1/bin/python -m vib2mol_harmony.legacy_sdbs_rerank --help
.venv-vib2mol-v1/bin/python -m vib2mol_harmony.legacy_nist_export --help
.venv-vib2mol-v1/bin/python -m vib2mol_harmony.legacy_clean_rerank --help
.venv-vib2mol-v1/bin/python -m vib2mol_harmony.legacy_specgnn_rerank --help

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-vib2mol-v1/bin/python -m pytest \
  vib2mol_harmony/tests -q
```

For current NIST controls see
[`test_legacy_nist_pseudo.sh`](../scripts/harmospec/test_legacy_nist_pseudo.sh).
Choose checkpoints and cohort settings explicitly; reorganization is not
permission to replace old experiments with different weights. Source-code
fingerprints have changed, so an old strict output manifest may reject a new
execution: keep its completed results and choose a new output directory rather
than editing recorded hashes or weakening provenance validation.

## Training and MCP boundaries

- **Vib2Mol training:** `../vib2mol-v1`.
- **Pseudo-spectrum production and forward verification:** HARMONY's
  `scripts/harmospec/` and this bridge.
- **Agent tools:** `harmony_mcp/`. Its inverse worker directly loads the
  sibling v1's inference helpers and generator; it does not import this
  package's retired training implementation.

See [inverse integration](../documentation/INVERSE.md) for setup. Historical training code, private cohorts and checkpoint pools are excluded from this release.
