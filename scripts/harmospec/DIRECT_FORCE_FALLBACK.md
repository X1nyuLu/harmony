# FullML: direct-force relaxation with gradient fallback

The primary cache remains immutable. Assembly reads a separately signed
gradient-force cache only for molecules with a recorded primary failure.
No missing spectrum is replaced with zeros or a DFT harmonic spectrum.

```bash
bash scripts/harmospec/build_direct_force_test.sh \
  --splits train val test \
  --output-ds harmospec-v3-eqv3-fullml-direct-force \
  --assemble-only \
  --gradient-fallback-cache datasets/harmospec-v3-eqv3-fullml-cache

python scripts/harmospec/validate_dataset.py \
  --dataset datasets/harmospec-v3-eqv3-fullml-direct-force
```

Assembly verifies molecule identity, each cache's original signature, common
frequency checkpoints/rendering settings, fallback convergence, and finite
fallback spectra. It preserves experimental targets, record order and splits.
Existing output LMDBs are not overwritten by default.

Every record includes `eqv3_force_source` (`direct` or `gradient_fallback`).
Fallback records also include `eqv3_force_fallback_reason`. These provenance
fields are not experimental metadata and must not be encoded as model inputs.
`full_ml_manifest.json` records both pipeline configurations and fallback keys.

This is a fully learned workflow, but not an entirely autograd-free workflow.
Report direct-only coverage separately. Reusing historical caches is valid
for assembling training data, not for measuring deployment latency: latency
must include failed direct attempts and any subsequent gradient fallback.
Force convergence is not certification of a local minimum or molecular identity
preservation during relaxation; the existing FullML spectral protocol is retained.
