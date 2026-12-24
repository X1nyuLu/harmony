# VB-Mols Gaussian archives → HarmoNet → Vib2Mol

Run in HARMONY. Source datasets and the sibling repository are read-only.
The legacy VB-Mols LMDB contains rendered spectra, not the required tensors.
`extract_vbmols_harmonic.py` resolves its filenames against the QM9/ZINC source
labels and extracts Hessian, DipoleDeriv and PolarDeriv from Gaussian archives.
It does **not** feed legacy broadened spectra to HarmoNet or silently fall back
to them when extraction fails.

## 1. Smoke extraction

```bash
python scripts/harmospec/extract_vbmols_harmonic.py \
  --output datasets/vbmols_g16_pilot \
  --limit-molecules 100 --max-records 1000 --save-tensors
```

Inspect `manifest.json` and `failures.json`. The success limit counts extracted
molecules; the scan cap includes failures. The default source is
`../vib2mol-v1/datasets/vibench/mols`, and the Gaussian root is
`datasets/gaussian`.
Use `--legacy-root` / `--hpc-root` to change locations.
Default label families are `qm9 zinc_v1`; `--families qm9 zinc_v1 zinc_v2`
also loads the very large ZINC-v2 index when needed.

## 2. Full extraction

```bash
python -u scripts/harmospec/extract_vbmols_harmonic.py \
  --output datasets/vbmols_g16_harmonic --save-tensors
```

The optional `--save-tensors` writes per-log compressed NPZ files with geometry,
Hessian, response derivatives and modes. Omit it to save disk space; tensors
are still extracted and used to render spectra. Original split/index, log path,
SHA256 and Gaussian archive header are retained as provenance in the LMDB.
Identity checks use source-label connectivity and archive elemental composition;
they are not a full geometry-to-bond-graph validation.

Rendering: rigid-projected internal modes, frequency factor 0.965,
400–4000 cm⁻¹ / 1024 points, Lorentzian sigma 20 (IR) / 12 (Raman),
532-nm Raman conversion, nonnegative peak normalization. Nonpositive/nonfinite
mode omissions are counted; successful extraction does not certify a minimum.
Missing archives/derivatives or ambiguous identity mappings are excluded and
reported. Different Gaussian theory levels may introduce domain shift relative
to HarmoNet's training inputs; extraction does not remove this difference.

## 3. Forward inference

First test with `--limit-molecules 100`, a separate output directory, and the
pilot source. For full generation:

```bash
python -u scripts/harmospec/build_pseudo_experimental.py \
  --source datasets/vbmols_g16_harmonic \
  --source-kind g16-extracted --name-prefix vbmols \
  --output datasets/vbmols_pseudo_full \
  --batch-size 32 --device cuda:0
```

The audited DFT-input HarmoNet checkpoint is used, not the FullML checkpoint.
Metadata defaults to unknown; outputs must not be labelled gas/liquid spectra
without an explicit condition. SG defaults off. See
`README_pseudo_experimental.md` for metadata and SG arguments.

Four paired Vib2Mol datasets are emitted: `vbmols_dft_ir`, `vbmols_pseudo_ir`,
`vbmols_dft_raman`, `vbmols_pseudo_raman`, each with `{name}_{train,eval,test}.lmdb`.
Real HarmoSpec val/test connectivity identities are excluded, remaining
molecules deduplicated, and synthetic splits assigned by the same seeded hash
as QMe14S. **The original VB-Mols splits are retained as provenance, not used
as the synthetic split policy.** This supports real evaluation on HarmoSpec;
it is not a leakage audit for the old Vib2Mol NIST/SDBS test splits.

Existing output directories are refused. Neither step currently resumes a
partial export. A final manifest is required before using an output; inspect
failure and exclusion counts. Do not combine QMe14S and VB-Mols blindly: use
cross-source molecule deduplication and the common held-out exclusion policy.
