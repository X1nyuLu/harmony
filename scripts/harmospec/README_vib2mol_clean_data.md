# Clean HarmoSpec-v3 experimental spectra for Vib2Mol

Source: HARMONY `datasets/harmospec-v3`, cleaned NIST/SDBS experimental
records. This is a new export, not a replacement of any original NIST/SDBS LMDB.
Original train/val/test membership is retained; `val` is named `eval` for Vib2Mol.
Each modality remains separate, with no fabricated IR/Raman pairing.

## Choose the correct dataset

- `harmospec_v3_ir`, `harmospec_v3_raman`: ALL original records, including
  incomplete spectral coverage. Original `experimental_spectrum`, `valid_mask`,
  scientific metadata, availability flags, IDs, harmonic reference and other
  source fields are retained. `ir`/`raman` aliases preserve the source measured
  values. **Not safe to train with the current mask-unaware Vib2Mol encoder**.
- `harmospec_v3_complete_ir`, `harmospec_v3_complete_raman`: only finite,
  nonempty spectra with all 1024 bins measured. Suitable for the current loader;
  the modality alias is nonnegative peak-normalized, while the original
  experimental spectrum is also retained unchanged.

`source_record_index`, `source_split` and `experimental_id` trace records back
to HarmoSpec. New LMDB indices are consecutive after modality/filter selection.
Original metadata is retained both at the top level and in a convenience
`metadata` dictionary. The current Vib2Mol loader ignores it: metadata export
alone does NOT enable AdaLN. Likewise, unknown phase is not a gas label.

Grid: 400–4000 cm−1, 1024 points. Splits have no shared connectivity identities
in the audit. Counts and exclusions are in `manifest.json` / `exclusions.json`.
Do not compare this filtered test subset's metric directly with old NIST/SDBS
test metrics or with the full HarmoSpec test set without a paired cohort audit.

From Vib2Mol, using its training environment:

```bash
python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds harmospec_v3_complete_ir --task ir-kekule_smiles --seed 624 --device cuda:0

python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds harmospec_v3_complete_raman --task raman-kekule_smiles --seed 624 --device cuda:0
```

These start alignment training, not the later generation stage. Metadata AdaLN
and support for missing-bin masks remain separate implementation tasks.
