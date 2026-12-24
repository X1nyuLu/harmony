# BLEU peptide projection

`bleu_projection.py` is a postprocessor, not a learned model or chemistry repair
algorithm. It preserves recognized standard linear peptides, and maps other
outputs to one nearest library SMILES by token-level BLEU. It never passes the
evaluation target to the projector.

The default independent library enumerates all 20 standard amino acids at
lengths 2–4 (168,400 sequences), with free termini and no modifications. Both
library and parsable hypotheses use canonical, non-isomeric Kekule SMILES.
Invalid hypotheses are tokenized directly. BLEU-4 uses add-one smoothing on
all four precisions and the usual brevity penalty; generated text is the
hypothesis and library text is the reference. Ties use library order.

Valid standard peptides outside the library length range are also preserved.
Single amino acids, modified/cyclic peptides, salts and nonstandard residues
are outside this policy. Empty outputs remain unresolved.

Run from the HARMONY root, using the local RDKit environment:

```bash
"${HARMONY_VIB2MOL_PYTHON:-.venv-vib2mol-v1/bin/python}" -m scripts.peptide.bleu_projection \
  --build-library --library datasets/peptide-bleu/standard_2to4.jsonl

"${HARMONY_VIB2MOL_PYTHON:-.venv-vib2mol-v1/bin/python}" -m scripts.peptide.bleu_projection \
  --library datasets/peptide-bleu/standard_2to4.jsonl \
  --input ../vib2mol-v1/results/peptide_validation/2026-10-14-06-12-25-479764/no_formula_candidates.jsonl \
  --output results/peptide_bleu/no_formula_repeat
```

Do not reuse an interrupted/partial library. Existing libraries and output
folders are not overwritten. `records.jsonl` records original/replacement
SMILES, reasons, sequence and BLEU. `summary.json` compares both sides under
the same canonical achiral identity and valid-candidate deduplication policy.
This comparator is not the native evaluator's padded-slot metric. Formula
filtering is NOT performed, even when the input was generated with formula
conditioning. Raw beam strings are required: a placeholder such as `*` loses
the invalid SMILES and cannot support meaningful lexical correction.

Report raw and projected accuracy separately: syntactic validity becoming
100% is a construction guarantee, not evidence of correct sequencing. The
test cohort is not filtered for pretrained-model overlap by this script.
