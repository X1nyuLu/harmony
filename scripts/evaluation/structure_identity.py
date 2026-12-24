"""Evaluator-only molecular identity with reference-aware E/Z scoring.

Only unlabelled double-bond stereochemistry is a wildcard. Tetrahedral
stereochemistry, charge, isotope and all reference-labelled E/Z constraints
remain subject to standard full-InChIKey comparison. This is not a candidate
deduplication rule and must not be used to change generation or ranking.
"""

from functools import lru_cache

from rdkit import Chem


# A partially labelled InChI stereo layer (e.g. /b3-2+,6-5?) can yield
# STEREOANY for the '?' bond. An absent layer typically yields STEREONONE.
_UNSPECIFIED_EZ = (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)

IDENTITY_POLICY = "reference-aware-ez-v1"
IDENTITY_DESCRIPTION = (
    "Full standard InChIKey after ignoring predicted double-bond stereo only "
    "where the reference leaves it unspecified; retain reference-labelled "
    "E/Z, tetrahedral stereo, charge and isotopes"
)


@lru_cache(maxsize=32768)
def identity_scores(prediction, reference):
    """Return strict, reference-aware E/Z and connectivity matches.

    Standard InChI normalization preserves the existing evaluator's tautomer
    policy. Atom mappings locate unlabelled reference double bonds even when
    SMILES atom order differs. Candidate selection is never changed.
    """
    predicted = Chem.MolFromSmiles(prediction) if prediction else None
    target = Chem.MolFromSmiles(reference) if reference else None
    if target is None:
        raise ValueError(f"Invalid reference SMILES: {reference!r}")
    if predicted is None:
        return False, False, False
    predicted_inchi = Chem.MolToInchi(predicted)
    target_inchi = Chem.MolToInchi(target)
    if not predicted_inchi or not target_inchi:
        raise ValueError("Standard InChI conversion failed")
    predicted_key = Chem.InchiToInchiKey(predicted_inchi)
    target_key = Chem.InchiToInchiKey(target_inchi)
    strict = predicted_key == target_key
    connectivity = predicted_key.split("-")[0] == target_key.split("-")[0]
    if strict or not connectivity:
        return strict, strict, connectivity

    predicted = Chem.MolFromInchi(predicted_inchi)
    target = Chem.MolFromInchi(target_inchi)
    if predicted is None or target is None:
        raise ValueError("Cannot reconstruct standardized InChI graph")
    if predicted.GetNumAtoms() != target.GetNumAtoms():
        return strict, False, connectivity
    # Only predicted E/Z can be relaxed. With no such labels, graph mappings
    # cannot change the failed full-key match (e.g. tetrahedral-only differences).
    # Avoid enumerating thousands of equivalent mappings in symmetric molecules.
    if not any(bond.GetBondType() == Chem.BondType.DOUBLE
               and bond.GetStereo() not in _UNSPECIFIED_EZ
               for bond in predicted.GetBonds()):
        return strict, False, connectivity
    unlabelled = [bond for bond in target.GetBonds()
                  if bond.GetBondType() == Chem.BondType.DOUBLE
                  and bond.GetStereo() in _UNSPECIFIED_EZ]
    if not unlabelled:
        return strict, False, connectivity
    query = Chem.Mol(target)
    Chem.RemoveStereochemistry(query)
    mappings = predicted.GetSubstructMatches(
        query, useChirality=False, uniquify=False, maxMatches=4097,
    )
    if len(mappings) == 4097:
        raise ValueError("Ambiguous identity mapping exceeds 4096; manual audit required")
    for mapping in mappings:
        masked = Chem.Mol(predicted)
        # Directional single-bond flags must not recreate the removed E/Z.
        for bond in masked.GetBonds():
            bond.SetBondDir(Chem.BondDir.NONE)
        for bond in unlabelled:
            mapped = masked.GetBondBetweenAtoms(
                mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()],
            )
            mapped.SetStereo(Chem.BondStereo.STEREONONE)
        if Chem.MolToInchiKey(masked) == target_key:
            return strict, True, connectivity
    return strict, False, connectivity
