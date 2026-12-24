"""Correct Uni-Mol2 atomic export without modifying installed package files.

unimol_tools 0.1.6 treats atomic numbers 1/2 as BOS/EOS during export.
Use the actual atom_mask and encoder states instead. Weights/forward math
are unchanged. Install once on a UniMolRepr before get_repr calls.
"""
import inspect

EXPORT_VERSION = 'unimolv2-romol-heavy-atom-mask-v2'


def molecule_with_xtb_coordinates(smiles, atoms, coordinates):
    """Preserve chemical bonds; the raw atoms/coords Uni-Mol API loses them."""
    from rdkit import Chem
    import numpy as np
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if [a.GetSymbol() for a in mol.GetAtoms()] != list(atoms):
        raise ValueError('SMILES/xTB atom order mismatch')
    coords = np.asarray(coordinates, dtype=float)
    if coords.shape != (len(atoms), 3) or not np.isfinite(coords).all():
        raise ValueError('Invalid xTB coordinates')
    conf = Chem.Conformer(len(atoms))
    for i, xyz in enumerate(coords):
        conf.SetAtomPosition(i, tuple(float(v) for v in xyz))
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    return mol


def install_atomic_export_fix(repr_model):
    model = repr_model.model
    if hasattr(model, '_harmony_atomic_export_handles'):
        return
    signature = inspect.signature(model.forward)
    captured = {}

    def capture_encoder(module, args, output):
        captured['states'] = output[0]

    def correct_export(module, args, kwargs, output):
        states = captured.pop('states', None)
        bound = signature.bind(*args, **kwargs).arguments
        if not bound.get('return_repr') or not bound.get('return_atomic_reprs'):
            return output
        mask = bound['atom_mask'].bool()
        tokens, coords = bound['src_tokens'], bound['src_coord']
        if states is None or states.shape[:2] != (mask.shape[0], mask.shape[1] + 1):
            raise RuntimeError('Unexpected Uni-Mol2 encoder layout; cannot safely export atoms')
        if tokens.shape != mask.shape or coords.shape[:2] != mask.shape:
            raise RuntimeError('Unexpected Uni-Mol2 input layout')
        return dict(cls_repr=states[:, 0],
                    atomic_reprs=[s[1:][m] for s, m in zip(states, mask)],
                    atomic_symbol=[t[m] for t, m in zip(tokens, mask)],
                    atomic_coords=[c[m] for c, m in zip(coords, mask)])

    model._harmony_atomic_export_handles = (
        model.encoder.register_forward_hook(capture_encoder),
        model.register_forward_hook(correct_export, with_kwargs=True),
    )
