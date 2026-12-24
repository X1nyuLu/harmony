"""Compare 2D peptide drawings and the actual harmonic-input conformers for Fig. 5F.

Writes review variants only; the canonical manuscript figure is not replaced.
Coordinates are taken from the exact Gaussian logs recorded in the SI run.
"""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import Chem

from publication.plotting import fig05_inverse_enablement as fig5
from publication.plotting.style import create_panel_grid, add_panel_label
from utils.g16_vibration import parse_g16_frequency_log
from publication.plotting.peptide_display import draw_peptide_structure

OUTPUT = ROOT / 'publication/generated/peptide_structure_options'
NAMES = {'CY': 'Cys–Tyr', 'YYF': 'Tyr–Tyr–Phe'}
ATOM_COLORS = {1: '#eeeeee', 6: '#757575', 7: '#527c9e', 8: '#bf5365', 16: '#c49745'}
INSETS = [(0.49, 0.51, 0.49, 0.29), (0.49, 0.055, 0.49, 0.29)]


def load_structures(cases):
    with (fig5.PEPTIDE_RESULTS / 'coverage.csv').open() as handle:
        coverage = list(csv.DictReader(handle))
    structures, audit = {}, {}
    for case in cases:
        sequence = case['sequence']
        records = [r for r in coverage if r['sequence'] == sequence and r['status'] == 'usable']
        if len(records) != 1:
            raise ValueError(f'Ambiguous geometry provenance: {sequence}')
        path = Path(records[0]['g16_log'])
        vibration = parse_g16_frequency_log(path)
        molecule = Chem.MolFromSequence(sequence)
        numbers = vibration['atomic_numbers']
        expected = sorted(a.GetAtomicNum() for a in Chem.AddHs(molecule).GetAtoms())
        if sorted(numbers.tolist()) != expected:
            raise ValueError(f'Geometry composition differs from sequence: {sequence}')
        structures[sequence] = dict(molecule=molecule, numbers=numbers,
                                    coordinates=vibration['coordinates'].astype(float))
        audit[sequence] = dict(gaussian_log=str(path), log_sha256=fig5.sha256(path),
                               smiles=Chem.MolToSmiles(molecule),
                               geometry='Gaussian frequency-log coordinates used by SI harmonic input',
                               display='Rigid PCA orientation only; no geometry regeneration or optimization')
    return structures, audit


def draw_3d(axis, structure):
    numbers = structure['numbers']
    positions = structure['coordinates'].copy()
    radii = np.array([Chem.GetPeriodicTable().GetRcovalent(int(z)) for z in numbers])
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    bonds = np.argwhere(np.triu((distances > .4) & (distances < 1.2 * (radii[:, None] + radii[None, :])), 1))
    # Hide C-bound hydrogens; preserve polar hydrogens without asserting hydrogen bonds.
    visible = numbers != 1
    for i, j in bonds:
        if numbers[i] == 1 and numbers[j] in (7, 8, 16): visible[i] = True
        if numbers[j] == 1 and numbers[i] in (7, 8, 16): visible[j] = True
    positions -= positions[numbers != 1].mean(axis=0)
    _, _, rotation = np.linalg.svd(positions[numbers != 1], full_matrices=False)
    if np.linalg.det(rotation) < 0:
        rotation[-1] *= -1
    positions = positions @ rotation.T
    for i, j in bonds:
        if visible[i] and visible[j]:
            axis.plot(*positions[[i, j]].T, color='#888888', lw=2.2, solid_capstyle='round')
    shown = positions[visible]
    axis.scatter(*shown.T, s=[18 if z == 1 else 65 for z in numbers[visible]],
                 c=[ATOM_COLORS.get(int(z), '#888888') for z in numbers[visible]],
                 edgecolors='white', linewidths=.3, depthshade=True)
    spans = np.ptp(shown, axis=0) + 1
    centers = (shown.max(axis=0) + shown.min(axis=0))/2
    for setter, center, span in zip((axis.set_xlim, axis.set_ylim, axis.set_zlim), centers, spans):
        setter(center-span/2, center+span/2)
    axis.set_box_aspect(spans, zoom=.95)
    axis.set_proj_type('ortho')
    axis.view_init(elev=45, azim=-85)
    axis.set_axis_off()
    axis.patch.set_alpha(0)


def add_structures(axis, cases, structures, style):
    for child in list(axis.child_axes):
        child.remove()
    for case, bounds in zip(cases, INSETS):
        inset = axis.inset_axes(bounds, **({'projection': '3d'} if style == '3d' else {}))
        if style == '3d':
            draw_3d(inset, structures[case['sequence']])
        else:
            draw_peptide_structure(inset, structures[case['sequence']]['molecule'])
    for text in axis.texts:
        for sequence, name in NAMES.items():
            if text.get_text().startswith(sequence + ' ·'):
                text.set_text(text.get_text().replace(sequence + ' ·', name + ' ·'))


def main():
    fig5.RDLogger.DisableLog('rdApp.*')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fonts = fig5.apply_main_figure_style(ROOT)
    inputs = fig5.load_main_inputs()
    if inputs['peptide_audit'].get('dataset') == 'datasets/peptide-raman-fullml-v1':
        raise ValueError('These previews use historical Gaussian conformers. The current figure uses Full-ML inputs; resolve its learned geometries before creating new 3D previews.')
    cases = inputs['peptide_cases']
    structures, audit = load_structures(cases)
    for style in ('2d', '3d'):
        figure, grid = create_panel_grid(1, 1, row_heights=[4.5])
        axis = figure.add_subplot(grid[0, 0])
        fig5.plot_peptide_examples(axis, cases, fonts)
        add_structures(axis, cases, structures, style)
        add_panel_label(axis, 'F', inside=True)
        fig5.save_main_figure(figure, OUTPUT / f'panel_f_{style}.png',
                             pdf_path=OUTPUT / f'panel_f_{style}.pdf', panel_labels='F')
        fig5.plt.close(figure)
        figure = fig5.create_final_figure(inputs['comparisons'], inputs['agent'],
                    inputs['reported_rows'], inputs['modality_comparisons'], cases, fonts)
        add_structures(figure.axes[5], cases, structures, style)
        fig5.save_main_figure(figure, OUTPUT / f'fig05_{style}.png',
                             pdf_path=OUTPUT / f'fig05_{style}.pdf', panel_labels='ABCDEF')
        fig5.plt.close(figure)
    (OUTPUT / 'provenance.json').write_text(json.dumps(dict(structures=audit,
        spectra=inputs['peptide_audit'], notes='Identical spectra in both variants; prediction SG settings inherited from Fig. 5. 3D bonds inferred from covalent radii for display only.'), indent=2) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
