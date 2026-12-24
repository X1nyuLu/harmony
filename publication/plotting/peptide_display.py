"""Shared 2D peptide drawing for the main figure and review variants."""
import io
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def draw_peptide_structure(axis, molecule):
    drawer = rdMolDraw2D.MolDraw2DCairo(1000, 480)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.useBWAtomPalette()
    options.bondLineWidth = 2.0
    pattern = Chem.MolFromSmarts('C(=O)N')
    bonds = [molecule.GetBondBetweenAtoms(match[0], match[2]).GetIdx()
             for match in molecule.GetSubstructMatches(pattern)]
    drawer.DrawMolecule(molecule, highlightBonds=bonds,
                        highlightAtoms=[], highlightBondColors={b: (.72, .81, .77) for b in bonds})
    drawer.FinishDrawing()
    axis.imshow(Image.open(io.BytesIO(drawer.GetDrawingText())))
    axis.set_axis_off()
