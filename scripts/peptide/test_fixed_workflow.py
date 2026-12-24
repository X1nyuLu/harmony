import numpy as np
import pytest

from scripts.peptide.fixed_workflow import cosine, filter_formula


def test_masked_raman_cosine():
    assert cosine([1,2,999], [1,2,0], [True,True,False]) == pytest.approx(1.)
    assert cosine([1,0], [0,1], [True,True]) == pytest.approx(0.)
    with pytest.raises(ValueError):
        cosine([0,0], [1,2], [True,True])
    with pytest.raises(ValueError):
        cosine([1,2], [1,2], [True,False])
    with pytest.raises(ValueError):
        cosine([1,np.nan], [1,2], [True,True])


def test_post_projection_formula_filter():
    cf = 'NC(CS)C(=O)NC(CC1=CC=CC=C1)C(=O)O'
    cff = 'NC(CS)C(=O)NC(CC1=CC=CC=C1)C(=O)NC(CC1=CC=CC=C1)C(=O)O'
    assert filter_formula([cff,cf], 'C12H16N2O3S') == [cf]
    assert filter_formula([cff], 'C12H16N2O3S') == []
