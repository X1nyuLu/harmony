"""Exercise partial-grid submission and real cached forward verification."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from . import backend, proposal, verification
from .configuration import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'results/peptide_mcp_config_v2/deployment.json'


@pytest.mark.skipif(not CONFIG.exists(), reason='local peptide experiment assets required')
def test_partial_raman_request_and_fixed_cached_scores(tmp_path):
    config = load_config(CONFIG)
    task = json.loads((ROOT/'results/peptide_fixed/no_formula_v1/tasks.json').read_text())[0]
    observed = np.load(ROOT/'results/peptide_fixed/no_formula_v1/observed.npz')
    mask = observed['mask'][0].astype(bool)
    path = tmp_path/'raman.txt'
    np.savetxt(path, np.column_stack([np.linspace(400,4000,1024)[mask], observed['raman'][0][mask]]))
    assert np.loadtxt(path)[-1,0] < 4000
    with patch.object(backend,'JOBS',tmp_path), patch.object(proposal,'load_config',return_value=config), \
            patch.object(proposal.subprocess,'Popen'):
        result = proposal.propose_structures({'raman':{'path':str(path)}},device='cpu')
        request = json.loads((tmp_path/result['job_id']/'request.json').read_text())
        assert request['formula'] is None
        assert request['peptide_profile']['library'] == config['peptide_library']
        assert request['checkpoint'].endswith('epoch85_acc49.pth')
        with pytest.raises(ValueError, match='without formula'):
            proposal.propose_structures({'raman':{'path':str(path)}}, formula='C2H6O',device='cpu')
    with patch.object(backend,'JOBS',tmp_path), patch.object(verification,'load_config',return_value=config), \
            patch.object(verification.subprocess,'Popen'):
        result = verification.submit_candidate_verification({'raman':{'path':str(path)}},
                      [task['target']], metadata=task['metadata'], device='cpu')
    # The real cached spectrum should avoid all neural computation and match fixed scoring.
    with patch.object(verification.subprocess,'run',side_effect=AssertionError('Cache was not reused')):
        verification.run(tmp_path/result['job_id'])
    report = json.loads((tmp_path/result['job_id']/'verification/report.json').read_text())
    fixed = json.loads((ROOT/'results/peptide_fixed/no_formula_v1/reranked_records.json').read_text())[0]
    score = next(c['score'] for c in fixed['ranked'] if c['smiles']==task['target'])
    assert report['complete']
    assert report['ranking'][0]['score'] == pytest.approx(score, abs=1e-5)


@pytest.mark.skipif(not (ROOT/'results/peptide_mcp_formula_config_v1/deployment.json').exists(),
                    reason='local formula experiment assets required')
def test_formula_profile_requires_and_freezes_formula(tmp_path):
    config = load_config(ROOT/'results/peptide_mcp_formula_config_v1/deployment.json')
    path = tmp_path/'raman.txt'
    np.savetxt(path, [[400,1],[403.51906158,2],[407.03812317,1]])
    with patch.object(backend,'JOBS',tmp_path), patch.object(proposal,'load_config',return_value=config), \
            patch.object(proposal.subprocess,'Popen'):
        with pytest.raises(ValueError,match='requires formula'):
            proposal.propose_structures({'raman':{'path':str(path)}},device='cpu')
        submitted = proposal.propose_structures({'raman':{'path':str(path)}},
                                               formula='C12H16N2O3S',device='cpu')
    request = json.loads((tmp_path/submitted['job_id']/'request.json').read_text())
    assert request['formula'] == 'C12H16N2O3S'
    assert request['checkpoint'].endswith('epoch155_acc45.pth')
