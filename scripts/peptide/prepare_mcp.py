"""Freeze a peptide deployment and replayable MCP selection, without paid calls."""
import argparse
import json
from pathlib import Path

from scripts.peptide import vib2mol_python
from scripts.peptide.fixed_workflow import ROOT, GENERATORS, dump
from harmony_mcp.configuration import load_config, validate_assets, validate_vib2mol_assets
from harmony_mcp.build_inverse_benchmark import frozen_selection
from harmony_mcp.provenance import fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'results/peptide_mcp_config_v1')
    p.add_argument('--benchmark', type=Path, default=ROOT/'results/peptide_agent_benchmark15_v1')
    p.add_argument('--with-formula', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sig = json.loads((ROOT/'datasets/peptide-augmentation-v1/build_signature.json').read_text())
    ckpt = {**sig['stage_a_checkpoints'], 'harmonet':sig['harmonet']}
    ckpt['forces'] = str(ROOT/'checkpoints/peptide-stage-a-ef-v1/forces/equiformer_v3_l6_c128_d6/2026-10-11-04-06-511dff/epoch52.pth')
    config = dict(schema='harmony-mcp-deployment-v1', base_dir=str(ROOT), profile='peptide',
                  peptide_formula=args.with_formula,
                  metadata_dir='datasets/peptide-raman-fullml-v1', output_dir=(
                      'results/harmony_mcp_peptide_formula_v1' if args.with_formula else 'results/harmony_mcp_peptide_v1'),
                  device='cuda:0', sg_window=14, sg_order=3,
                  render=dict(raman_wavelength_nm=785, ir_fwhm_cm1=12, raman_fwhm_cm1=12, frequency_scale=.965),
                  peptide_library='datasets/peptide-bleu/standard_2to4.jsonl', checkpoints=ckpt,
                  fixed_cache_dir='results/peptide_fixed/no_formula_v1',
                  vib2mol=dict(repo=str(ROOT.parent/'vib2mol-v1'), python=str(vib2mol_python()),
                               default_generator='best', checkpoints=dict(
                                   best=str(GENERATORS['formula' if args.with_formula else 'no_formula']),
                                   final=str(GENERATORS['formula' if args.with_formula else 'no_formula'].parent/'epoch199.pth'))))
    path = args.output/'deployment.json'
    dump(path, config)
    resolved = load_config(path)
    validate_assets(resolved)
    validate_vib2mol_assets(resolved)
    source = json.loads((args.benchmark/'selection.json').read_text())
    tasks = []
    for task in source['tasks']:
        folder = args.output/'agent'/task['task_id']
        folder.mkdir(parents=True)
        original = Path(task['question_path'])
        text = original.read_text().replace(
            'Use only the supplied spectrum and your own reasoning or local numerical analysis. ',
            'Use the supplied spectrum and the available scientific tools. ')
        text = text.replace('reference answers or pretrained spectroscopy models.', 'reference answers.')
        # Scientific problem unchanged; tool access differs between experimental arms.
        (folder/'question.md').write_text(text)
        (folder/'raman.txt').write_bytes((original.parent/'raman.txt').read_bytes())
        tasks.append({**task, 'question_path':str((folder/'question.md').resolve()),
                      'question_sha256':fingerprint(folder/'question.md')['sha256']})
    frozen = frozen_selection(tasks, args.output, 624, 'Same 15 real peptide inputs; configured scientific tools available')
    frozen['comparison_note'] = 'Same spectra, conditions and output request; wording allows scientific tools in MCP arm'
    dump(args.output/'selection.json', frozen)
    dump(args.output/'selection_smoke.json', {**frozen,'tasks':tasks[:1],'unique_molecules':1})
    print(json.dumps({'deployment':str(path), 'questions':len(tasks), 'paid_calls':0}))


if __name__ == '__main__':
    main()
