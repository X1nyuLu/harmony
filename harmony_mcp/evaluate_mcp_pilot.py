"""Paired, evaluator-only audit of the frozen MCP CPU pilot."""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from .evaluate_codex_pilot import BENCH, RUN as BASE

RUN = Path('results/codex_astra_xhigh_mcp_cpu_10_v2')
FINAL_SMILES = {
    'Qf5898ee4b0': 'CCCCCCCCCCCCCC#N',
    'Qe615ea638c': 'COc1ccc(OC)c(C=O)c1',
    'Q0b4c1765fc': 'COc1ccc(C(C)=O)c(OC)c1',
    'Q751e5a06fc': 'C=C(C)CCO',
    'Q683a4706f1': 'C=CCc1ccccc1',
}


def main():
    baseline = json.loads((BASE/'evaluation.json').read_text())
    selection = json.loads((RUN/'selection.json').read_text())
    answers = {q: a for a in json.loads((BENCH/'answers.json').read_text()) for q in a['tasks']}
    forward, inverse, errors = [], [], []
    for task in selection['tasks']:
        q = task['task_id']
        events = [json.loads(l) for l in (RUN/q/'events.jsonl').read_text().splitlines()]
        calls = [e['item'] for e in events if e.get('type') == 'item.completed'
                 and e.get('item', {}).get('type') == 'mcp_tool_call']
        errors.extend({'task': q, 'tool': c['tool'], 'error': c.get('error') or c.get('result')}
                      for c in calls if c.get('status') == 'failed')
        jobs = list(dict.fromkeys(c['arguments']['job_id'] for c in calls if c['tool']=='get_job_status'))
        roots = [Path('results/harmony_mcp')/j for j in jobs]
        if task['task_type']=='forward_prediction':
            spectra = [r/'prediction/spectra.csv' for r in roots if (r/'prediction/spectra.csv').exists()]
            assert len(spectra)==1, (q,spectra)
            data = np.genfromtxt(spectra[0], delimiter=',', names=True)
            for modality in task['modalities']:
                target = np.loadtxt(BENCH/'targets'/q/f'{modality}.txt')
                y = np.maximum(np.interp(target[:,0], data['wavenumber_cm1'], data[f'predicted_{modality}_condition_1']),0)
                t = target[:,1]
                old = next(r for r in baseline['forward'] if r['task']==q and r['modality']==modality)
                cosine = float(y@t/(np.linalg.norm(y)*np.linalg.norm(t)))
                forward.append({'task':q,'modality':modality,'smiles':answers[q]['smiles'],
                    'baseline_cosine':old['full_grid_zero_outside']['cosine'],
                    'mcp_cosine':cosine,'gain':cosine-old['full_grid_zero_outside']['cosine'],
                    'mcp_pearson':float(np.corrcoef(y,t)[0,1]),'source':str(spectra[0])})
        else:
            key = Chem.MolToInchiKey(Chem.MolFromSmiles(FINAL_SMILES[q]))
            target = Chem.MolToInchiKey(Chem.MolFromSmiles(answers[q]['smiles']))
            proposals = []
            for r in roots:
                f=r/'proposal/report.json'
                if not f.exists():continue
                d=json.loads(f.read_text());ks=[c['inchikey'] for c in d['candidates']]
                proposals.append({'job':r.name,'candidate_count':len(ks),
                    'top1_correct':bool(ks) and ks[0].split('-')[0]==target.split('-')[0],
                    'contains_target':any(k.split('-')[0]==target.split('-')[0] for k in ks)})
            inverse.append({'task':q,'final_smiles':FINAL_SMILES[q],'target_smiles':answers[q]['smiles'],
                'top1_full_inchikey':key==target,'top1_connectivity':key.split('-')[0]==target.split('-')[0],
                'baseline_top1':next(r['top1_connectivity'] for r in baseline['inverse'] if r['task']==q),
                'proposal_calls':proposals})
    timing={}
    for label, root in [('baseline',BASE),('mcp_cpu',RUN)]:
        states=json.loads((root/'status.json').read_text())
        timing[label]={k:float(np.mean([states[t['task_id']]['elapsed_seconds'] for t in selection['tasks'] if t['task_type']==k]))
                       for k in ['forward_prediction','structure_proposal']}
        timing[label]['sum_task_seconds']=sum(s['elapsed_seconds'] for s in states.values())
    means={m:{k:float(np.mean([r[k] for r in forward if r['modality']==m]))
              for k in ['baseline_cosine','mcp_cosine','gain']} for m in ['ir','raman']}
    report={'forward':forward,'inverse':inverse,'means':means,'timing':timing,
            'failed_tool_calls':errors,'caveats':['Five inverse molecules only; not population accuracy.',
            'Baseline local-code versus MCP-only CPU: not an interface-only ablation.',
            'MCP final answers did not deliver requested standalone TXT files.',
            'Additional agent candidates and varying beam sizes preclude attributing all gains to reranking alone.']}
    (RUN/'evaluation_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='failed_tool_calls'},ensure_ascii=False,indent=2))
    print('Failed tool calls:',len(errors))


if __name__=='__main__':
    main()
