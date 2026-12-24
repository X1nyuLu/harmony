"""Sensitivity checks for chemical-insights figure; no model inference."""
from pathlib import Path
import pickle
import lmdb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'publication/generated/harmonet_family_audit'
members=pd.read_csv(ROOT/'publication/generated/functional_group_audit/per_record.csv').set_index('index')
preds={name:np.load(OUT/f'{name}_predictions.npz')['prediction'] for name in ['GM','GTM']}
history=pd.read_csv(OUT/'historical_score_check.csv')
flagged=set(history.loc[history.difference.abs()>.001,'index'])
env=lmdb.open(str(ROOT/'datasets/harmospec-v3/test.lmdb'),subdir=False,readonly=True,lock=False)
x=np.linspace(400,4000,1024)
rows=[]
with env.begin() as txn:
    for i in range(len(members)):
        r=pickle.loads(txn.get(str(i).encode()))
        mask=np.asarray(r['valid_mask'],bool)&np.isfinite(r['experimental_spectrum'])
        curves=[]
        for raw in [r['experimental_spectrum'],preds['GM'][i],preds['GTM'][i]]:
            y=np.maximum(raw.astype(float),0);y-=y[mask].min();y/=max(y[mask].max(),1e-12);curves.append(y)
        for lo,hi in [(400,800),(800,1200),(1200,1500),(1500,1800),(1800,2500),(2500,2800),(2800,3200),(3200,4000)]:
            w=(x>=lo)&((x<=hi) if hi==4000 else (x<hi));v=w&mask
            if v.sum()/w.sum()<.9:continue
            scores=[]
            for y in curves[1:]:
                den=np.linalg.norm(y[v])*np.linalg.norm(curves[0][v])
                scores.append(y[v]@curves[0][v]/den if den>1e-12 else np.nan)
            if not np.isfinite(scores).all():continue
            rows.append(dict(index=i,molecule_id=r['molecule_id'],modality=r['modality'],phase=r['sample_phase'],
                             band=f'{lo}-{hi}',peak=curves[0][v].max(),gain=scores[1]-scores[0],flagged=i in flagged))
env.close()
data=pd.DataFrame(rows).merge(members[['Halogen','Aromatic ring','Ester']],left_on='index',right_index=True)
summaries=[]
for threshold in [.02,.05,.1]:
    for exclude in [False,True]:
        subset=data[data.peak>=threshold]
        if exclude:subset=subset[~subset.flagged]
        for modality in ['ir','raman']:
            for group in ['All','Halogen','Aromatic ring','Ester']:
                s=subset[subset.modality==modality]
                if group!='All':s=s[s[group]]
                for band,f in s.groupby('band',sort=False):
                    mol=f.groupby('molecule_id').gain.mean()
                    summaries.append(dict(threshold=threshold,exclude_discrepant=exclude,modality=modality,group=group,
                                          band=band,molecules=len(mol),gain=mol.mean()))
pd.DataFrame(summaries).to_csv(OUT/'threshold_sensitivity.csv',index=False)
history[history['index'].isin(flagged)].to_csv(OUT/'discrepant_records.csv',index=False)
print(f'Flagged {len(flagged)} records with any historical discrepancy >0.1 percentage point.')
s=pd.DataFrame(summaries)
print(s[(s.group=='All')&s.band.isin(['400-800','800-1200','2800-3200','3200-4000'])&~s.exclude_discrepant].to_string(index=False))
