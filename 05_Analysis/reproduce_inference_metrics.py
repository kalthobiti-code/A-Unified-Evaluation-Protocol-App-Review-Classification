"""Recompute the 81 stored inference evaluation metrics; never call a provider."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
records=[]
for folder,expected in [('02_Zero_Shot',39),('03_Prompting',42)]:
 paths=sorted((R/folder/'outputs').rglob('RESULT_*.xlsx'))
 assert len(paths)==expected,(folder,len(paths))
 for path in paths:
  d=pd.read_excel(path,'Predictions',keep_default_na=False)
  summary=pd.read_excel(path,'Summary');saved=dict(zip(summary.Metric,summary.Value))
  calculated={'Macro-F1':f1_score(d.gold,d.Predicted,average='macro',zero_division=0),'Weighted-F1':f1_score(d.gold,d.Predicted,average='weighted',zero_division=0),'Accuracy':accuracy_score(d.gold,d.Predicted)}
  for k,v in calculated.items():assert abs(v-float(saved[k]))<1e-10,(str(path),k)
  records.append(dict(path=str(path.relative_to(R)),n=len(d),**calculated))
pd.DataFrame(records).to_csv(a.output/'inference_metrics.csv',index=False)
(a.output/'INFERENCE_METRICS_REPORT.json').write_text(json.dumps(dict(status='PASS',evaluations=len(records),scope='Stored predictions and metric exports only; no inference/API calls or historical model revision recovery.'),indent=2))
print('INFERENCE METRICS PASS:',len(records),'stored evaluations.')
