"""Export source-row split indices, reconstructing and checking the executed protocol."""
from pathlib import Path
import argparse,ast,json,hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,StratifiedShuffleSplit
from sklearn.utils import resample
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
tree=ast.parse((R/'04_PEFT/code/Experiment_3_PEFT_FineTuning.py').read_text())
ns={'pd':pd,'np':np,'resample':resample}
for name in ['normalize_label','oversample_train']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<pure archived helper>','exec'),ns)
checks=[]
for ds,sub,col in [('f-droid','F-Droid','classification'),('clap','CLAP','category'),('pan','Pan','class')]:
 path=next((R/'01_Datasets'/sub).glob('*'));raw=pd.read_csv(path,keep_default_na=False) if path.suffix=='.csv' else pd.read_excel(path,keep_default_na=False)
 ns['DATASET']=ds
 d=pd.DataFrame(dict(source_row_id=range(len(raw)),text=raw.review.astype(str),label=raw[col].map(ns['normalize_label'])))
 outputs=[p for p in (R/'04_PEFT/outputs').rglob('all_folds_predictions.xlsx') if f'_{ds}/' in p.as_posix()]
 assert len(outputs)==4
 preds=[pd.read_excel(p,keep_default_na=False) for p in outputs]
 seen=[]
 for f,(tr,te) in enumerate(StratifiedKFold(n_splits=10,shuffle=True,random_state=42).split(d.text,d.label),1):
  outer=d.iloc[tr].reset_index(drop=True)
  ti,vi=next(StratifiedShuffleSplit(n_splits=1,test_size=.1,random_state=42).split(outer.text,outer.label))
  train,val,test=outer.iloc[ti],outer.iloc[vi],d.iloc[te]
  os=ns['oversample_train'](train,label_col='label',random_state=42+f)
  assert not set(train.source_row_id)&set(val.source_row_id)
  assert not (set(train.source_row_id)|set(val.source_row_id))&set(test.source_row_id)
  assert set(os.source_row_id)<=set(train.source_row_id)
  for pred in preds:
   part=pred[pred.fold==f]
   assert part.text.tolist()==test.text.tolist() and part.true_label.tolist()==test.label.tolist(),(ds,f)
   if 'source_row_id' in part:assert part.source_row_id.tolist()==test.source_row_id.tolist()
  dest=a.output/ds/f'fold{f:02d}';dest.mkdir(parents=True)
  for name,frame in [('outer_train',outer),('train',train),('validation',val),('test',test),('train_oversampled',os)]:
   frame[['source_row_id']].to_csv(dest/f'{name}.csv',index=False)
  seen.extend(test.source_row_id)
  checks.append(dict(dataset=ds,fold=f,train=len(train),validation=len(val),test=len(test),train_oversampled=len(os),current_prediction_exports_checked=4))
 assert sorted(seen)==list(range(len(d)))
report=dict(status='PASS',identity='Zero-based row position in the exact packaged dataset file; no deduplication.',provenance='Reconstructed from archived split algorithms; all 120 current held-out exports verified. Not falsely described as saved index files from original training.',seed=42,fold_checks=checks,oversampling='Only inner training rows, after validation/test exclusion. Duplicate IDs in oversampled training are intentional.')
(a.output/'SPLIT_INDEX_VERIFICATION.json').write_text(json.dumps(report,indent=2))
print('MAIN SPLIT INDICES PASS: 30 partitions,120 prediction-export checks.')
