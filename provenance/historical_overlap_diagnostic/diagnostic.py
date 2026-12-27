"""Exploratory fixed-prediction overlap diagnostic. No training or significance tests."""
import argparse, ast, hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import f1_score, accuracy_score

p=argparse.ArgumentParser(); p.add_argument('--archive',required=True); p.add_argument('--output',required=True)
a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(a.archive); names=z.namelist()
source=z.read(next(n for n in names if n.endswith('Experiment_3_PEFT_FineTuning.py'))).decode()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='normalize_label')
ns={'pd':pd,'np':np}; exec(compile(ast.Module(body=[node],type_ignores=[]),'<archived normalization>','exec'),ns)
def read(n):
 b=io.BytesIO(z.read(n)); return pd.read_csv(b,keep_default_na=False) if n.endswith('.csv') else pd.read_excel(b,keep_default_na=False)
results=[]; classes=[]; flags_all=[]; checks=[]
near=json.loads((Path(__file__).parent/'near_duplicate_candidates.json').read_text())
for ds,folder,col in [('f-droid','F-Droid','classification'),('clap','CLAP','category'),('pan','Pan','class')]:
 ns['DATASET']=ds; norm=ns['normalize_label']
 raw=read(next(n for n in names if '/01_Datasets/'+folder+'/' in n and n.endswith(('.csv','.xlsx'))))
 base=pd.DataFrame({'text':raw.review.astype(str),'gold':raw[col].map(norm)})
 labels=sorted(base.gold.unique()); N=len(base)
 flags=pd.DataFrame({'source_row_zero_based':range(N),'dataset':ds,'fold':0,'exact_outer':False,'exact_gradient':False,'near_or_exact_outer':False})
 if ds=='pan':
  flags['source_id']=raw.id; flags['id_outer']=False; flags['id_gradient']=False; flags['exact_or_id_outer']=False
 splits=list(StratifiedKFold(n_splits=10,shuffle=True,random_state=42).split(base.text,base.gold))
 for f,(tr,te) in enumerate(splits,1):
  it,iv=next(StratifiedShuffleSplit(n_splits=1,test_size=.1,random_state=42).split(base.iloc[tr].text,base.iloc[tr].gold))
  grad=tr[it]; flags.loc[te,'fold']=f
  flags.loc[te,'exact_outer']=base.text.iloc[te].isin(set(base.text.iloc[tr])).values
  flags.loc[te,'exact_gradient']=base.text.iloc[te].isin(set(base.text.iloc[grad])).values
  if ds=='pan':
   flags.loc[te,'id_outer']=raw.id.iloc[te].isin(set(raw.id.iloc[tr])).values
   flags.loc[te,'id_gradient']=raw.id.iloc[te].isin(set(raw.id.iloc[grad])).values
 flags['near_or_exact_outer']=flags.exact_outer.copy()
 for pair in near:
  if pair['dataset']!=ds: continue
  for left,right in [(pair['rows_a_zero_based'],pair['rows_b_zero_based']),(pair['rows_b_zero_based'],pair['rows_a_zero_based'])]:
   for i in left:
    if any(flags.fold.iloc[i]!=flags.fold.iloc[j] for j in right): flags.loc[i,'near_or_exact_outer']=True
 if ds=='pan': flags['exact_or_id_outer']=flags.exact_outer|flags.id_outer
 # Full inference outputs retain source row order. Check every text and gold.
 predictions={}
 inf=[n for n in names if '/LLAMA/' in n and n.endswith('.xlsx') and '/RESULT_'+ds+'_' in n]
 for n in inf:
  d=read(n); g=d.gold.map(norm)
  assert d.text.tolist()==base.text.tolist() and g.tolist()==base.gold.tolist(), n
  config=n.split('_meta-llama-3-8b-instruct_')[1].removesuffix('.xlsx')
  predictions['LLAMA_'+config]=d.Predicted.map(norm).to_numpy()
  checks.append({'dataset':ds,'file':n,'alignment':'all rows verified in source order'})
 # PEFT outputs have fold order. Reconstruct source row indices and assert order.
 for n in [n for n in names if '/04_PEFT/outputs/' in n and n.endswith('all_folds_predictions.xlsx') and '_'+ds+'/' in n]:
  d=read(n); pred=np.empty(N,dtype=object)
  for f,(_,te) in enumerate(splits,1):
   g=d[d.fold==f]
   assert g.text.tolist()==base.text.iloc[te].tolist() and g.true_label.tolist()==base.gold.iloc[te].tolist(), n
   pred[te]=g.pred_label.map(norm).to_numpy()
  config=re.search(r'finetune_outputs_(.*?)_'+re.escape(ds)+'/',n).group(1)
  predictions['PEFT_'+config]=pred
  checks.append({'dataset':ds,'file':n,'alignment':'all fold texts and labels verified against reconstructed source indices'})
 assert len(predictions)==12
 scopes=['exact_outer','exact_gradient','near_or_exact_outer']+(['id_outer','id_gradient','exact_or_id_outer'] if ds=='pan' else [])
 for scope in scopes:
  for subset,mask in [('all',np.ones(N,dtype=bool)),('overlap',flags[scope].to_numpy(bool)),('nonoverlap',~flags[scope].to_numpy(bool))]:
   y=base.gold.to_numpy()[mask]
   for lab in labels: classes.append(dict(dataset=ds,scope=scope,subset=subset,label=lab,n=int((y==lab).sum()),proportion=float((y==lab).mean())))
   for config,pred in predictions.items():
    yh=pred[mask]
    results.append(dict(dataset=ds,scope=scope,subset=subset,configuration=config,n=len(y),macro_f1=f1_score(y,yh,labels=labels,average='macro',zero_division=0),weighted_f1=f1_score(y,yh,labels=labels,average='weighted',zero_division=0),accuracy=accuracy_score(y,yh),classes_present=len(set(y)),unknown_prediction_count=int(sum(v not in labels for v in yh))))
 flags['gold']=base.gold
 flags.to_csv(out/(ds+'_row_flags.csv'),index=False); flags_all.append(flags)
 # For Pan provide a compact same-instance comparison, not a matched-difficulty causal estimate.
pd.DataFrame(results).to_csv(out/'performance_by_subset.csv',index=False)
pd.DataFrame(classes).to_csv(out/'class_distributions.csv',index=False)
(out/'alignment_checks.json').write_text(json.dumps(checks,indent=2))
(out/'metadata.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(Path(a.archive).read_bytes()).hexdigest(),'analysis':'exploratory fixed-prediction subset diagnostic','f1':'pooled instance F1, fixed full dataset label set, zero_division=0','near_screen':'requires supplied near_duplicate_candidates.json at original audit location; candidates are lexical, not verified common-source reviews','no_training':True,'no_inferential_tests':True,'configs_per_dataset':12},indent=2))
r=pd.DataFrame(results)
print(r[(r.configuration=='PEFT_dora_sparse-ON') & r.scope.isin(['exact_outer','id_outer','exact_gradient','id_gradient'])].to_string(index=False))
