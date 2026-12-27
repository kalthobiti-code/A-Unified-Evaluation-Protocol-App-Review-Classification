"""Exploratory 33-comparison sensitivity analysis; fixed stored predictions."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest
from sklearn.metrics import f1_score

p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--resamples',type=int,default=2000)
a=p.parse_args(); src=Path(a.input); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
records=[]; boot_files=[]
def macro(y,pred,k):
 cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
 den=cm.sum(0)+cm.sum(1)
 return np.divide(2*np.diag(cm),den,out=np.zeros(k),where=den!=0).mean()
for ds in ['f-droid','clap','pan']:
 d=pd.read_csv(src/(ds+'_aligned_predictions.csv'),keep_default_na=False)
 labels=sorted(d.gold.unique()); lookup={v:i for i,v in enumerate(labels)}; k=len(labels)
 y=d.gold.map(lookup).to_numpy(); baseline=d.LLAMA_zeroshot.map(lookup).to_numpy()
 configs=[c for c in d if c.startswith(('LLAMA_','PEFT_')) and c!='LLAMA_zeroshot']
 assert len(configs)==11
 preds=np.array([d[c].map(lookup).to_numpy() for c in configs]); assert not pd.isna(preds).any()
 point=np.array([macro(y,v,k)-macro(y,baseline,k) for v in preds])
 boot=np.zeros((a.resamples,len(configs))); rng=np.random.default_rng(42)
 # Same resampled instance indices across all configurations within a dataset.
 for b in range(a.resamples):
  ix=rng.integers(0,len(y),size=len(y)); yb=y[ix]; z=macro(yb,baseline[ix],k)
  for j in range(len(configs)): boot[b,j]=macro(yb,preds[j,ix],k)-z
 np.savez_compressed(out/(ds+'_bootstrap_differences.npz'),differences=boot,configurations=np.array(configs),point_differences=point)
 for j,c in enumerate(configs):
  pred=preds[j]; zb=baseline==y; pb=pred==y
  b=int((zb&~pb).sum()); cc=int((~zb&pb).sum()); disc=b+cc
  if disc<25:
   pv=binomtest(b,disc,.5).pvalue if disc else 1.; test='exact binomial'
  else:
   statistic=(abs(b-cc)-1)**2/disc; pv=float(chi2.sf(statistic,1)); test='McNemar Edwards continuity correction'
  lo,hi=np.quantile(boot[:,j],[.025,.975])
  assert abs(macro(y,pred,k)-f1_score(y,pred,labels=range(k),average='macro',zero_division=0))<1e-12
  records.append(dict(dataset=ds,configuration=c,n=len(y),baseline_macro_f1=macro(y,baseline,k),configuration_macro_f1=macro(y,pred,k),delta_macro_f1=point[j],individual_percentile_ci_low=lo,individual_percentile_ci_high=hi,baseline_only_correct=b,configuration_only_correct=cc,discordant=disc,mcnemar_method=test,mcnemar_p_raw=pv))
 df=pd.DataFrame(records)
 print(ds,'completed',flush=True)
# Holm correction across all 33 newly reported exploratory correctness tests.
df=pd.DataFrame(records); order=np.argsort(df.mcnemar_p_raw.to_numpy()); vals=df.mcnemar_p_raw.to_numpy()[order]
adj=np.minimum(1,np.maximum.accumulate((len(vals)-np.arange(len(vals)))*vals)); corrected=np.empty(len(vals)); corrected[order]=adj
df['mcnemar_p_holm_33']=corrected; df['mcnemar_reject_holm_05']=corrected<.05
df['individual_ci_excludes_zero']=(df.individual_percentile_ci_low>0)|(df.individual_percentile_ci_high<0)
df.to_csv(out/'configuration_sensitivity.csv',index=False)
print(df[['dataset','configuration','delta_macro_f1','individual_percentile_ci_low','individual_percentile_ci_high','mcnemar_p_holm_33']].to_string(index=False))
(out/'analysis_specification.json').write_text(json.dumps({'status':'exploratory, designed after observing original results','comparisons':33,'baseline':'instruction-only Meta-Llama-3-8B-Instruct zero-shot','contrasts':'configuration minus baseline','peft_metric':'pooled held-out out-of-fold Macro-F1; not mean fold Macro-F1','resamples':a.resamples,'seed':42,'bootstrap_unit':'instance, paired across configurations within dataset','individual_intervals':'unadjusted 95% percentile','multiplicity_mcnemar':'Holm across all 33 exploratory paired correctness tests; primary nine comparisons retained separately','limitations':['conditional on fixed predictions and evaluated instances','does not incorporate retraining, seed variation, overlapping CV training sets, or common-source dependence','does not resolve information leakage or replace grouped refitting','McNemar tests correctness asymmetry, not Macro-F1 differences']},indent=2))
