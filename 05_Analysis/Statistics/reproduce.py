"""Reproduce stored-prediction analyses in a new output folder; no training/API calls."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, importlib.metadata, json, platform, subprocess, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest
from sklearn.metrics import f1_score
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
OUT = a.output.expanduser().resolve()
if OUT.exists(): raise RuntimeError('Output already exists; choose a new folder.')
OUT.mkdir(parents=True)
INPUT = BASE/'aligned'
checks=[]
grouped=[]
# Check every stored aligned configuration against the raw prediction exports.
for ds in ['f-droid', 'clap', 'pan']:
    d=pd.read_csv(INPUT/f'{ds}_aligned_predictions.csv',keep_default_na=False)
    assert sorted(d.source_row_zero_based)==list(range(len(d)))
    for col in [c for c in d if c.startswith('LLAMA_')]:
        config=col.removeprefix('LLAMA_')
        folder=ROOT/('02_Zero_Shot' if config=='zeroshot' else '03_Prompting')
        paths=list(folder.rglob(f'RESULT_{ds}_meta-llama-3-8b-instruct_{config}.xlsx'))
        assert len(paths)==1,(ds,col,paths)
        raw=pd.read_excel(paths[0],sheet_name='Predictions',keep_default_na=False)
        # Original inference exports retain the common source-row order.
        source=d.sort_values('source_row_zero_based')
        assert raw.text.tolist()==source.text.tolist(),(ds,col,'text order')
        assert raw.gold.tolist()==source.gold.tolist(),(ds,col,'gold order')
        assert raw.Predicted.tolist()==source[col].tolist(),(ds,col,'predictions')
        checks.append(dict(dataset=ds,column=col,n=len(raw),path=str(paths[0].relative_to(ROOT)),alignment='source order and exact text/gold/prediction'))
    for method in ['dora','lora']:
        for setting in ['ON','OFF']:
            col=f'PEFT_{method}_sparse-{setting}'
            paths=[p for p in (ROOT/'04_PEFT/outputs').rglob('all_folds_predictions.xlsx') if f'_{method}_sparse-{setting}_{ds}' in str(p)]
            assert len(paths)==1,(ds,col)
            raw=pd.read_excel(paths[0],keep_default_na=False)
            if setting=='ON':
                assert raw.source_row_id.is_unique
                raw=raw.set_index('source_row_id').loc[d.source_row_zero_based]
                assert raw.text.tolist()==d.text.tolist() and raw.true_label.tolist()==d.gold.tolist()
                assert raw.pred_label.tolist()==d[col].tolist()
                kind='unique source row, exact text/gold/prediction'
            else:
                # Original OFF exports lack row IDs. Preserve the audited aligned
                # file and verify full multiplicities; do not invent missing IDs.
                assert Counter(zip(raw.text,raw.true_label,raw.pred_label))==Counter(zip(d.text,d.gold,d[col]))
                kind='audited occurrence alignment retained; exact text/gold/prediction multiplicities'
            checks.append(dict(dataset=ds,column=col,n=len(raw),path=str(paths[0].relative_to(ROOT)),alignment=kind))
    gm=json.loads((ROOT/f'06_Grouped_Sensitivity/results/{ds}/pooled_and_fold_metrics.json').read_text())
    off=f1_score(d.gold,d['PEFT_dora_sparse-OFF'],average='macro')
    grouped.append(dict(dataset=ds,n=len(d),original_dora_OFF_pooled_macro_f1=off,grouped_dora_OFF_pooled_macro_f1=gm['f1_macro'],difference_grouped_minus_original=gm['f1_macro']-off,grouped_fold_mean_macro_f1=gm['fold_mean_macro_f1'],grouped_fold_sd_macro_f1=gm['fold_sd_macro_f1']))
(OUT/'alignment_checks.json').write_text(json.dumps(dict(status='PASS',checks=checks,limitation='Original Sparse OFF row identity relies on archived occurrence alignment; raw OFF exports do not carry source-row IDs.'),indent=2))
pd.DataFrame(grouped).to_csv(OUT/'grouped_comparison.csv',index=False)
versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','statsmodels','patsy','openpyxl']}
(OUT/'runtime_versions.json').write_text(json.dumps(dict(python=platform.python_version(),versions=versions),indent=2))
subprocess.run([sys.executable,str(BASE/'sensitivity.py'),'--input',str(INPUT),'--output',str(OUT/'exploratory')],check=True)

# Identical paired bootstrap draws and estimator to the exploratory analysis.
primary = []
long = []
for ds in ['f-droid', 'clap', 'pan']:
    d = pd.read_csv(INPUT/f'{ds}_aligned_predictions.csv', keep_default_na=False)
    boot = np.load(OUT/'exploratory'/f'{ds}_bootstrap_differences.npz')
    names = list(boot['configurations'])
    b = boot['differences']
    jfs = names.index('LLAMA_fewshot')
    jpf = names.index('PEFT_dora_sparse-ON')
    cols = {'Zero-Shot':'LLAMA_zeroshot', 'Prompting':'LLAMA_fewshot', 'PEFT':'PEFT_dora_sparse-ON'}
    for label, a, c, draws in [
        ('Prompting − Zero-Shot','Zero-Shot','Prompting',b[:,jfs]),
        ('PEFT − Prompting','Prompting','PEFT',b[:,jpf]-b[:,jfs]),
        ('PEFT − Zero-Shot','Zero-Shot','PEFT',b[:,jpf])]:
        ca = d[cols[a]].eq(d.gold).to_numpy()
        cc = d[cols[c]].eq(d.gold).to_numpy()
        ba, bc = int((ca & ~cc).sum()), int((~ca & cc).sum())
        discordant = ba+bc
        pv = (binomtest(ba,discordant,.5).pvalue if discordant else 1.) if discordant < 25 else chi2.sf((abs(ba-bc)-1)**2/discordant,1)
        lo,hi = np.quantile(draws,[.025,.975])
        primary.append({'dataset':ds,'comparison':label,'n':len(d),'first_only_correct':ba,'second_only_correct':bc,'mcnemar_p_raw':pv,'mcnemar_p_bonferroni_9':min(1.,9*pv),'significant_bonferroni':pv<.05/9,'delta_macro_f1': f1_score(d.gold,d[cols[c]],average='macro')-f1_score(d.gold,d[cols[a]],average='macro'),'individual_ci_low':lo,'individual_ci_high':hi})
    for paradigm,col in cols.items():
        for i,correct in enumerate(d[col].eq(d.gold)):
            long.append({'instance':f'{ds}_{i}','dataset':ds,'paradigm':paradigm,'correct':int(correct)})
pd.DataFrame(primary).to_csv(OUT/'primary_nine_comparisons.csv', index=False)
import statsmodels.api as sm
import statsmodels.formula.api as smf
ld = pd.DataFrame(long)
formula = "correct ~ C(paradigm, Treatment(reference='Zero-Shot')) * C(dataset, Treatment(reference='f-droid'))"
fit = smf.gee(formula, 'instance', ld, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
ci = fit.conf_int()
pd.DataFrame({'term':fit.params.index,'coefficient':fit.params.values,'std_error':fit.bse.values,'z':fit.tvalues.values,'p':fit.pvalues.values,'ci_low':ci[0].values,'ci_high':ci[1].values}).to_csv(OUT/'gee_coefficients.csv',index=False)
terms = [i for i,x in enumerate(fit.params.index) if ':' in x]
R = np.eye(len(fit.params))[terms]
w = fit.wald_test(R, scalar=True)
(OUT/'gee_summary.json').write_text(json.dumps({'wald_interaction':float(w.statistic),'df':len(terms),'p':float(w.pvalue),'instances':ld.instance.nunique(),'observations':len(ld),'working_correlation':float(fit.cov_struct.dep_params)},indent=2))
print('PRIMARY AND GEE COMPLETE', flush=True)
print('Primary comparisons:', len(primary))
print('GEE Wald:', float(w.statistic))
