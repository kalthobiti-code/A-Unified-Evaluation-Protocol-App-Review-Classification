"""Refresh primary and exploratory statistics with corrected Sparse ON predictions.

No training. The unchanged inference and Sparse OFF predictions come from the
previously audited, source-row-aligned sensitivity inputs. Corrected ON inputs
are independently joined by source-row ID and checked against text/gold labels.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import hashlib, json, subprocess, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INPUT = OUT / 'aligned'
INPUT.mkdir(exist_ok=True)
archive = ROOT/'upload/UEP_Reviewer_Package_and_Audit_20261221_102837.zip'
provenance = {'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'inputs': []}
grouped = []
with ZipFile(archive) as outer:
    inner_name = next(n for n in outer.namelist() if n.endswith('UEP_Reviewer_Package.zip'))
    with ZipFile(BytesIO(outer.read(inner_name))) as z:
        for ds in ['f-droid', 'clap', 'pan']:
            old = ROOT/'outputs/configuration_sensitivity'/f'{ds}_aligned_predictions.csv'
            d = pd.read_csv(old, keep_default_na=False)
            assert d.source_row_zero_based.is_unique
            for method in ['dora', 'lora']:
                suffix = f'Sparse_ON/corrected_sparse_finetune_outputs_{method}_sparse-ON_{ds}/results/all_folds_predictions.xlsx'
                name = next(n for n in z.namelist() if n.endswith(suffix))
                raw = z.read(name)
                p = pd.read_excel(BytesIO(raw), keep_default_na=False)
                assert len(p) == len(d) and p.source_row_id.is_unique
                assert set(p.source_row_id) == set(d.source_row_zero_based)
                p = p.set_index('source_row_id').loc[d.source_row_zero_based]
                assert np.array_equal(p.text.to_numpy(), d.text.to_numpy()), (ds, 'text mismatch')
                assert np.array_equal(p.true_label.to_numpy(), d.gold.to_numpy()), (ds, 'gold mismatch')
                d[f'PEFT_{method}_sparse-ON'] = p.pred_label.to_numpy()
                provenance['inputs'].append({'member': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'n': len(p), 'source_row_text_gold_checks': True})
            d.to_csv(INPUT/f'{ds}_aligned_predictions.csv', index=False)
            gn = next(n for n in z.namelist() if n.endswith(f'06_Grouped_Sensitivity/results/{ds}/pooled_and_fold_metrics.json'))
            gm = json.loads(z.read(gn))
            off = f1_score(d.gold, d['PEFT_dora_sparse-OFF'], average='macro')
            grouped.append({'dataset':ds, 'n':len(d), 'original_dora_OFF_pooled_macro_f1': off, 'grouped_dora_OFF_pooled_macro_f1':gm['f1_macro'], 'difference_grouped_minus_original':gm['f1_macro']-off, 'grouped_fold_mean_macro_f1':gm['fold_mean_macro_f1'], 'grouped_fold_sd_macro_f1':gm['fold_sd_macro_f1']})
            print('ALIGNMENT PASS', ds, len(d), flush=True)
            provenance['inputs'].append({'unchanged_predictions': str(old.relative_to(ROOT)), 'sha256':hashlib.sha256(old.read_bytes()).hexdigest()})
(OUT/'provenance.json').write_text(json.dumps(provenance, indent=2))
pd.DataFrame(grouped).to_csv(OUT/'grouped_comparison.csv', index=False)
subprocess.run([sys.executable, str(ROOT/'outputs/configuration_sensitivity/sensitivity.py'), '--input', str(INPUT), '--output', str(OUT/'exploratory')], check=True)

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
print(pd.DataFrame(primary).to_string(index=False))
print(pd.DataFrame(grouped).to_string(index=False))
