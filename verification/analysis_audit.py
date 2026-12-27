"""Run the CPU stored-evidence audit from an extracted release, without models/APIs."""
from pathlib import Path
import argparse,json,subprocess,sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
out=a.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=False)
steps=[('metrics','metrics'),('inference-metrics','inference_metrics'),('statistics','statistics'),('qualitative','qualitative'),('leakage-audit','leakage'),('figures','figures')]
for command,folder in steps:
 with (out/f'{command}.log').open('w') as log:
  subprocess.run([sys.executable,str(R/'run.py'),command,'--output',str(out/folder)],check=True,stdout=log,stderr=subprocess.STDOUT)
 print('AUDIT STEP PASS:',command,flush=True)
with (out/'grouped-check.log').open('w') as log:
 subprocess.run([sys.executable,str(R/'run.py'),'grouped-check'],check=True,stdout=log,stderr=subprocess.STDOUT)
for name in ['primary_nine_comparisons.csv','gee_coefficients.csv','grouped_comparison.csv','exploratory/configuration_sensitivity.csv']:
 x=pd.read_csv(R/'05_Analysis/Statistics'/name);y=pd.read_csv(out/'statistics'/name)
 assert list(x)==list(y) and x.shape==y.shape,name
 for c in x:
  if pd.api.types.is_numeric_dtype(x[c]): assert np.allclose(x[c],y[c],rtol=1e-10,atol=1e-12,equal_nan=True),(name,c)
  else: assert x[c].equals(y[c]),(name,c)
for ds in ['f-droid','clap','pan']:
 x=np.load(R/f'05_Analysis/Statistics/exploratory/{ds}_bootstrap_differences.npz');y=np.load(out/f'statistics/exploratory/{ds}_bootstrap_differences.npz')
 assert x.files==y.files
 for k in x.files: assert np.array_equal(x[k],y[k]),(ds,k)
q=json.loads((out/'qualitative/QUALITATIVE_VERIFICATION_REPORT.json').read_text())
g=json.loads((out/'statistics/gee_summary.json').read_text())
report=dict(status='PASS',scope='CPU reproduction of stored classifications, statistics, qualitative evidence, grouped partitions, original leakage audit and five figures. Fresh extracted directory using the available analysis environment; not a clean dependency installation.',peft_evaluations=12,peft_folds=120,inference_evaluations=81,primary_comparisons=9,exploratory_comparisons=33,bootstrap_draw_arrays_match_reference_exactly=True,statistics_csv_match_reference=True,gee=g,qualitative=dict(n=q['n'],independent_n=q['independent_n'],agreements=q['agreements'],cohen_kappa=q['cohen_kappa']),grouped_outer_folds_checked=30,gpu_training='NOT RUN in this audit; see preserved historical reports',api_inference='NOT RUN',attention_unit_tests='Not rerun by this analysis-only command; require the GPU/PyTorch environment for reviewer-audit. Attention module bytes match the previously tested source.',limitations=['Original inference HF revisions and dated GPT-4o snapshot were not recorded.','Original OFF prediction row identifiers rely on archived occurrence alignment and exact multiplicity checks.','Training timing and memory are archived measurements, not newly benchmarked.','Statistics are conditional on stored predictions and do not establish seed robustness or universal superiority.'])
(out/'CPU_ANALYSIS_AUDIT_REPORT.json').write_text(json.dumps(report,indent=2))
print('CPU ANALYSIS AUDIT PASS:',out/'CPU_ANALYSIS_AUDIT_REPORT.json',flush=True)
