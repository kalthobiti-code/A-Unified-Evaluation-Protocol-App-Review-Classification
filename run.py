"""Reviewer entry point. No experiment starts without an explicit subcommand."""
import argparse
import datetime
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from peft_support import (DATASETS, JOBS, ENGINE_SHA, MODULE_SHA, require,
                          load_functions, dataset_from_frame, load_adapter_exact)

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def fresh_output(path):
    path = Path(path).expanduser().resolve()
    require(not path.exists(), f'Refusing to overwrite an existing folder: {path}')
    path.mkdir(parents=True)
    return path


def environment():
    packages = ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'datasets',
                'numpy', 'pandas', 'scikit-learn', 'scipy', 'openpyxl', 'safetensors', 'tokenizers']
    versions = {}
    for p in packages:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = 'NOT INSTALLED'
    return dict(python=platform.python_version(), versions=versions)


def verify_files():
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for name, expected in manifest['sha256'].items():
        path = ROOT / name
        require(path.is_file(), 'Missing packaged file: ' + name)
        require(sha(path) == expected, 'Packaged file changed: ' + name)
    require(sha(ROOT / '04_PEFT/code/Experiment_3_PEFT_FineTuning.py') == ENGINE_SHA,
            'Training engine does not match this versioned package.')
    require(sha(ROOT / '04_PEFT/code/sparse_attention_fixed.py') == MODULE_SHA, 'Attention module differs.')
    print(f'FILE VERIFY PASS: {len(manifest["sha256"])} files; pinned PEFT engine and attention module.', flush=True)
    return dict(status='PASS',files_checked=len(manifest['sha256']))


def verify():
    checked=verify_files()
    manifest=json.loads((ROOT/'MANIFEST.json').read_text())
    from importlib.metadata import version
    recorded = json.loads((ROOT / 'provenance/executed_environment.json').read_text())
    for name in ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'numpy', 'pandas', 'scikit-learn']:
        require(version(name).split('+')[0] == recorded['versions'][name].split('+')[0],
                'Environment differs from recorded execution: ' + name)
    import pandas as pd
    for dataset, (folder, name, count) in DATASETS.items():
        path = ROOT / '01_Datasets' / folder / name
        frame = pd.read_csv(path) if path.suffix == '.csv' else pd.read_excel(path)
        require(len(frame) == count, 'Dataset row count mismatch: ' + dataset)
    print(f'PACKAGE VERIFY PASS: {len(manifest["sha256"])} files; version-pinned training source and current core versions.', flush=True)
    return dict(status='PASS', files_checked=len(manifest['sha256']), environment=environment())


def metrics(output):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, accuracy_score
    rows = []
    summaries = sorted((ROOT / '04_PEFT/outputs').rglob('all_folds_summary.xlsx'))
    require(len(summaries) == 12, f'Expected 12 PEFT evaluations; found {len(summaries)}.')
    for path in summaries:
        folder = path.parent
        summary = pd.read_excel(path)
        pred = pd.read_excel(folder / 'all_folds_predictions.xlsx', keep_default_na=False)
        require(len(summary) == 10 and set(summary.fold) == set(range(1, 11)), f'Incomplete folds: {folder}')
        methods = summary.peft_method.unique().tolist()
        require(len(methods) == 1, 'Mixed methods in summary.')
        sparse_values = summary.compound_sparse_on.unique().tolist()
        require(len(sparse_values) == 1 and sparse_values[0] in [True, False, 0, 1], 'Invalid sparse setting.')
        sparse = bool(sparse_values[0])
        # Dataset identity is explicit in each archived output-directory name.
        dataset = next((d for d in DATASETS if ('_' + d) in str(folder)), None)
        require(dataset is not None and len(pred) == DATASETS[dataset][2], f'Dataset identity/count mismatch: {folder}')
        if sparse:
            require(sorted(pred.source_row_id.tolist()) == list(range(len(pred))), 'Source rows are not covered once.')
        calculated = []
        for fold in range(1, 11):
            part = pred[pred.fold == fold]
            require(len(part) > 0, 'Empty fold.')
            reference = pd.read_excel(folder / f'fold{fold}_predictions.xlsx', keep_default_na=False)
            require(part.text.tolist() == reference.text.tolist() and
                    part.true_label.tolist() == reference.true_label.tolist() and
                    part.pred_label.tolist() == reference.pred_label.tolist(), 'Per-fold and pooled exports differ.')
            mf = f1_score(part.true_label, part.pred_label, average='macro', zero_division=0)
            wf = f1_score(part.true_label, part.pred_label, average='weighted', zero_division=0)
            acc = accuracy_score(part.true_label, part.pred_label)
            stored = summary[summary.fold == fold].iloc[0]
            require(np.allclose([mf, wf, acc], [stored.macro_f1, stored.weighted_f1, stored.accuracy],
                                rtol=0, atol=1e-10), f'Metric mismatch: {folder} fold {fold}')
            calculated.append(mf)
        rows.append(dict(dataset=dataset, method=methods[0], sparse_on=sparse,
            n=len(pred), fold_mean_macro_f1=float(np.mean(calculated)),
            fold_sd_macro_f1=float(np.std(calculated, ddof=1)),
            pooled_macro_f1=float(f1_score(pred.true_label, pred.pred_label, average='macro', zero_division=0)),
            pooled_weighted_f1=float(f1_score(pred.true_label, pred.pred_label, average='weighted', zero_division=0))))
    expected = pd.read_csv(ROOT / 'provenance/corrected_six_results.csv')
    for row in rows:
        if row['sparse_on']:
            old = expected[(expected.dataset == row['dataset']) & (expected.method == row['method'])]
            require(len(old) == 1, 'Missing expected corrected result.')
            for metric in ['fold_mean_macro_f1', 'fold_sd_macro_f1', 'pooled_macro_f1', 'pooled_weighted_f1']:
                require(abs(row[metric] - float(old.iloc[0][metric])) < 1e-10, 'Corrected aggregate differs: ' + metric)
    table = pd.DataFrame(rows).sort_values(['dataset', 'sparse_on', 'method'])
    table.to_csv(output / 'recomputed_peft_metrics.csv', index=False)
    print(table.to_string(index=False), flush=True)
    result = dict(status='PASS', configuration_datasets=12, folds=120,
                  scope='Recomputed classification metrics from packaged predictions; no retraining.')
    save(output / 'metrics_report.json', result)
    print('METRICS PASS: 120 fold metrics and all six corrected aggregates.', flush=True)
    return result


def probe_rows(ds, count):
    """Actual training labels only. Include a real long keyword-matched review."""
    candidates = [i for i in range(len(ds)) if int(ds[i]['sparse_flag']) == 1
                  and len(ds[i]['input_ids']) > 18]
    require(bool(candidates), 'No real long keyword-containing training example available for the diagnostic.')
    selected = [candidates[0]] + [i for i in range(len(ds)) if i != candidates[0]][:count-1]
    return ds.select(selected)


def gpu_smoke(output, method):
    """Execute the actual full training script, bounded to fold 1 / two steps.

    Only diagnostic runtime limits and sample counts change. The released
    training file is neither rewritten nor replaced by an alternative engine.
    """
    import ast
    import numpy as np
    import pandas as pd
    import torch
    from transformers import TrainingArguments, set_seed
    require(torch.cuda.is_available(), 'CUDA GPU required for the full 8B diagnostic.')
    ns, Collator, OriginalTrainer = load_functions(ROOT, 'pan', method)
    import sparse_attention_fixed as sparse_module
    source_path = ROOT / '04_PEFT/code/Experiment_3_PEFT_FineTuning.py'
    source = source_path.read_text()
    require(sha(source_path) == ENGINE_SHA, 'Training source changed.')
    tree = ast.parse(source)
    loops = [node for node in tree.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'fold'
             and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and n.func.attr == 'train' for n in ast.walk(node))]
    require(len(loops) == 1, 'Could not identify the actual training loop safely.')
    loops[0].iter = ast.List(elts=[ast.Constant(value=1)], ctx=ast.Load())
    ast.fix_missing_locations(tree)
    trace = {}

    class TwoStepTrainer(OriginalTrainer):
        def __init__(self, *positional, **kwargs):
            kwargs['train_dataset'] = probe_rows(kwargs['train_dataset'], 8)
            kwargs['eval_dataset'] = kwargs['eval_dataset'].select(range(4))
            config = kwargs['args']
            config.max_steps = 2
            config.warmup_steps = 0
            super().__init__(*positional, **kwargs)
            sample = self.data_collator([kwargs['train_dataset'][i] for i in range(8)])
            require(sample['attention_mask'].ndim == 4 and torch.isneginf(sample['attention_mask']).any(),
                    'Actual engine collator did not activate a sparse mask.')
            trace['sparse_mask_activated'] = True

        def train(self, *positional, **kwargs):
            result = super().train(*positional, **kwargs)
            require(self.state.global_step == 2, 'Unexpected diagnostic optimizer step count.')
            require(np.isfinite(result.training_loss), 'Nonfinite training loss.')
            trace['optimizer_steps'] = self.state.global_step
            trace['training_loss'] = float(result.training_loss)
            trace['best_checkpoint'] = str(self.state.best_model_checkpoint)
            return result

    os.environ.update(UEP_ALLOW_CORRECTED_SPARSE_TRAINING='1', DATASET='pan',
        DATA_PATH=str(ROOT / '01_Datasets/Pan/Pan Dataset.xlsx'), PEFT_METHOD=method, COMPOUND_SPARSE_ON='1')
    previous = Path.cwd()
    sparse_module.CorrectedSparseTrainer = TwoStepTrainer
    scope = {'__name__': '__uep_smoke_engine__', '__file__': str(source_path)}
    try:
        os.chdir(output)
        exec(compile(tree, str(source_path) + ' [diagnostic limits only]', 'exec'), scope)
    finally:
        sparse_module.CorrectedSparseTrainer = OriginalTrainer
        os.chdir(previous)
    require(trace.get('optimizer_steps') == 2, 'Actual training engine did not finish two steps.')
    result_root = output / f'corrected_sparse_finetune_outputs_{method}_sparse-ON_pan'
    frame = pd.read_csv(result_root / 'fold_files/fold1_test.csv')
    stored = pd.read_excel(result_root / 'results/fold1_predictions.xlsx', keep_default_na=False)
    require(frame.text.tolist() == stored.text.tolist(), 'Diagnostic engine exported unexpected test order.')
    ds = dataset_from_frame(frame, ns)
    checkpoint = Path(trace['best_checkpoint'])
    if not checkpoint.is_absolute():
        checkpoint = output / checkpoint
    require(checkpoint.is_dir(), 'Actual engine did not retain its best checkpoint.')
    scope.clear(); gc.collect(); torch.cuda.empty_cache()
    set_seed(ns['SEED'])
    reloaded = ns['build_model']()
    load_adapter_exact(reloaded, checkpoint)
    reloaded.eval()
    args = TrainingArguments(output_dir=str(output / 'reload'),
        per_device_eval_batch_size=ns['EVAL_BATCH_SIZE'], remove_unused_columns=False,
        bf16=True, fp16=False, report_to='none', seed=ns['SEED'])
    evaluator = OriginalTrainer(model=reloaded, args=args, processing_class=ns['tokenizer'],
        data_collator=Collator(tokenizer=ns['tokenizer'], sparse_enabled=True, band_width=ns['BAND_WIDTH']))
    after = evaluator.predict(ds).predictions
    require(np.isfinite(after).all(), 'Nonfinite diagnostic reload logits.')
    different = int(np.count_nonzero(np.argmax(after, -1) != stored.pred_id.to_numpy(dtype=int)))
    require(different == 0, 'Actual engine saved/reloaded classifications differ.')
    result = dict(status='PASS', method=method, optimizer_steps=trace['optimizer_steps'],
        actual_training_examples=8, internal_validation_examples=4, test_examples=len(frame),
        sparse_mask_activated=trace['sparse_mask_activated'], training_loss=trace['training_loss'],
        exact_training_engine_sha256=ENGINE_SHA, saved_adapter_and_head_loaded_exactly=True,
        predictions_different=different,
        runtime_diagnostic_changes='Only training loop restricted to fold 1, eight train/four validation cases, max_steps=2, warmup_steps=0.',
        scope='Actual engine functional diagnostic only; exported metrics are excluded from research results.')
    save(output / 'smoke_report.json', result)
    print('ACTUAL ENGINE TRAIN/SAVE/RELOAD SMOKE PASS:', method, flush=True)
    del evaluator, reloaded; gc.collect(); torch.cuda.empty_cache()
    return result


def reload_reference(output, method):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import TrainingArguments, set_seed
    require(torch.cuda.is_available(), 'CUDA GPU required.')
    ns, Collator, Trainer = load_functions(ROOT, 'pan', method)
    asset = ROOT / 'audit_assets' / f'pan_{method}_fold1'
    frame = pd.read_csv(asset / 'test.csv')
    stored = pd.read_excel(asset / 'predictions.xlsx', keep_default_na=False)
    require(frame.text.tolist() == stored.text.tolist() and frame.label.tolist() == stored.true_label.tolist(),
            'Packaged reference test instances do not align.')
    ds = dataset_from_frame(frame, ns)
    set_seed(ns['SEED']); model = ns['build_model']()
    load_adapter_exact(model, asset / 'checkpoint')
    model.eval()
    args = TrainingArguments(output_dir=str(output / 'reload'), per_device_eval_batch_size=ns['EVAL_BATCH_SIZE'],
        remove_unused_columns=False, bf16=True, fp16=False, report_to='none', seed=ns['SEED'])
    trainer = Trainer(model=model, args=args, processing_class=ns['tokenizer'],
        data_collator=Collator(tokenizer=ns['tokenizer'], sparse_enabled=True, band_width=ns['BAND_WIDTH']),
        compute_metrics=ns['compute_metrics'])
    prediction = trainer.predict(ds)
    require(np.isfinite(prediction.predictions).all(), 'Reference logits contain nonfinite values.')
    pred = np.argmax(prediction.predictions, axis=-1)
    different = int(np.count_nonzero(pred != stored.pred_id.to_numpy(dtype=int)))
    comparison = stored[['source_row_id', 'pred_id']].copy()
    comparison['reloaded_pred_id'] = pred
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / 'reference_prediction_comparison.csv', index=False)
    result = dict(status='PASS' if different == 0 else 'MISMATCH', method=method, dataset='pan', fold=1,
        n=len(frame), predictions_different=different, metrics={k: float(v) for k,v in prediction.metrics.items()},
        scope='Packaged representative research checkpoint inference; no retraining.')
    save(output / 'reference_reload_report.json', result)
    require(different == 0, f'Reference predictions differ for {method}: {different}')
    print(f'REFERENCE RELOAD PASS: {method}, {len(frame)} predictions, zero differences.', flush=True)
    del trainer, model; gc.collect(); torch.cuda.empty_cache()
    return result


def launch_train(args):
    verify()
    output = fresh_output(args.output)
    folder, filename, _ = DATASETS[args.dataset]
    env = os.environ.copy()
    env.update(UEP_ALLOW_CORRECTED_SPARSE_TRAINING='1', DATASET=args.dataset,
        DATA_PATH=str(ROOT / '01_Datasets' / folder / filename), PEFT_METHOD=args.method,
        COMPOUND_SPARSE_ON='1' if args.sparse == 'on' else '0')
    subprocess.run([sys.executable, '-u', str(ROOT / '04_PEFT/code/Experiment_3_PEFT_FineTuning.py')],
                   env=env, cwd=output, check=True)


def launch_inference(args):
    output = fresh_output(args.output)
    folder, filename, _ = DATASETS[args.dataset]
    shutil.copyfile(ROOT / '01_Datasets' / folder / filename, output / filename)
    env = os.environ.copy()
    env.update(MODEL_NAME=args.model, DATASET=args.dataset, FEWSHOT_ON=str(int(args.few_shot)),
               PERSONA_ON=str(int(args.persona)), COT_ON=str(int(args.cot)))
    script = ROOT / '02_Zero_Shot/code/Experiments_1_and_2_ZeroShot_and_Prompting.py'
    subprocess.run([sys.executable, '-u', str(script)], cwd=output, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('verify', help='Verify packaged file hashes, datasets, and recorded core versions; no model download.')
    sub.add_parser('verify-files', help='Check manifest and pinned source only; standard library, no model/GPU.')
    for command in ['statistics','qualitative','figures','inference-metrics','analysis-audit','split-indices']:
        item=sub.add_parser(command)
        item.add_argument('--output',type=Path,required=True,help='New output folder.')
    sub.add_parser('grouped-check',help='Verify saved grouped folds and oversampling without models.')
    sub.add_parser('environment', help='Show installed versions; no model download.')
    for command in ['metrics', 'reviewer-audit', 'smoke', 'reload-reference']:
        item = sub.add_parser(command)
        item.add_argument('--output', type=Path, required=True, help='A new output folder; existing folders are never overwritten.')
        if command in ['smoke', 'reload-reference']:
            item.add_argument('--method', choices=['lora','dora'], required=True)
        if command == 'reviewer-audit':
            item.add_argument('--gpu', action='store_true', help='Also run two-step 8B training/save/reload for LoRA and DoRA and reference inference.')
    grouped=sub.add_parser('grouped-train',help='New full ten-fold grouped DoRA Sparse OFF training; requires CUDA.')
    grouped.add_argument('--dataset',choices=list(DATASETS),required=True)
    grouped.add_argument('--output',type=Path,required=True)
    leakage=sub.add_parser('leakage-audit',help='Reconstruct original record-level split audit from the archived release; no training.')
    leakage.add_argument('--output',type=Path,required=True)
    train = sub.add_parser('train', help='Full original-protocol ten-fold PEFT training; expensive, not the short audit.')
    train.add_argument('--dataset', choices=list(DATASETS), required=True)
    train.add_argument('--method', choices=['lora','dora'], required=True)
    train.add_argument('--sparse', choices=['on','off'], required=True)
    train.add_argument('--output', type=Path, required=True)
    inference = sub.add_parser('inference', help='Run the supplied zero-shot/prompting source; LLM/API runs can incur costs.')
    inference.add_argument('--dataset', choices=list(DATASETS), required=True)
    inference.add_argument('--model', required=True)
    inference.add_argument('--few-shot', action='store_true')
    inference.add_argument('--persona', action='store_true')
    inference.add_argument('--cot', action='store_true')
    inference.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'verify-files': verify_files(); return
    if args.command == 'grouped-check':
        verify_files()
        subprocess.run([sys.executable,str(ROOT/'06_Grouped_Sensitivity/check_splits.py')],check=True); return
    if args.command in ['statistics','qualitative','figures','inference-metrics','analysis-audit','split-indices']:
        verify_files()
        target={'statistics':'05_Analysis/Statistics/reproduce.py','qualitative':'05_Analysis/Error_Analysis/error_code.py','figures':'07_Figures/generate_figures.py','inference-metrics':'05_Analysis/reproduce_inference_metrics.py','analysis-audit':'verification/analysis_audit.py','split-indices':'05_Analysis/export_main_split_indices.py'}[args.command]
        require(not args.output.expanduser().resolve().exists(),'Choose a new output folder.')
        subprocess.run([sys.executable,str(ROOT/target),'--output',str(args.output.expanduser().resolve())],check=True); return
    if args.command == 'environment': print(json.dumps(environment(), indent=2)); return
    if args.command == 'verify': verify(); return
    if args.command in ['grouped-train','leakage-audit']:
        verify_files()
        if args.command=='grouped-train': verify()
        output=fresh_output(args.output)
        archive=ROOT/'provenance/historical_release_v1.0.3.zip'
        if args.command=='leakage-audit':
            command=[sys.executable,str(ROOT/'05_Analysis/Dependency_Audits/Initial_Leakage/audit.py'),'--archive',str(archive),'--output',str(output)]
        else:
            command=[sys.executable,str(ROOT/'06_Grouped_Sensitivity/code/run_grouped_dora.py'),'--archive',str(archive),'--splits',str(ROOT/'06_Grouped_Sensitivity/grouped_splits'),'--output',str(output),'--dataset',args.dataset,'--mode','train','--folds','all']
        subprocess.run(command,check=True); return
    if args.command == 'train': launch_train(args); return
    if args.command == 'inference': launch_inference(args); return
    output = fresh_output(args.output)
    if args.command == 'metrics': metrics(output); return
    if args.command == 'smoke': gpu_smoke(output,args.method); return
    if args.command == 'reload-reference': reload_reference(output,args.method); return
    report = dict(package=verify(), metrics=metrics(output), environment=environment())
    test_env = os.environ.copy()
    test_env.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / '04_PEFT/code'))
    with (output / 'attention_unit_tests.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT / 'tests/test_sparse_attention.py')],
                       cwd=ROOT, env=test_env, stdout=log, stderr=subprocess.STDOUT, check=True)
    report['attention_unit_tests'] = 'PASS'
    if args.gpu:
        for method in ['dora','lora']:
            # Fresh processes release model and CUDA state between diagnostics.
            for command in ['smoke','reload-reference']:
                child = output / f'{method}_{command}'
                subprocess.run([sys.executable, '-u', str(ROOT / 'run.py'), command,
                    '--method', method, '--output', str(child)], cwd=ROOT, check=True)
                name = 'smoke_report.json' if command == 'smoke' else 'reference_reload_report.json'
                report[f'{method}_{command}'] = json.loads((child / name).read_text())
    report.update(status='PASS', gpu_checks_requested=args.gpu,
        scope='PEFT metrics and functional audit only. Run statistics, qualitative, figures and grouped-check separately. No full training or API rerun is implied.')
    save(output / 'REVIEWER_AUDIT_REPORT.json', report)
    print('REVIEWER AUDIT PASS. Report:', output / 'REVIEWER_AUDIT_REPORT.json', flush=True)


if __name__ == '__main__':
    main()
