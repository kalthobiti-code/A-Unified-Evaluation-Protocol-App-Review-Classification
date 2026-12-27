"""Use function definitions from the exact training source; no training at import."""
import ast
from pathlib import Path

REVISION = '8afb486c1db24fe5011ec46dfbe5b5dccdb575c2'
ENGINE_SHA = 'e44dc51ebfeb05e743ade330d27e9b1b2409ac88faeebc5ca14193cdb5fc3d87'
MODULE_SHA = '41be541391c5ddf89e8139ff715bcc53ab8c5af41d3bfaf1a043cc3672474354'
JOBS = [(d, m) for d in ['pan', 'f-droid', 'clap'] for m in ['dora', 'lora']]
DATASETS = {
    'pan': ('Pan', 'Pan Dataset.xlsx', 1390),
    'f-droid': ('F-Droid', 'HLT_2841_Crashes_FeatureBugs.xlsx', 2841),
    'clap': ('CLAP', '3000 review.csv', 3000),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_functions(root, dataset, method):
    import re
    import sys
    import hashlib
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from peft import LoraConfig, get_peft_model

    code = root / '04_PEFT' / 'code'
    source = (code / 'Experiment_3_PEFT_FineTuning.py').read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == ENGINE_SHA, 'Training source differs from this versioned package.')
    require(hashlib.sha256((code / 'sparse_attention_fixed.py').read_bytes()).hexdigest() == MODULE_SHA,
            'Attention module differs from the executed source.')
    sys.path.insert(0, str(code))
    from sparse_attention_fixed import CorrectedSparseCollator, CorrectedSparseTrainer
    tree = ast.parse(source)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    ns[target.id] = value
    ns.update(re=re, np=np, torch=torch, DATASET=dataset, PEFT_METHOD=method,
              COMPOUND_SPARSE_ON=True, BASE_MODEL='meta-llama/Meta-Llama-3-8B-Instruct',
              AutoModelForSequenceClassification=AutoModelForSequenceClassification,
              BitsAndBytesConfig=BitsAndBytesConfig, LoraConfig=LoraConfig, get_peft_model=get_peft_model,
              accuracy_score=accuracy_score, precision_recall_fscore_support=precision_recall_fscore_support)
    for node in tree.body:
        if isinstance(node, ast.If) and any(isinstance(n, ast.Name) and n.id == 'LABELS' for n in ast.walk(node)):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<source label order>', 'exec'), ns)
            break
    require('LABELS' in ns, 'Source label order missing.')
    ns['label2id'] = {label: i for i, label in enumerate(ns['LABELS'])}
    ns['id2label'] = dict(enumerate(ns['LABELS']))
    tk = AutoTokenizer.from_pretrained(ns['BASE_MODEL'], revision=REVISION, use_fast=True)
    if tk.pad_token is None:
        tk.pad_token = tk.eos_token
    ns['tokenizer'] = tk
    wanted = {'find_keyword_positions', 'apply_compound_sparse_metadata', 'tokenize_examples',
              'build_model', 'compute_metrics'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    require({n.name for n in nodes} == wanted, 'Source functions missing.')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<exact training functions>', 'exec'), ns)
    return ns, CorrectedSparseCollator, CorrectedSparseTrainer


def dataset_from_frame(frame, ns):
    from datasets import Dataset
    require(frame.label.isin(ns['LABELS']).all(), 'Unrecognized label in saved partition.')
    work = frame[['text', 'label']].copy()
    work['labels'] = work.label.map(ns['label2id'])
    ds = Dataset.from_pandas(work[['text', 'labels']])
    ds = ds.map(ns['tokenize_examples'], batched=True)
    return ds.with_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'], output_all_columns=True)


def load_adapter_exact(model, checkpoint):
    import torch
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    weights = load_file(str(Path(checkpoint) / 'adapter_model.safetensors'), device='cpu')
    require(any('score' in k for k in weights), 'Classifier-head weights absent.')
    # PEFT can rewrite dictionary keys. Preserve the on-disk mapping for verification.
    set_peft_model_state_dict(model, dict(weights), adapter_name='default')
    loaded = get_peft_model_state_dict(model, adapter_name='default', save_embedding_layers=False)
    require(set(loaded) == set(weights), 'Saved/reloaded adapter/head key coverage differs.')
    require(all(torch.equal(loaded[k].detach().cpu(), v.to(dtype=loaded[k].dtype))
                for k, v in weights.items()), 'Saved/reloaded adapter/head values differ.')

