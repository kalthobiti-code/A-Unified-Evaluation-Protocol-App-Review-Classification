"""Group-disjoint DoRA WITHOUT sparse attention; check-only by default.

Uses saved splits, source labels/keywords-independent DoRA model builder and
source hyperparameters. Does not modify the original archive or main results.
"""
import argparse
import ast
import gc
import hashlib
import io
import json
import math
import platform
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

MODEL='meta-llama/Meta-Llama-3-8B-Instruct'
REVISION='8afb486c1db24fe5011ec46dfbe5b5dccdb575c2'
ARCHIVE_MD5='30951a84c7f4f4db4397290620fbe2d3'
LABELS_BY_DATASET={
    'f-droid':['CRASHES','FEATURE & UI BUGS'],
    'clap':['BUG','FEATURE','PERFORMANCE','SECURITY','ENERGY','USABILITY','OTHER'],
    'pan':['feature request','information giving','problem discovery','information seeking'],
}
CONSTANTS=['LORA_R','LORA_ALPHA','LORA_DROPOUT','MAX_LENGTH','LEARNING_RATE',
    'NUM_EPOCHS','TRAIN_BATCH_SIZE','EVAL_BATCH_SIZE','GRAD_ACCUM',
    'WEIGHT_DECAY','WARMUP_RATIO','EARLY_STOPPING_PATIENCE','USE_4BIT','SEED']

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def load_source(archive):
    assert hashlib.md5(archive.read_bytes()).hexdigest()==ARCHIVE_MD5,'Unexpected source archive.'
    with ZipFile(archive) as z:
        source=z.read(next(n for n in z.namelist() if n.endswith('Experiment_3_PEFT_FineTuning.py'))).decode()
    tree=ast.parse(source)
    constants={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in CONSTANTS:
                    constants[target.id]=ast.literal_eval(node.value)
    assert set(constants)==set(CONSTANTS)
    assert constants['SEED']==42 and constants['NUM_EPOCHS']==3
    return source,tree,constants

def verify_splits(root,ds):
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['archive_md5']==ARCHIVE_MD5
    hashes=manifest['file_sha256']
    for name,expected in hashes.items():
        if name.startswith(ds+'/'):
            assert digest(root/name)==expected, f'Saved split changed: {name}'
    source=pd.read_csv(root/ds/'source_rows_and_groups.csv',keep_default_na=False)
    expected_labels=set(LABELS_BY_DATASET[ds]); assert set(source.label)==expected_labels
    byid=source.set_index('source_row_id')
    seen=[]
    for fold in range(1,11):
        fdir=root/ds/f'fold{fold:02d}'
        parts={p:pd.read_csv(fdir/(p+'.csv'),keep_default_na=False)
               for p in ['train','validation','test','train_oversampled']}
        for name,df in parts.items():
            assert set(df.label)==expected_labels,(ds,fold,name,'missing class')
            for col in ['text','label','group_id','normalized_text']:
                assert df[col].tolist()==byid.loc[df.source_row_id,col].tolist(),(ds,fold,name,col)
        for left,right in [('train','validation'),('train','test'),('validation','test')]:
            for col in ['source_row_id','group_id','normalized_text']+(['released_id'] if ds=='pan' else []):
                overlap=set(parts[left][col])&set(parts[right][col]);overlap.discard('')
                assert not overlap,(ds,fold,left,right,col)
        train=parts['train_oversampled']
        assert set(train.source_row_id)<=set(parts['train'].source_row_id)
        assert train.groupby('label').size().nunique()==1
        assert sum(len(parts[p]) for p in ['train','validation','test'])==len(source)
        seen.extend(parts['test'].source_row_id.tolist())
    assert sorted(seen)==source.source_row_id.tolist(),'OOF coverage is not exactly one per source row.'
    print(f'CHECK PASS: {ds}, 10 folds, {len(source)} OOF rows; saved hashes and group separation verified.',flush=True)
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--splits',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['all','f-droid','clap','pan'],default='all')
    p.add_argument('--mode',choices=['check','smoke','train'],default='check')
    p.add_argument('--folds',default='1',help='Comma-separated fold numbers, or all. Used only for smoke/train.')
    a=p.parse_args()
    source,tree,hp=load_source(a.archive)
    datasets=list(LABELS_BY_DATASET) if a.dataset=='all' else [a.dataset]
    for ds in datasets: verify_splits(a.splits,ds)
    print('CONFIGURATION: DoRA; Sparse OFF. Source hyperparameters:',json.dumps(hp),flush=True)
    if a.mode=='check':
        print('CHECK ONLY: no model loaded, no training started.')
        return
    assert a.dataset!='all','For smoke/train, select one dataset explicitly.'
    folds=list(range(1,11)) if a.folds=='all' else [int(x) for x in a.folds.split(',')]
    assert len(set(folds))==len(folds) and all(1<=f<=10 for f in folds)
    if a.mode=='smoke': assert len(folds)==1,'Smoke check takes one fold only.'
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer,AutoModelForSequenceClassification,BitsAndBytesConfig,
        TrainingArguments,Trainer,DataCollatorWithPadding,EarlyStoppingCallback,set_seed)
    from peft import LoraConfig,get_peft_model
    from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report
    assert torch.cuda.is_available(),'CUDA is required for this 4-bit training implementation.'
    assert torch.cuda.is_bf16_supported(),'BF16 support is required.'
    dsname=a.dataset; labels=LABELS_BY_DATASET[dsname]
    label2id={v:i for i,v in enumerate(labels)};id2label={i:v for v,i in label2id.items()}
    root=a.output/('smoke' if a.mode=='smoke' else 'training')/dsname
    root.mkdir(parents=True,exist_ok=True)
    specification={'configuration':'DoRA without Compound Sparse Attention',
        'sparse_enabled':False,'dataset':dsname,'mode':a.mode,'model':MODEL,'model_revision':REVISION,
        'hyperparameters':hp,'source_code_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'split_manifest_sha256':digest(a.splits/'manifest.json'),
        'seed_schedule':'set_seed(42) once per invocation, as source sets it once per dataset execution; use --folds all for a complete sequential run',
        'purpose':'exploratory grouped-split evaluation; retain original results separately',
        'pan_caveat':'Pan id grouping is precautionary, not verified review/application grouping',
        'implementation':'archived DoRA builder with pinned model revision; plain Trainer equals the archived SparseTrainer sparse-OFF path',
        'known_changes':'grouped saved outer/inner splits; tokenizer/model revision pinned; richer row provenance and result exports; current environment recorded',
        'comparison_limit':'Changes from original results cannot be attributed solely to leakage; validation/fold composition, training randomness and environment may also differ.'}
    specpath=root/'run_specification.json'
    if specpath.exists(): assert json.loads(specpath.read_text())==specification,'Existing run specification differs.'
    else: specpath.write_text(json.dumps(specification,indent=2))
    env={'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda}
    for lib in ['torch','transformers','peft','accelerate','bitsandbytes','datasets','numpy','pandas','scikit-learn']:
        try:env[lib]=version(lib)
        except PackageNotFoundError:env[lib]=None
    (root/'environment.json').write_text(json.dumps(env,indent=2))
    set_seed(hp['SEED'])
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,use_fast=True)
    if tokenizer.pad_token is None:tokenizer.pad_token=tokenizer.eos_token
    ns={**hp,'torch':torch,'BitsAndBytesConfig':BitsAndBytesConfig,
        'AutoModelForSequenceClassification':AutoModelForSequenceClassification,
        'BASE_MODEL':MODEL,'LABELS':labels,'id2label':id2label,'label2id':label2id,
        'tokenizer':tokenizer,'PEFT_METHOD':'dora','LoraConfig':LoraConfig,'get_peft_model':get_peft_model}
    builder=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_model')
    for node in ast.walk(builder):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='from_pretrained':
            node.keywords.append(ast.keyword(arg='revision',value=ast.Constant(REVISION)))
    ast.fix_missing_locations(builder)
    exec(compile(ast.Module(body=[builder],type_ignores=[]),'<archived DoRA builder; revision pinned>','exec'),ns)
    def metrics(eval_pred):
        logits,y=eval_pred; pred=np.argmax(logits,axis=-1)
        pm,rm,fm,_=precision_recall_fscore_support(y,pred,labels=list(range(len(labels))),average='macro',zero_division=0)
        pw,rw,fw,_=precision_recall_fscore_support(y,pred,labels=list(range(len(labels))),average='weighted',zero_division=0)
        return dict(accuracy=accuracy_score(y,pred),precision_macro=pm,recall_macro=rm,
            f1_macro=fm,precision_weighted=pw,recall_weighted=rw,f1_weighted=fw)
    def dataset(frame):
        data=Dataset.from_dict({'text':frame.text.tolist(),'labels':frame.label.map(label2id).tolist()})
        return data.map(lambda b:tokenizer(b['text'],truncation=True,max_length=hp['MAX_LENGTH']),
            batched=True,remove_columns=['text'])
    for fold in folds:
        fdir=root/f'fold{fold:02d}'
        assert not fdir.exists(),f'{fdir} already exists. Do not overwrite completed or partial training; review before rerunning.'
        fdir.mkdir()
        sdir=a.splits/dsname/f'fold{fold:02d}'
        train=pd.read_csv(sdir/'train_oversampled.csv',keep_default_na=False)
        val=pd.read_csv(sdir/'validation.csv',keep_default_na=False)
        test=pd.read_csv(sdir/'test.csv',keep_default_na=False)
        # Consume the saved post-validation oversample; do NOT split or oversample again.
        train_for_run=train.head(8).copy() if a.mode=='smoke' else train
        train_ds=dataset(train_for_run)
        val_ds=dataset(val) if a.mode=='train' else None
        model=ns['build_model']()
        steps=max(1,int(len(train_ds)/(hp['TRAIN_BATCH_SIZE']*hp['GRAD_ACCUM'])*hp['NUM_EPOCHS']*hp['WARMUP_RATIO']))
        kwargs=dict(output_dir=str(fdir/'checkpoints'),learning_rate=hp['LEARNING_RATE'],
            per_device_train_batch_size=hp['TRAIN_BATCH_SIZE'],per_device_eval_batch_size=hp['EVAL_BATCH_SIZE'],
            gradient_accumulation_steps=hp['GRAD_ACCUM'],num_train_epochs=hp['NUM_EPOCHS'],
            weight_decay=hp['WEIGHT_DECAY'],warmup_steps=steps,logging_steps=20,
            eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
            metric_for_best_model='f1_macro',greater_is_better=True,save_total_limit=1,
            report_to='none',fp16=False,bf16=True)
        if a.mode=='smoke':kwargs.update(max_steps=2,eval_strategy='no',save_strategy='no',load_best_model_at_end=False,logging_steps=1)
        args=TrainingArguments(**kwargs)
        trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,
            processing_class=tokenizer,data_collator=DataCollatorWithPadding(tokenizer),compute_metrics=metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=hp['EARLY_STOPPING_PATIENCE'])] if a.mode=='train' else [])
        batch=next(iter(trainer.get_train_dataloader()))
        assert 'labels' in batch and 'sparse_attention_bias' not in batch
        del batch
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        result=trainer.train()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert math.isfinite(result.training_loss),'Non-finite training loss.'
        if a.mode=='smoke':
            report={'mode':'smoke only; exclude from research results','fold':fold,'dataset':dsname,
                'optimizer_steps':result.global_step,'training_loss':result.training_loss,
                'elapsed_seconds':elapsed,'sparse_enabled':False,'status':'PASS'}
            (fdir/'smoke_result.json').write_text(json.dumps(report,indent=2))
            print('SMOKE PASS:',json.dumps(report),flush=True)
        else:
            train_peak=float(torch.cuda.max_memory_allocated()/1024**2)
            test_ds=dataset(test)
            prediction=trainer.predict(test_ds)
            logits=prediction.predictions[0] if isinstance(prediction.predictions,tuple) else prediction.predictions
            y=test.label.map(label2id).to_numpy();pred=logits.argmax(axis=-1)
            out=test.copy();out['fold']=fold;out['label_id']=y;out['pred_id']=pred
            out['true_label']=[id2label[int(i)] for i in y];out['pred_label']=[id2label[int(i)] for i in pred]
            out['correct']=(y==pred).astype(int)
            out.to_csv(fdir/'predictions.csv',index=False)
            np.savez_compressed(fdir/'logits.npz',logits=logits,source_row_id=test.source_row_id.to_numpy())
            report={'dataset':dsname,'fold':fold,'sparse_enabled':False,**metrics((logits,y)),
                'train_rows_after_oversampling':len(train),'validation_rows':len(val),'test_rows':len(test),
                'training_time_seconds':elapsed,'peak_training_allocated_gpu_mb':train_peak,
                'best_checkpoint':trainer.state.best_model_checkpoint,'training_loss':result.training_loss}
            (fdir/'metrics.json').write_text(json.dumps(report,indent=2))
            (fdir/'classification_report.json').write_text(json.dumps(classification_report(y,pred,
                labels=list(range(len(labels))),target_names=labels,zero_division=0,output_dict=True),indent=2))
            trainer.state.save_to_json(str(fdir/'trainer_state.json'))
            (fdir/'COMPLETED.json').write_text(json.dumps({'fold':fold,'status':'completed','source_rows':len(test)}))
            print('FOLD COMPLETE:',json.dumps(report),flush=True)
        del trainer,model,train_ds,val_ds
        gc.collect();torch.cuda.empty_cache()
    if a.mode=='train':
        completed=sorted(root.glob('fold*/COMPLETED.json'))
        if len(completed)==10:
            predictions=pd.concat([pd.read_csv(f.parent/'predictions.csv',keep_default_na=False) for f in completed],ignore_index=True)
            source_rows=pd.read_csv(a.splits/dsname/'source_rows_and_groups.csv',keep_default_na=False)
            assert sorted(predictions.source_row_id.tolist())==source_rows.source_row_id.tolist()
            predictions.sort_values('source_row_id').to_csv(root/'all_folds_predictions.csv',index=False)
            summaries=pd.DataFrame([json.loads((f.parent/'metrics.json').read_text()) for f in completed])
            summaries.to_csv(root/'all_folds_summary.csv',index=False)
            pooled=metrics((np.eye(len(labels))[predictions.pred_id.to_numpy()],predictions.label_id.to_numpy()))
            pooled['fold_mean_macro_f1']=float(summaries.f1_macro.mean())
            pooled['fold_sd_macro_f1']=float(summaries.f1_macro.std(ddof=1))
            pooled['n']=len(predictions)
            (root/'pooled_and_fold_metrics.json').write_text(json.dumps(pooled,indent=2))
            print('ALL TEN FOLDS COMPLETE:',json.dumps(pooled),flush=True)

if __name__=='__main__':main()
