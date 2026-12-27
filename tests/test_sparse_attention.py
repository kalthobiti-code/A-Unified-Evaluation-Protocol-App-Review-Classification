"""CPU tests with randomly initialized tiny LLaMA; no model downloads."""
import tempfile
import unittest
import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig,get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (PreTrainedTokenizerFast,LlamaConfig,LlamaForSequenceClassification,
                          TrainingArguments,DataCollatorWithPadding)
from sparse_attention_fixed import (build_compound_attention_mask,CorrectedSparseCollator,
                                    CorrectedSparseTrainer)

torch.set_num_threads(1)

def tokenizer(side='right'):
    vocab={'[PAD]':0,'[UNK]':1,**{f'w{i}':i+2 for i in range(100)}}
    tk=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));tk.pre_tokenizer=Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk,pad_token='[PAD]',unk_token='[UNK]',padding_side=side)

def example(n=48,positions=(10,),label=0):
    return {'input_ids':list(range(2,n+2)),'attention_mask':[1]*n,'labels':label,
            'text':'raw text must not reach padding','source_row_id':99,
            'sparse_flag':int(bool(positions)),'keyword_positions':list(positions)}

def model(backend='eager',dora=False):
    torch.manual_seed(42)
    config=LlamaConfig(vocab_size=102,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,num_labels=2,pad_token_id=0,
        attention_dropout=0.0)
    config._attn_implementation=backend
    m=LlamaForSequenceClassification(config)
    if dora:
        m=get_peft_model(m,LoraConfig(r=4,lora_alpha=8,lora_dropout=0,bias='none',task_type='SEQ_CLS',
            target_modules=['q_proj','k_proj','v_proj','o_proj'],use_dora=True))
    return m

class MaskTests(unittest.TestCase):
    def test_causal_local_and_global_constraints(self):
        mask=build_compound_attention_mask(torch.ones(1,48),[[10]],[1],32)[0,0]
        allow=mask==0
        self.assertFalse(allow.triu(1).any())
        self.assertFalse(bool(allow[47,0]))
        self.assertTrue(bool(allow[47,10]))  # distant global key
        self.assertTrue(bool(allow[10,0]))   # global query, only its past
        self.assertFalse(bool(allow[10,47])) # keyword cannot see the future
        self.assertTrue(bool(allow[47,31]))
        self.assertFalse(bool(allow[47,30]))

    def test_no_keyword_fallback_is_full_causal(self):
        mask=build_compound_attention_mask(torch.ones(1,48),[[]],[0])[0,0]
        self.assertTrue(torch.equal(mask==0,torch.ones(48,48,dtype=torch.bool).tril()))

    def test_padding_and_left_position_mapping(self):
        for valid in [torch.tensor([[1,1,1,0,0]]),torch.tensor([[0,0,1,1,1]])]:
            mask=build_compound_attention_mask(valid,[[0]],[1],0)[0,0]
            positions=valid[0].bool().nonzero().flatten()
            padding=(~valid[0].bool()).nonzero().flatten()
            self.assertTrue(torch.isneginf(mask[positions[:,None],padding]).all())
            self.assertTrue((mask[positions[-1],positions[0]]==0).item())
            self.assertTrue(torch.isfinite(mask).any(dim=-1).all())

    def test_invalid_metadata_fails(self):
        for positions,flags in [([[]],[1]),([[8]],[1]),([[0]],[0])]:
            with self.assertRaises(ValueError):build_compound_attention_mask(torch.ones(1,4),positions,flags)

class PipelineTests(unittest.TestCase):
    def test_bf16_mask_and_model_precision(self):
        tk=tokenizer();m=model('sdpa',dora=True).to(torch.bfloat16).train()
        collator=CorrectedSparseCollator(tokenizer=tk,mask_dtype=torch.bfloat16)
        batch=collator([example(48,(10,)),example(24,(),1)])
        self.assertEqual(batch['attention_mask'].dtype,torch.bfloat16)
        self.assertTrue(torch.isneginf(batch['attention_mask']).any())
        result=m(**batch);self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        with tempfile.TemporaryDirectory() as tmp:
            args=TrainingArguments(output_dir=tmp,use_cpu=True,report_to='none',remove_unused_columns=False)
            auto=CorrectedSparseCollator(tokenizer=tk)
            CorrectedSparseTrainer(model=m,args=args,data_collator=auto)
            self.assertEqual(auto.mask_dtype,torch.bfloat16)

    def test_metadata_and_raw_text_handling(self):
        row=example()
        batch=CorrectedSparseCollator(tokenizer=tokenizer())([row])
        self.assertEqual(batch['attention_mask'].ndim,4)
        self.assertTrue(torch.isneginf(batch['attention_mask']).any())
        self.assertEqual(set(batch),{'input_ids','attention_mask','labels'})
        self.assertIn('keyword_positions',row) # original example not mutated
        with self.assertRaises(ValueError):
            CorrectedSparseCollator(tokenizer=tokenizer())([{'input_ids':[2,3],'attention_mask':[1,1]}])

    def test_whole_batch_fallback_matches_native_logits(self):
        tk=tokenizer();m=model().eval();rows=[example(48,()),example(24,(),1)]
        fixed=CorrectedSparseCollator(tokenizer=tk)(rows)
        dense=DataCollatorWithPadding(tk)([{k:v for k,v in r.items() if k in {'input_ids','attention_mask','labels'}} for r in rows])
        self.assertEqual(fixed['attention_mask'].ndim,2)
        with torch.no_grad():a=m(**fixed).logits;b=m(**dense).logits
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_actual_attention_probabilities_and_backward(self):
        for backend in ['eager','sdpa']:
            m=model(backend).train();rows=[example(48,(10,)),example(24,(),1)]
            batch=CorrectedSparseCollator(tokenizer=tokenizer())(rows)
            output=m(**batch,output_attentions=backend=='eager')
            self.assertTrue(torch.isfinite(output.loss))
            if backend=='eager':
                for attention in output.attentions:
                    self.assertTrue((attention[0,:,47,0]==0).all())
                    self.assertTrue((attention[0,:,47,10]>0).all())
                    self.assertTrue((attention[0,:,10,47]==0).all())
                    self.assertTrue((attention[1,:,:24,24:]==0).all())
            output.loss.backward()
            grads=[p.grad for p in m.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_mixed_batch_fallback_matches_native(self):
        for side in ['right','left']:
            tk=tokenizer(side);m=model().eval();rows=[example(48,(10,)),example(24,(),1)]
            fixed=CorrectedSparseCollator(tokenizer=tk)(rows)
            dense=DataCollatorWithPadding(tk)([{k:v for k,v in r.items() if k in {'input_ids','attention_mask','labels'}} for r in rows])
            with torch.no_grad():a=m(**fixed).logits;b=m(**dense).logits
            torch.testing.assert_close(a[1],b[1],rtol=1e-5,atol=1e-6)
            self.assertGreater(float((a[0]-b[0]).abs().max()),1e-8)

    def test_trainer_eval_unlabelled_predict_and_dora_step(self):
        tk=tokenizer();m=model('sdpa',dora=True)
        rows=[example(48,(10,),0),example(40,(8,),1)]
        ds=Dataset.from_list(rows)
        with tempfile.TemporaryDirectory() as tmp:
            args=TrainingArguments(output_dir=tmp,use_cpu=True,remove_unused_columns=False,
                report_to='none',max_steps=1,per_device_train_batch_size=2,per_device_eval_batch_size=2,
                save_strategy='no',logging_strategy='no',disable_tqdm=True)
            trainer=CorrectedSparseTrainer(model=m,args=args,train_dataset=ds,eval_dataset=ds,
                processing_class=tk,data_collator=CorrectedSparseCollator(tokenizer=tk))
            batch=next(iter(trainer.get_train_dataloader()))
            self.assertEqual(batch['attention_mask'].ndim,4)
            self.assertTrue(torch.isneginf(batch['attention_mask'][0,0,47,0]))
            captured=[]
            def hook(module,args,kw):
                mask=kw.get('attention_mask')
                if mask is not None:captured.append(mask.detach().clone())
            layer=next(v for v in m.modules() if v.__class__.__name__=='LlamaAttention')
            handle=layer.register_forward_pre_hook(hook,with_kwargs=True)
            try:
                result=trainer.train()
                self.assertTrue(np.isfinite(result.training_loss))
                evaluated=trainer.evaluate()
                self.assertTrue(np.isfinite(evaluated['eval_loss']))
                predicted=trainer.predict(ds.remove_columns('labels'))
                self.assertEqual(predicted.predictions.shape,(2,2))
            finally:handle.remove()
            self.assertTrue(captured)
            self.assertTrue(all(mask.ndim==4 for mask in captured))
            self.assertTrue(all(torch.isneginf(mask[0,0,39,0]) for mask in captured))
            bad_args=TrainingArguments(output_dir=tmp,use_cpu=True,report_to='none')
            with self.assertRaises(ValueError):
                CorrectedSparseTrainer(model=m,args=bad_args,data_collator=CorrectedSparseCollator(tokenizer=tk))

if __name__=='__main__':unittest.main(verbosity=2)
