"""Corrected dense-mask implementation of compound sparse attention.

Full-sequence classification only: no KV-cache/generation support. Supports
Transformers eager/SDPA backends. This materializes a dense O(B*L^2) mask;
it does not claim sparse-kernel memory savings or faster computation.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import DataCollatorWithPadding, Trainer


def build_compound_attention_mask(padding_mask, keyword_positions, sparse_flags,
                                  band_width=32):
    """Return additive float32 [B,1,L,L] mask: 0 allowed, -inf blocked.

    Keywords use indices in the unpadded token sequence. Local radius is
    band_width//2, preserving the archived local-band definition. All real
    query/key pairs remain causal and cannot attend to padding keys. A padded
    query may attend only to itself to avoid an entirely masked softmax row;
    these unused query positions cannot influence real-token outputs.
    """
    if padding_mask.ndim!=2 or not torch.all((padding_mask==0)|(padding_mask==1)):
        raise ValueError('Expected binary 2D padding mask.')
    if band_width<0 or not isinstance(band_width,int):
        raise ValueError('band_width must be a nonnegative integer.')
    batch,length=padding_mask.shape
    if not length or len(keyword_positions)!=batch or len(sparse_flags)!=batch:
        raise ValueError('Invalid mask/metadata dimensions.')
    valid=padding_mask.bool()
    if not valid.any(dim=1).all():
        raise ValueError('Empty or entirely padded sequences are unsupported.')
    keyword=torch.zeros_like(valid)
    active=torch.zeros(batch,dtype=torch.bool,device=padding_mask.device)
    for b,(positions,flag) in enumerate(zip(keyword_positions,sparse_flags)):
        positions=[int(v) for v in positions]
        flag=int(flag)
        if flag not in (0,1) or bool(flag)!=bool(positions):
            raise ValueError('Sparse flag and keyword positions disagree.')
        valid_indices=valid[b].nonzero(as_tuple=False).flatten()
        if any(i<0 or i>=len(valid_indices) for i in positions):
            raise ValueError('Keyword position lies outside the unpadded sequence.')
        if positions:
            keyword[b,valid_indices[positions]]=True
            active[b]=True
    q=torch.arange(length,device=padding_mask.device)[:,None]
    k=torch.arange(length,device=padding_mask.device)[None,:]
    causal=(k<=q)[None,:,:]
    local=(q-k).abs()<=band_width//2
    sparse_pattern=local[None,:,:]|keyword[:,:,None]|keyword[:,None,:]
    pattern=(~active[:,None,None])|sparse_pattern
    allowed=causal & valid[:,None,:] & pattern & valid[:,:,None]
    # Padding-query diagonal sentinel; never permits a real query to see padding.
    allowed=allowed|((~valid)[:,:,None]&torch.eye(length,dtype=torch.bool,
                                               device=padding_mask.device)[None,:,:])
    result=torch.zeros((batch,length,length),dtype=torch.float32,device=padding_mask.device)
    result.masked_fill_(~allowed,float('-inf'))
    return result[:,None,:,:]


@dataclass
class CorrectedSparseCollator(DataCollatorWithPadding):
    sparse_enabled: bool=True
    band_width: int=32
    mask_dtype: Optional[torch.dtype]=None
    last_statistics: Optional[dict]=None

    def __call__(self,features):
        # Work on copies: do not mutate Dataset examples or strip metadata in place.
        rows=[dict(f) for f in features]
        if not rows:raise ValueError('Empty batch.')
        if self.sparse_enabled:
            if any('sparse_flag' not in f or 'keyword_positions' not in f for f in rows):
                raise ValueError('Sparse metadata missing. Use remove_unused_columns=False and preserve tokenizer metadata.')
            flags=[int(f['sparse_flag']) for f in rows]
            positions=[list(f['keyword_positions']) for f in rows]
        else:
            flags=[0]*len(rows);positions=[[] for _ in rows]
        allowed_keys={'input_ids','attention_mask','labels','label'}
        model_rows=[{k:v for k,v in f.items() if k in allowed_keys} for f in rows]
        batch=super().__call__(model_rows)
        padding_mask=batch['attention_mask']
        if self.sparse_enabled:
            mask=build_compound_attention_mask(padding_mask,positions,flags,self.band_width)
            dtype=self.mask_dtype or torch.float32
            if dtype not in (torch.float32,torch.float64,torch.float16,torch.bfloat16):
                raise ValueError('mask_dtype must be a floating-point torch dtype.')
            mask=mask.to(dtype=dtype)
            # Exact native 2D-mask path for a whole batch with no matched keywords.
            if any(flags):batch['attention_mask']=mask
            self.last_statistics={'matched_samples':sum(flags),'batch_size':len(rows),
                'nonfinite_mask_entries':int(torch.isneginf(mask).sum()),
                'mask_dimensions':batch['attention_mask'].ndim}
        else:
            self.last_statistics={'matched_samples':0,'batch_size':len(rows),'mask_dimensions':2}
        # The actual attention_mask is consumed in train, evaluation AND unlabelled
        # prediction; no compute_loss-only forward hook is required.
        return batch


class CorrectedSparseTrainer(Trainer):
    """Reject silent metadata dropping and unsupported mask backends."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.args.remove_unused_columns:
            raise ValueError('Set TrainingArguments(remove_unused_columns=False).')
        if not isinstance(self.data_collator,CorrectedSparseCollator):
            raise TypeError('Use CorrectedSparseCollator.')
        backend=getattr(self.model.config,'_attn_implementation',None)
        backends=set(backend.values()) if isinstance(backend,dict) else {backend}
        if not backends or not backends<={'eager','sdpa'}:
            raise ValueError('Corrected 4D mask requires an explicit eager or sdpa backend; received '+repr(backend))
        # Fused CUDA SDPA kernels may require bias/query dtypes to match even
        # where the CPU math backend accepts float32 bias with BF16 queries.
        if self.args.bf16:
            dtype=torch.bfloat16
        elif self.args.fp16:
            dtype=torch.float16
        else:
            dtype=self.model.get_input_embeddings().weight.dtype
        if self.data_collator.mask_dtype is None:
            self.data_collator.mask_dtype=dtype
        elif self.data_collator.mask_dtype!=dtype:
            raise ValueError('Collator mask dtype disagrees with model/training precision: '
                             +repr(self.data_collator.mask_dtype)+' vs '+repr(dtype))
