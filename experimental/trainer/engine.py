"""Offline native Transformers Qwen3-ASR, decoder-only LoRA. No external calls."""
import os, math, re, time
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
from safetensors.torch import load_file, save_file

from adapter_core import Delta,inject,params,save,restore,detach,install
from safetensors.torch import load_file

def load(base,language='Chinese'):
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    proc=AutoProcessor.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    if not hasattr(proc.feature_extractor,'n_window'):
        proc.feature_extractor=Qwen3ASRFeatureExtractor.from_pretrained(base,local_files_only=True)
    m=AutoModelForMultimodalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
        dtype=torch.float32,device_map='cpu',attn_implementation='sdpa').eval()
    if m.config.model_type!='qwen3_asr':raise ValueError('unsupported model')
    proc._slash_language=language
    return m,proc

def inputs(proc,x,m):
    if len(x)<1600 or len(x)>16000*60 or x.ndim!=1 or not np.isfinite(x).all():raise ValueError('audio outside bounds')
    msg=[[{'role':'system','content':[{'type':'text','text':proc._slash_language}]},{'role':'user','content':[{'type':'audio','audio':x}]}]]
    return dict(proc.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True).to(m.device,m.dtype))

def append_targets(prefix_ids,mask,targets):
    # Single-example microbatch. Use ATTENTION mask, never EOS==PAD token identity.
    # Strip either left/right padding *before* append, mask prefix, keep true EOS.
    if prefix_ids.shape[0]!=1:raise ValueError('batch size must equal one')
    kept=prefix_ids[0,mask[0].bool()]
    if not len(kept) or not targets: raise ValueError('empty prefix/label')
    t=torch.tensor(targets,device=kept.device,dtype=torch.long)
    ids=torch.cat([kept,t])[None]
    labs=torch.cat([torch.full_like(kept,-100),t])[None]
    return ids,torch.ones_like(ids),labs

def batch(m,p,x,text):
    if not text.startswith('language '+p._slash_language+'<asr_text>') or not text.split('<asr_text>',1)[1].strip():raise ValueError('invalid target')
    inp=inputs(p,x,m)
    tok=p.tokenizer
    targets=tok.encode(text,add_special_tokens=False)+[tok.convert_tokens_to_ids('<|im_end|>')]
    if len(targets)>512:raise ValueError('target exceeds serving budget')
    inp['input_ids'],inp['attention_mask'],inp['labels']=append_targets(inp['input_ids'],inp['attention_mask'],targets)
    return inp,len(targets)

def train_window(m,p,items,optimizer,scaler):
    # Weighted sum of token CE / total supervised tokens in this ACTUAL window, also final short window.
    from corpus import audio_array
    batches=[batch(m,p,audio_array(a) if not isinstance(a,np.ndarray) else a,t) for a,t in items]
    weight=sum(n for _,n in batches)
    optimizer.zero_grad(set_to_none=True); total=0.0
    for inp,n in batches:
        out=m(**inp,use_cache=False); loss=out.loss
        if not torch.isfinite(loss.detach()):raise ValueError('non-finite loss')
        total+=loss.detach().item()*n;scaler.scale(loss*(n/weight)).backward();del out,loss
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(list(params(m).values()),1.,error_if_nonfinite=True)
    if float(norm)==0:raise ValueError('zero LoRA gradient')
    scaler.step(optimizer);scaler.update()
    return total/weight,float(norm)

@torch.inference_mode()
def valid_loss(m,p,rows):
    from corpus import audio_array
    total=n=0
    for row in rows:
        b,k=batch(m,p,audio_array(row['audio']),row['text'])
        loss=m(**b,use_cache=False).loss.item()
        if not math.isfinite(loss):raise ValueError('non-finite validation loss')
        total+=loss*k;n+=k
    if not n:raise ValueError('no validation rows')
    return total/n

@torch.inference_mode()
def recognize(m,p,x):
    t=time.perf_counter()
    inp=inputs(p,x,m);prefix=inp['input_ids'].shape[1]
    budget=min(512,max(256,math.ceil(len(x)/16000*12/32)*32))
    eos=m.generation_config.eos_token_id or m.config.eos_token_id
    if isinstance(eos,int):eos=[eos]
    for limit in ([budget,512] if budget<512 else [512]):
        seq=m.generate(**inp,max_new_tokens=limit,do_sample=False)[:,prefix:]
        if seq.numel() and int(seq[0,-1]) in eos:break
    else:raise ValueError('generation truncated; cannot count as a successful test')
    hyp=p.decode(seq,return_format='transcription_only')[0] or ''
    return str(hyp),(time.perf_counter()-t)*1000
