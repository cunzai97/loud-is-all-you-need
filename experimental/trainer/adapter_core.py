"""Shared, inference-safe LoRA implementation; no environment or model imports."""
import math,re
import torch
from torch import nn
from safetensors.torch import load_file,save_file

class Delta(nn.Module):
    def __init__(self, original, rank=4, alpha=8):
        super().__init__()
        self.original=original
        kw=dict(dtype=torch.float32, device=original.weight.device)
        self.A=nn.Parameter(torch.empty(rank,original.in_features,**kw))
        self.B=nn.Parameter(torch.zeros(original.out_features,rank,**kw))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.scale=alpha/rank
    def forward(self,x):
        base=self.original(x)
        if getattr(self,"bypass",False):return base
        # Keep FP32 master + gradients. No adaptation to the audio encoder/projector.
        return base+(nn.functional.linear(nn.functional.linear(x.float(),self.A),self.B)*self.scale).to(base.dtype)

def inject(model):
    model.requires_grad_(False)
    names=[n for n,m in model.named_modules() if re.fullmatch(r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)',n) and isinstance(m,nn.Linear)]
    if len(names)!=2*model.config.text_config.num_hidden_layers: raise ValueError('decoder module mismatch')
    for n in names:
        parent,key=n.rsplit('.',1); p=model.get_submodule(parent); setattr(p,key,Delta(getattr(p,key)))
    return names

def params(m):
    return {k:p for k,p in m.named_parameters() if p.requires_grad}

def save(m,path):
    save_file({k:p.detach().cpu().contiguous() for k,p in params(m).items()},str(path))

def restore(m,path):
    actual=load_file(str(path),device='cpu'); want=params(m)
    if actual.keys()!=want.keys():raise ValueError('adapter target mismatch')
    with torch.no_grad():
        for k,p in want.items():
            v=actual[k]
            if v.dtype!=torch.float32 or v.shape!=p.shape or not torch.isfinite(v).all():raise ValueError('bad adapter tensor')
        for k,p in want.items(): p.copy_(actual[k])

def detach(m):
    for name,mod in list(m.named_modules()):
        if isinstance(mod,Delta):
            pp,key=name.rsplit('.',1)
            setattr(m.get_submodule(pp),key,mod.original)

def install(m,path):
    # All tensor checks are performed before any parameter copying by restore.
    try:
        inject(m)
        restore(m,path)
        m.requires_grad_(False)
        m.eval()
    except BaseException:
        detach(m)
        raise
