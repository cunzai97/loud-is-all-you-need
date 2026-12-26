"""Optional actual local model CPU smoke. Synthetic tone only; never releases an adapter."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
    OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import argparse,tempfile,time,json
from pathlib import Path
from corpus import local,private,space,require,GIB,base_fingerprint
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--scratch',required=True);p.add_argument('--execute',action='store_true')
    a=p.parse_args();base=local(a.base);scratch=private(local(a.scratch),True);space(scratch,5)
    if not a.execute:print('would run a single synthetic CPU optimization and restore test; no weights saved permanently');return
    mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))*1024;require(mem>=32*GIB,'leave RAM headroom')
    base_fingerprint(base)
    import numpy as np
    import engine as e
    t=time.monotonic();e.torch.manual_seed(802);m,proc=e.load(base,'Chinese')
    x=(np.sin(np.arange(4800,dtype=np.float32)*0.035)*0.1).astype(np.float32)
    text='language Chinese<asr_text>离线合成测试'
    inp=e.batch(m,proc,x,text)[0];inp.pop('labels')
    def logits():
        with e.torch.inference_mode():return m(**inp,use_cache=False).logits[:,-1,:].detach().clone()
    before=logits();names=e.inject(m);p=e.params(m)
    assert e.torch.equal(before,logits())
    e.train_window(m,proc,[(x,text)],e.torch.optim.AdamW(p.values(),lr=2e-5),e.torch.amp.GradScaler('cuda',enabled=False))
    after=logits();assert not e.torch.equal(before,after)
    with tempfile.TemporaryDirectory(dir=scratch,prefix='synthetic-') as d:
        f=Path(d)/'ephemeral.safetensors';e.save(m,f);e.detach(m);assert e.torch.equal(before,logits())
        e.install(m,f);assert e.torch.equal(after,logits());e.detach(m);assert e.torch.equal(before,logits())
    # Only generic runtime facts, no input path, hashes, hardware serial, or personal diagnostics.
    print(json.dumps(dict(result='PASS',device='cpu',synthetic_only=True,target_modules=len(names),save_restore_exact=True,rollback_exact=True,release_written=False,seconds=round(time.monotonic()-t,2))))
if __name__=='__main__':
    os.umask(0o077);main()
