"""Experimental offline Slash ASR personalization. No production worker control."""
import argparse,contextlib,fcntl,os,time,json,uuid,sys,random,platform
from pathlib import Path
from datetime import datetime,timezone
from corpus import *
import scoring
HERE=Path(__file__).resolve().parent
def atomic(path,data,replace=False):
    p=Path(path);tmp=p.parent/('.'+uuid.uuid4().hex) if replace else p
    with tmp.open('xb') as f:
        f.write((json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno())
    if replace:os.replace(tmp,p)
def new_id():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
def overlaps(a,b):return a==b or a in b.parents or b in a.parents
def create(a):
    root=private(local(a.registry),True);base=local(a.base);dataset=private(local(a.dataset),True);hold=private(local(a.holdout))
    require(not any(overlaps(root,p) for p in (HERE,base,dataset,hold.parent)),'registry must be a separate owner-private directory outside code/data/model/holdout')
    require(not overlaps(dataset,hold.parent),'independent holdout must be outside corpus')
    require(not (root/'project.json').exists(),'project already initialized')
    space(root,a.min_free_gib)
    if a.mount is not None:require(os.path.ismount(a.mount) and root.stat().st_dev==Path(a.mount).stat().st_dev,'specified output mount missing')
    hold_rows,hold_fingerprint=metadata_holdout(hold,a.language)
    # Keep holdout recordings outside the trainable corpus even if the JSONL is elsewhere.
    require(all(not overlaps(dataset,r['audio']) and not overlaps(root,r['audio']) for r in hold_rows),'holdout audio must not reside in corpus/output')
    terms,terms_sha=read_terms(a.terms)
    conf=dict(schema=SCHEMA,base=str(base),base_files=base_fingerprint(base),dataset=str(dataset),holdout=str(hold),
        fixed=hold_fingerprint,language=a.language,terms=str(local(a.terms)) if a.terms else None,terms_sha=terms_sha,
        min_free_gib=a.min_free_gib,mount=str(local(a.mount)) if a.mount else None,device_id=root.stat().st_dev)
    print(json.dumps(dict(holdout=len(hold_rows),terms=len(terms),initialized=bool(a.execute),device='cpu'),ensure_ascii=False))
    if a.execute:atomic(root/'project.json',conf)
class Project:
    def __init__(self,root):
        self.root=private(local(root),True);self.config=json.loads(private(self.root/'project.json').read_text())
        c=self.config;require(c['schema']==SCHEMA,'unknown project format')
        self.base=local(c['base']);self.dataset=private(local(c['dataset']),True);self.language=c['language']
        self.guard()
        self.hold,self.fixed=metadata_holdout(local(c['holdout']),self.language)
        require(self.fixed==c['fixed'],'locked independent reference set changed')
        self.terms,self.terms_sha=read_terms(c['terms']);require(self.terms_sha==c['terms_sha'],'locked critical vocabulary changed; start a separate experiment')
    def guard(self):
        c=self.config;require(self.root.stat().st_dev==c['device_id'],'output filesystem changed')
        if c['mount']:require(os.path.ismount(c['mount']) and Path(c['mount']).stat().st_dev==self.root.stat().st_dev,'output mount missing')
        space(self.root,c['min_free_gib'])
    def verify_base(self):
        x=base_fingerprint(self.base);require(x==self.config['base_files'],'base weights/tokenizer changed');return x
    def export(self,p):
        return load_export(self.dataset,p,self.language,self.hold)
    def current(self):
        p=self.root/'selection.json'
        return json.loads(private(p).read_text()) if p.exists() else {'version':'base','history':[]}
    def version(self,name):
        d=private(self.root/'versions'/safe_id(name),True);v=json.loads(private(d/'version.json').read_text());f=private(d/'adapter.safetensors')
        require(v['version']==name and v['adapter_sha']==sha(f),'version or adapter bytes changed')
        return d,v
    @contextlib.contextmanager
    def lock(self):
        self.guard();p=self.root/'operations.lock'
        fd=os.open(p,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'r+b') as f:
            private(p);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
def runtime(p):
    # Per-process CPU only; no subprocess downloads, remote code, CUDA or ROCm.
    os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))*1024
    require(mem>=32*GIB,'at least 32 GiB available RAM required for experimental CPU training')
    import engine as e
    e.torch.manual_seed(8191);m,proc=e.load(p.base,p.language);require(m.device.type=='cpu','CPU required')
    return e,m,proc
def software(e):
    import transformers
    return dict(torch=e.torch.__version__,transformers=transformers.__version__,device='cpu',machine=platform.machine(),threads=4)
def train(p,a):
    sets,receipt=p.export(a.snapshot);print(json.dumps(dict(splits=summary(sets),eligible=ready(sets),executing=bool(a.execute))))
    if not a.execute:return
    require(ready(sets),'not enough confirmed diverse training/development data')
    with p.lock():
        import shutil
        old=p.current()['version'];pin=p.verify_base();consent(p.dataset,receipt)
        rows=sets['train'];dev=sets['dev']
        if old!='base':
            _,v=p.version(old);previous=set(v['train_pcm']);actual=previous&{r['pcm'] for r in rows}
            require(len(actual)>=min(len(previous),max(40,round(.20*len(previous)))),'insufficient retained representative old gold; new experiment needed')
        e,m,proc=runtime(p);e.inject(m);opt=e.torch.optim.AdamW(e.params(m).values(),lr=2e-5,weight_decay=0);scale=e.torch.amp.GradScaler('cuda',enabled=False)
        version=new_id();reg=p.root/'versions';reg.mkdir(mode=0o700,exist_ok=True);private(reg,True)
        temp=reg/('.wip-'+version);temp.mkdir(mode=0o700)
        try:
            best=e.valid_loss(m,proc,dev);hist=[{'epoch':0,'dev_loss':best}];saved=False
            for ep in (1,2):
                consent(p.dataset,receipt)
                mixed=list(rows);random.Random(8191+ep).shuffle(mixed)
                for i in range(0,len(mixed),4):
                    p.guard();e.train_window(m,proc,[(z['audio'],z['text']) for z in mixed[i:i+4]],opt,scale)
                val=e.valid_loss(m,proc,dev);hist.append({'epoch':ep,'dev_loss':val})
                if val>=best-1e-4:break
                best=val;saved=True;e.save(m,temp/'adapter.safetensors')
            require(saved,'no validation loss improvement; no candidate')
            consent(p.dataset,receipt)
            atomic(temp/'version.json',dict(version=version,schema=1,frozen_at=time.time(),base_files=pin,source_export=receipt,
                train_pcm=[z['pcm'] for z in rows],used_pcm=[z['pcm'] for z in rows+dev],used_groups=sorted({z['group'] for z in rows+dev}),
                used_sessions=sorted({z['session'] for z in rows+dev}),used_text=sorted({label_hash(text_gold(z['text'],p.language)) for z in rows+dev}),
                code=fingerprint_code(HERE),fixed=p.fixed,terms_sha=p.terms_sha,model_format='native-hf-decoder-qv-r4-a8',hyperparams=dict(rank=4,alpha=8,lr=2e-5,seed=8191,grad_acc=4,max_epochs=2),
                software=software(e),history=hist,adapter_sha=sha(temp/'adapter.safetensors')))
            os.rename(temp,reg/version);print('inactive candidate:',version)
        except BaseException:
            shutil.rmtree(temp,ignore_errors=True);raise
def candidates(p,version,sets):
    d,v=p.version(version);old=p.current()['version'];require(old!=version,'candidate already selected')
    refs=[('base',None)]+([] if old=='base' else [('previous',p.version(old))])+[('candidate',(d,v))]
    seen_pcm=set();seen_group=set();seen_session=set();seen_text=set()
    for _,a in refs:
        if a:
            z=a[1];seen_pcm.update(z['used_pcm']);seen_group.update(z['used_groups']);seen_session.update(z['used_sessions']);seen_text.update(z['used_text'])
    fresh=[r for r in sets['test'] if r['start']>v['frozen_at'] and r['pcm'] not in seen_pcm and r['group'] not in seen_group and r['session'] not in seen_session and label_hash(text_gold(r['text'],p.language)) not in seen_text]
    return d,v,old,refs,fresh
def evaluate(p,a):
    sets,receipt=p.export(a.snapshot);d,v,old,refs,fresh=candidates(p,a.version,sets)
    groups=len({r['group'] for r in fresh});days=len({int(r['start'])//86400 for r in fresh})
    print(json.dumps(dict(fresh=len(fresh),time_blocks=groups,days=days,fixed=len(p.hold),executing=bool(a.execute))))
    if not a.execute:return
    require(len(fresh)>=80 and groups>=8 and days>=3,'wait for independent prospective gold')
    with p.lock():
        pin=p.verify_base();require(old==p.current()['version'],'selection changed');consent(p.dataset,receipt)
        for _,r in refs:
            if r:
                z=r[1];require(z['base_files']==pin and z['fixed']==p.fixed and z['terms_sha']==p.terms_sha and z['code']==fingerprint_code(HERE),'stale experiment code/config')
                consent(p.dataset,z['source_export'])
        e,m,proc=runtime(p);e.inject(m);versions={name:e.load_file(str(r[0]/'adapter.safetensors'),device='cpu') for name,r in refs if r}
        pa=e.params(m)
        def switch(name):
            if name!='base':
                w=versions[name];require(w.keys()==pa.keys(),'adapter target mismatch')
                with e.torch.no_grad():
                    for k,t in pa.items():require(w[k].shape==t.shape and w[k].dtype==e.torch.float32 and e.torch.isfinite(w[k]).all(),'invalid adapter tensor')
                    for k,t in pa.items():t.copy_(w[k])
            for mod in m.modules():
                if isinstance(mod,e.Delta):mod.bypass=name=='base'
        rows=list(p.hold)+fresh;random.Random(997).shuffle(rows);labels=[a[0] for a in refs];metrics=[]
        # Warm each mode on synthetic tone, never peek at a test hypothesis to tune.
        import numpy as np
        x=np.zeros(3200,dtype=np.float32)
        for label in labels:
            switch(label)
            with e.torch.inference_mode():m.generate(**e.inputs(proc,x,m),max_new_tokens=1,do_sample=False)
        for i,r in enumerate(rows):
            p.guard();x=audio_array(r['audio']);out=dict(id=r['id'],group=r['group'],day=int(r['start'])//86400,part=r['part'])
            for label in labels[i%len(labels):]+labels[:i%len(labels)]:
                switch(label);hyp,ms=e.recognize(m,proc,x);out[label]=scoring.one(text_gold(r['text'],p.language),hyp,ms,p.terms)
            metrics.append(out)
        cons=consent(p.dataset,receipt);result=scoring.decide(metrics,old,bool(p.terms))
        report=dict(**result,schema=1,version=a.version,previous=old,source_export=receipt,
            adapter_sha=v['adapter_sha'],base_files=pin,code=fingerprint_code(HERE),fixed=p.fixed,terms_sha=p.terms_sha,
            software=software(e),rows=metrics)
        out=d/('eval-'+new_id()+'.json');atomic(out,report);print('PASS' if result['pass_gate'] else 'HOLD',out.name)
def qualified(p,name,report,expected_previous=None):
    d,v=p.version(name);r=private(local(report));require(r.parent==d and r.name.startswith('eval-'),'wrong report')
    g=json.loads(r.read_text());pin=p.verify_base();code=fingerprint_code(HERE)
    require(g['version']==name and g['adapter_sha']==v['adapter_sha'] and g['base_files']==v['base_files']==pin and g['fixed']==v['fixed']==p.fixed and g['code']==v['code']==code and g['terms_sha']==v['terms_sha']==p.terms_sha,'stale or mismatched evidence')
    if expected_previous is not None:require(g['previous']==expected_previous,'wrong baseline')
    require(g['pass_gate'] is True and not g['failures'] and scoring.decide(g['rows'],g['previous'],bool(p.terms))['pass_gate'],'acceptance failed')
    consent(p.dataset,v['source_export']);consent(p.dataset,g['source_export'])
    return d,g
def select(p,a):
    with p.lock():
        s=p.current();old=s['version'];d,g=qualified(p,a.version,a.report,old)
        require(a.version!=old,'already selected')
        print('would select' if not a.execute else 'selecting',a.version)
        if a.execute:
            atomic(p.root/'selection.json',dict(version=a.version,report=str(local(a.report)),history=s['history']+[{'version':old,'report':s.get('report')}]),True)
def rollback(p,a):
    with p.lock():
        s=p.current();history=s['history'];require(bool(history),'nothing to roll back')
        last=history[-1]
        if last['version']!='base':qualified(p,last['version'],last['report'])
        print('would roll back' if not a.execute else 'rolling back',last['version'])
        if a.execute:
            atomic(p.root/'release.json',dict(version='base'),True)
            atomic(p.root/'selection.json',dict(**last,history=history[:-1]),True)
def release(p,a):
    with p.lock():
        s=p.current();base=a.cmd=='unpublish';name='base' if base else s['version']
        if not base:
            require(name!='base','no selected personalization')
            d,g=qualified(p,name,s['report'])
        print('manual local trial release:',name,'executing:',bool(a.execute))
        if a.execute:atomic(p.root/'release.json',dict(version=name,report=s.get('report') if not base else None),True)
def trial(p,a):
    p.verify_base();s=p.current();rf=p.root/'release.json'
    r=json.loads(private(rf).read_text()) if rf.exists() else {'version':'base'}
    version=r['version'];file=local(a.audio)
    require(file.is_file() and file.suffix.lower() in ('.wav','.flac'),'local audio required')
    if version!='base':
        require(version==s['version'] and r['report']==s['report'],'release no longer matches selection; unpublish or republish')
        d,g=qualified(p,version,r['report'])
    if not a.execute:print('would run isolated CPU transcription with',version);return
    with p.lock():
        e,m,proc=runtime(p)
        if version!='base':
            require(g['software']==software(e),'evaluation runtime mismatch')
            e.install(m,d/'adapter.safetensors')
        # Existing dictation is never modified or restarted.
        hyp,ms=e.recognize(m,proc,audio_array(file));print(hyp);print('latency_ms',round(ms,1))
def main():
    os.umask(0o077);q=argparse.ArgumentParser(description=__doc__)
    sub=q.add_subparsers(dest='cmd',required=True)
    init=sub.add_parser('init')
    for name in ('base','dataset','holdout','registry'):init.add_argument('--'+name,required=True)
    init.add_argument('--language',choices=['Chinese','English'],default='Chinese');init.add_argument('--terms');init.add_argument('--mount');init.add_argument('--min-free-gib',type=int,default=5)
    for name in ('train','evaluate','select','rollback','publish','unpublish','trial','status'):
        p=sub.add_parser(name);p.add_argument('--registry',required=True)
        if name in ('train','evaluate'):p.add_argument('--snapshot',required=True)
        if name in ('evaluate','select'):p.add_argument('--version',required=True)
        if name=='select':p.add_argument('--report',required=True)
        if name=='trial':p.add_argument('--audio',required=True)
        if name!='status':p.add_argument('--execute',action='store_true',help='default: validate/plan only')
    init.add_argument('--execute',action='store_true');a=q.parse_args()
    if a.cmd=='init':
        require(a.min_free_gib>=5,'minimum free disk reserve is 5GiB')
        return create(a)
    p=Project(a.registry)
    if a.cmd=='status':
        print(json.dumps(dict(selected=p.current()['version'],release=json.loads(private(p.root/'release.json').read_text())['version'] if (p.root/'release.json').exists() else 'base',production='untouched')))
    else:({'train':train,'evaluate':evaluate,'select':select,'rollback':rollback,'publish':release,'unpublish':release,'trial':trial}[a.cmd])(p,a)
if __name__=='__main__':main()
