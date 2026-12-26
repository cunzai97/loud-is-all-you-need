"""Offline synthetic fixtures and mock artifacts. No user's audio, network, or GPU."""
import contextlib,json,os,sqlite3,sys,tempfile,time,unittest,subprocess,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import corpus as c
import trainer as t
import scoring as s
ROOT=Path(__file__).resolve().parent
os.umask(0o077)
def file(p,value):
    p.write_text(json.dumps(value))
def pcm_fixture(p,i,ms=300):
    x=(np.sin(np.arange(ms*16)*(.02+i*.001))*400).astype('<i2')
    sf.write(p,x,16000,subtype='PCM_16');os.chmod(p,0o600)
    return c.pcm(p)[0]
def invoke(*args,ok=True):
    cmd=[sys.executable,'-B',str(ROOT/'trainer.py'),*map(str,args)]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
    if ok and result.returncode:raise AssertionError(result.stderr)
    if not ok and result.returncode==0:raise AssertionError('command should have been rejected')
    return result.stdout
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT.parent,prefix=".slash-portability-test-");self.root=Path(self.tmp.name)
        for p in ('weights','data','data/audio','data/exports','data/exports/snap','benchmark','registry'):
            (self.root/p).mkdir(mode=0o700)
        self.base=self.root/'weights';self.data=self.root/'data';self.reg=self.root/'registry';self.hold=self.root/'benchmark'/'fixed.jsonl';self.snap=self.data/'exports'/'snap'
        file(self.base/'config.json',{'model_type':'qwen3_asr'});(self.base/'model.safetensors').write_bytes(b'synthetic placeholder, never loaded')
        vals=[]
        for i in range(20):
            a=self.hold.parent/(str(i)+'.wav');pcm_fixture(a,i+100)
            vals.append(dict(id='ref'+str(i),session_id='h'+str(i//4),session_start_unix=100*86400+3600*(i//4),audio=str(a),
                             text='language Chinese<asr_text>独立人工确认示例'+str(i),human_confirmed=True))
        self.hold.write_text('\n'.join(map(json.dumps,vals))+'\n')
        db=self.data/'dataset.sqlite3';con=sqlite3.connect(db)
        con.executescript('PRAGMA user_version=1; CREATE TABLE samples(id TEXT PRIMARY KEY, review_status TEXT, gold_revision INTEGER, gold TEXT, pcm_sha256 TEXT, flac_sha256 TEXT);')
        rows=[];streams={'train':[],'validation':[]}
        for i in range(9):
            group=200*86400+1800*i;k='train' if i<4 else 'validation'
            ident='clip'+str(i);audio=self.data/'audio'/(ident+'.flac');d=pcm_fixture(audio,i);b=c.sha(audio);gold='经过人工确认的另一条录音'+str(i)
            v=dict(id=ident,session_id='s'+str(i),session_started_at=group,gold_revision=1,gold=gold,pcm_sha256=d,flac_sha256=b,audio=str(audio),split=k,duration_ms=300)
            rows.append(v);streams[k].append(dict(audio=str(audio),text='language Chinese<asr_text>'+gold))
            con.execute('INSERT INTO samples VALUES(?,?,?,?,?,?)',(ident,'confirmed',1,gold,d,b))
        con.commit();con.close();os.chmod(db,0o600)
        dig={}
        for k,v in streams.items():
            f=self.snap/(k+'.jsonl');f.write_text('\n'.join(map(json.dumps,v))+'\n');dig[f.name]=c.sha(f)
        file(self.snap/'manifest.json',dict(schema_version=1,source='local-voiced-explicit-human-confirmed',samples=rows,file_sha256=dig))
        self.init=['init','--base',self.base,'--dataset',self.data,'--holdout',self.hold,'--registry',self.reg,'--min-free-gib',35]
        invoke(*self.init,'--execute')
    def tearDown(self):self.tmp.cleanup()
    def test_cli_guards(self):
        status=json.loads(invoke('status','--registry',self.reg));self.assertEqual(status['selected'],'base');self.assertEqual(status['release'],'base')
        plan=json.loads(invoke('train','--registry',self.reg,'--snapshot',self.snap));self.assertFalse(plan['eligible']);self.assertEqual(sum(v['n'] for v in plan['splits'].values()),9)
        invoke('train','--registry',self.reg,'--snapshot',self.snap,'--execute',ok=False)
        self.assertFalse((self.reg/'versions').exists())
    def test_review_revoked(self):
        with sqlite3.connect(self.data/'dataset.sqlite3') as db:db.execute("UPDATE samples SET review_status='pending' WHERE id='clip0'")
        invoke('train','--registry',self.reg,'--snapshot',self.snap,ok=False)
    def test_modified_manifest(self):
        p=self.snap/'train.jsonl';p.write_text(p.read_text()+' ');invoke('train','--registry',self.reg,'--snapshot',self.snap,ok=False)
    def test_holdout_change(self):
        self.hold.write_text(self.hold.read_text()+'\n');invoke('status','--registry',self.reg,ok=False)
    def test_base_change(self):
        (self.base/'model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'base weights'):t.Project(self.reg).verify_base()
    def test_gate_and_rollback(self):
        p=t.Project(self.reg);_,receipt=p.export(self.snap)
        rows=[]
        for part,N in [('fixed',24),('test',100)]:
            for i in range(N):
                ref='Do not use 12 items today' if i%2 else 'An ordinary sample sentence'
                rows.append(dict(id=str(i),part=part,group=str(i//4),day=i//15,base=s.one(ref,ref[:-2],10),candidate=s.one(ref,ref,9)))
        g=s.decide(rows);self.assertTrue(g['pass_gate'])
        # Report is only an artificial gate fixture; the fake adapter cannot be loaded.
        vd=self.reg/'versions'/'test-candidate';vd.mkdir(parents=True,mode=0o700);os.chmod(vd.parent,0o700)
        adapter=vd/'adapter.safetensors';adapter.write_bytes(b'not a tensor file')
        v=dict(version='test-candidate',base_files=p.config['base_files'],code=c.fingerprint_code(ROOT),fixed=p.fixed,terms_sha=p.terms_sha,adapter_sha=c.sha(adapter),source_export=receipt)
        file(vd/'version.json',v)
        report=vd/'eval-fixture.json';file(report,dict(**v,**g,previous='base',rows=rows,software={'fixture':True}))
        invoke('select','--registry',self.reg,'--version','test-candidate','--report',report,'--execute')
        invoke('publish','--registry',self.reg,'--execute')
        self.assertEqual(json.loads(invoke('status','--registry',self.reg))['release'],'test-candidate')
        invoke('rollback','--registry',self.reg,'--execute')
        self.assertEqual(json.loads(invoke('status','--registry',self.reg))['release'],'base')
        rows[0]['candidate']['num_bad']+=1;self.assertFalse(s.decide(rows)['pass_gate'])
        adapter.write_bytes(b'corrupted')
        invoke('select','--registry',self.reg,'--version','test-candidate','--report',report,'--execute',ok=False)
    def test_fixed_contamination(self):
        p=t.Project(self.reg);sets,_=p.export(self.snap);row=sets['train'][0]
        q=dict(p.hold[0]);q['pcm']=row['pcm']
        with self.assertRaisesRegex(ValueError,'contamination'):c.load_export(self.data,self.snap,'Chinese',[q]+p.hold[1:])
    def test_padded_masks_and_adapter(self):
        # Small artificial model: exact shapes, no network or real audio.
        os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
        import torch
        from adapter_core import Delta
        from engine import append_targets
        ids=torch.tensor([[0,12,13]]);mask=torch.tensor([[0,1,1]])
        x,a,l=append_targets(ids,mask,[44,0]);self.assertEqual(l.tolist(),[[-100,-100,44,0]])
        x,a,l=append_targets(torch.tensor([[12,13,0]]),torch.tensor([[1,1,0]]),[44,0]);self.assertEqual(l.tolist(),[[-100,-100,44,0]])
        base=torch.nn.Linear(3,2);z=torch.ones((1,3));m=Delta(base,rank=1);self.assertTrue(torch.equal(m(z),base(z)))
        with torch.no_grad():m.B.fill_(.5)
        self.assertFalse(torch.equal(m(z),base(z)))
        for ns in ([2,5,3],[1],[5,2]):
            p=torch.tensor(.2,requires_grad=True);q=p.detach().clone().requires_grad_()
            a=[torch.arange(n,dtype=torch.float)+i/3 for i,n in enumerate(ns)]
            for x in a:(((p-x)**2).mean()*len(x)/sum(ns)).backward()
            ((q-torch.cat(a))**2).mean().backward();self.assertTrue(torch.allclose(p.grad,q.grad,atol=1e-6))
if __name__=='__main__':unittest.main(verbosity=2)
