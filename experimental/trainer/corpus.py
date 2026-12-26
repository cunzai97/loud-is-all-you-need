"""Local-only validated corpus adapters. The only labels accepted are explicitly reviewed human transcripts."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,os,re,shutil,sqlite3,stat,unicodedata,math
import numpy as np
import soundfile as sf
GIB=2**30
SCHEMA='slash-trainer-project-v1'
def require(cond,msg):
    if not cond:raise ValueError(msg)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def stamp(t):
    require(isinstance(t,(int,float)) and math.isfinite(t) and t>0,'invalid Unix time')
    return float(t)
def cluster(t):return str(int(stamp(t))//1800)
def label_hash(s):return digest(norm(s).encode())
def safe_id(n):
    require(isinstance(n,str) and re.fullmatch('[A-Za-z0-9_-]{1,120}',n),'bad id');return n
def private(path, directory=False):
    p=Path(path);st=p.lstat()
    require((stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)) and st.st_uid==os.getuid() and stat.S_IMODE(st.st_mode)==(0o700 if directory else 0o600) and (directory or st.st_nlink==1),'expected owner-private 0700 directory or 0600 regular file')
    return p
def local(p):
    p=Path(p).expanduser().absolute();require(p.resolve()==p,'use a real, local absolute path (no symbolic links)');return p
def text_gold(s,language):
    prefix=f'language {language}<asr_text>'
    require(isinstance(s,str) and s.startswith(prefix),'explicit language prefix required')
    t=s[len(prefix):]
    require(bool(norm(t)) and len(t)<=1500 and '<|' not in t and '<asr_text>' not in t and not any(ord(x)<32 and x not in '\n\t' for x in t),'invalid reviewed transcript')
    return t
def samples16(p):
    # Never allocate using the reported untrusted frame count; streaming FLAC may omit it.
    chunks=[];n=0
    with sf.SoundFile(p) as f:
        require(f.channels==1 and f.samplerate==16000 and f.subtype=='PCM_16','expected mono PCM_16 WAV or FLAC at 16000Hz')
        while True:
            x=f.read(16000,dtype='int16')
            if not len(x):break
            n+=len(x);require(n<=60*16000,'audio too long');chunks.append(x)
    require(n>=1600,'audio too short');return np.concatenate(chunks).astype('<i2',copy=False)
def audio_array(p):return samples16(p).astype('float32')/32768.
def pcm(p):
    x=samples16(p);return digest(x.tobytes()),round(len(x)/16)
def base_fingerprint(path):
    p=local(path);require(p.is_dir(),'missing local base directory')
    files={}
    for f in sorted(p.iterdir()):
        if f.suffix.lower() in ('.safetensors','.json','.jinja','.txt','.model','.tiktoken','.vocab'):
            require(f.is_file() and not f.is_symlink(),'model file must be materialized, not a symlink')
            files[f.name]=sha(f)
    require('config.json' in files and any(k.endswith('.safetensors') for k in files),'local safetensors checkpoint required')
    conf=json.loads((p/'config.json').read_text())
    require(conf.get('model_type')=='qwen3_asr','only native HF Qwen3-ASR checkpoints')
    return files
def space(registry,min_free_gib):
    require(shutil.disk_usage('/').free>=5*GIB and shutil.disk_usage(registry).free>=min_free_gib*GIB,'insufficient disk headroom')
def lines(p):
    return [json.loads(s) for s in private(p).read_text().splitlines() if s.strip()]
def metadata_holdout(p,language):
    rows=[];seen=set();txt=set();ids=set()
    for r in lines(p):
        require(r.get('human_confirmed') is True,'holdout needs human-verified verbatim gold')
        i=safe_id(r['id']);session=safe_id(r['session_id']);t=stamp(r['session_start_unix']);a=private(local(r['audio']))
        require(a.suffix.lower() in ('.wav','.flac'),'holdout WAV/FLAC only')
        transcript=text_gold(r['text'],language);dig,ms=pcm(a)
        require(i not in ids and dig not in seen and label_hash(transcript) not in txt,'duplicate holdout recording/text/id')
        ids.add(i);seen.add(dig);txt.add(label_hash(transcript))
        rows.append(dict(id=i,session=session,group=cluster(t),start=t,text=r['text'],audio=a,pcm=dig,ms=ms,part='fixed'))
    require(len(rows)>=20 and len({r['group'] for r in rows})>=3,'need independent reference benchmark: 20 verified clips, 3 time blocks')
    return rows,dict(manifest=sha(p),audio={r['id']:r['pcm'] for r in rows})
def read_terms(path):
    if path is None:return [],None
    p=private(local(path));terms=json.loads(p.read_text())
    require(isinstance(terms,list) and len(terms)<=2000 and all(isinstance(t,str) and norm(t) and len(t)<=120 for t in terms),'terms must be a JSON string list')
    terms=list(dict.fromkeys(norm(x) for x in terms));return terms,sha(p)
def split_secondary(g):
    return 'test' if int(digest(('slash-asr-held-v1:'+g).encode())[:8],16)%2 else 'dev'
def reviewed(db,rows):
    # Only explicit human-gold/revision and checksums; no raw or LLM candidate text.
    private(db)
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=3) as con:
        con.execute('PRAGMA query_only=ON')
        require(con.execute('PRAGMA user_version').fetchone()[0]==1,'unsupported recorder database version')
        for r in rows:
            actual=con.execute('SELECT review_status,gold_revision,gold,pcm_sha256,flac_sha256 FROM samples WHERE id=?',(r['id'],)).fetchone()
            require(actual==('confirmed',r['gold_revision'],r['gold'],r['pcm_sha256'],r['flac_sha256']),'corpus label revoked, changed, deleted or unverified')
def load_export(dataset,export,language,holdout):
    dataset=private(local(dataset),True);p=private(local(export),True)
    require(p.parent==private(dataset/'exports',True) and not p.name.startswith('.'),'use a published recorder snapshot directory')
    mf=private(p/'manifest.json');m=json.loads(mf.read_text())
    require(m.get('schema_version')==1 and m.get('source')=='local-voiced-explicit-human-confirmed','unsupported export format')
    meta=m['samples']; require(isinstance(meta,list),'bad provenance')
    by={safe_id(x['id']):x for x in meta};require(len(by)==len(meta),'duplicate provenance')
    reviewed(dataset/'dataset.sqlite3',meta)
    sets={'train':[],'dev':[],'test':[]};seen=set();seen_text=set();used=set();groups={};sessions={}
    blocked_pcm={r['pcm'] for r in holdout};blocked_text={label_hash(text_gold(r['text'],language)) for r in holdout}
    blocked_session={r['session'] for r in holdout};blocked_group={r['group'] for r in holdout}
    fingerprints={}
    for declared in ('train','validation'):
        jf=private(p/(declared+'.jsonl'));fingerprints[declared]=sha(jf)
        require(fingerprints[declared]==m['file_sha256'][jf.name],'changed JSONL')
        for r in lines(jf):
            a=private(local(r['audio']));i=safe_id(a.stem);v=by[i]
            require(a.parent==private(dataset/'audio',True) and a.suffix=='.flac','not managed corpus audio')
            transcript=text_gold(r['text'],language);h=label_hash(transcript);t=stamp(v['session_started_at']);g=cluster(t)
            session=safe_id(v['session_id']);k=declared if declared=='train' else split_secondary(g)
            require(v['audio']==str(a) and transcript==v['gold'] and v['split']==declared and isinstance(v['gold_revision'],int) and v['gold_revision']>=1,'unreviewed/mismatched label')
            require(sha(a)==v['flac_sha256'],'audio bytes changed')
            di,ms=pcm(a);require(di==v['pcm_sha256'] and abs(ms-int(v['duration_ms']))<=2,'PCM hash/duration changed')
            require(i not in used and di not in seen and h not in seen_text,'duplicate corpus row/PCM/transcript')
            require(di not in blocked_pcm and h not in blocked_text and g not in blocked_group and session not in blocked_session,'contamination with the independent reference corpus')
            require(groups.setdefault(g,k)==k and sessions.setdefault(session,k)==k,'session or time block crosses split')
            seen.add(di);seen_text.add(h);used.add(i);sets[k].append(dict(id=i,session=session,group=g,start=t,text=r['text'],audio=a,pcm=di,ms=ms,part=k))
    require(used==set(by),'incomplete export')
    return sets,{'path':str(p),'manifest':sha(mf),'jsonl':fingerprints}
def consent(dataset,receipt):
    p=private(local(receipt['path']),True)
    require(p.parent==Path(dataset)/'exports' and sha(private(p/'manifest.json'))==receipt['manifest'],'export changed')
    reviewed(private(Path(dataset)/'dataset.sqlite3'),json.loads((p/'manifest.json').read_text())['samples'])
def summary(sets):
    return {k:dict(n=len(v),seconds=round(sum(r['ms'] for r in v)/1000,2),groups=len({r['group'] for r in v}),days=len({int(r['start'])//86400 for r in v})) for k,v in sets.items()}
def ready(sets):
    s=summary(sets);a=s['train'];b=s['dev'];return a['n']>=120 and a['seconds']>=1800 and a['groups']>=6 and a['days']>=2 and b['n']>=25 and b['groups']>=3
def fingerprint_code(root):
    return {n:sha(Path(root)/n) for n in ('trainer.py','engine.py','adapter_core.py','corpus.py','scoring.py')}
