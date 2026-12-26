"""Paired session-level acceptance metrics, with optional user-supplied vocabulary."""
import math,random,re,statistics,unicodedata
from collections import defaultdict
from corpus import norm
DIG=r'[0-9]+(?:[.][0-9]+)?|[零〇一二两三四五六七八九十百千万]+'
NEG=r'不要|不能|不用|不再|不是|没有|未曾|没|不|无|未|\b(?:no|not|never|cannot|without|don.t|won.t|can.t)\b'
def ed(a,b):
    c=list(range(len(b)+1))
    for x in a:
        row=[c[0]+1]
        for j,y in enumerate(b,1):row.append(min(row[-1]+1,c[j]+1,c[j-1]+(x!=y)))
        c=row
    return c[-1]
def one(ref,hyp,ms,terms=()):
    n=norm(ref);p=norm(hyp)
    a=unicodedata.normalize('NFKC',ref).casefold();b=unicodedata.normalize('NFKC',hyp).casefold()
    term_n={s for s in terms if s in n};term_h={s for s in terms if s in p}
    n1,n2=re.findall(DIG,a),re.findall(DIG,b);g1,g2=re.findall(NEG,a),re.findall(NEG,b)
    return dict(chars=len(n),errors=ed(n,p),tail=int(not p.endswith(n[-3:])),term_n=len(term_n),
      term_bad=len(term_n^term_h),num_n=int(bool(n1)),num_bad=int(n1!=n2),neg_n=int(bool(g1)),neg_bad=int(g1!=g2),ms=ms)
def roll(rows):
    return dict(n=len(rows),cer=sum(x['errors'] for x in rows)/max(1,sum(x['chars'] for x in rows)),
        **{k:sum(x[k] for x in rows) for k in ('chars','errors','tail','term_n','term_bad','num_n','num_bad','neg_n','neg_bad')},
        p50_ms=statistics.median(x['ms'] for x in rows),p95_ms=sorted(x['ms'] for x in rows)[math.ceil(.95*len(rows))-1])
def ci(rows,ref):
    groups=defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    counts=[(sum(r['candidate']['errors']-r[ref]['errors'] for r in rs),sum(r['candidate']['chars'] for r in rs)) for rs in groups.values()]
    rng=random.Random(809);s=[]
    for _ in range(1500):
        a=rng.choices(counts,k=len(counts));s.append(sum(z[0] for z in a)/max(1,sum(z[1] for z in a)))
    s.sort();return [s[37],s[1462]]
def decide(rows,previous='base',term_policy=False):
    fails=[];res={}
    for part in ['test','fixed']:
        rr=[r for r in rows if r['part']==part]
        if not rr:fails.append(part+' missing');continue
        roles=['base','candidate']+([] if previous=='base' else ['previous'])
        m={k:roll([r[k] for r in rr]) for k in roles};res[part]=m;c=m['candidate']
        if part=='test':
            coverage={'utterances': len(rr)>=80,'time_blocks':len({r['group'] for r in rr})>=8,'days':len({r['day'] for r in rr})>=3,
                'digits':c['num_n']>=10,'negation':c['neg_n']>=10}
            if term_policy:coverage.update(vocabulary=c['term_n']>=15,ordinary=sum(not r['candidate']['term_n'] for r in rr)>=15)
            fails.extend('insufficient '+k for k,v in coverage.items() if not v)
        for k in [x for x in roles if x!='candidate']:
            b=m[k]
            for key in ('term_bad','num_bad','neg_bad'):
                if any(r['candidate'][key]>r[k][key] for r in rr):fails.append(part+' '+k+' introduced '+key)
            if c['tail']>b['tail']+(1 if part=='fixed' else 0):fails.append(part+' '+k+' tail regression')
            tol=max(1,round(c['chars']*.005))
            if part=='fixed' and c['errors']>b['errors']+tol:fails.append(k+' fixed-set regression')
            if c['p95_ms']>1.10*b['p95_ms']:fails.append(part+' '+k+' latency regression')
            if part=='test':
                interval=ci(rr,k);m[k]['candidate_minus_reference_ci95']=interval
                if c['cer']>=b['cer'] or (b['cer']-c['cer']<.005 and c['cer']>.90*b['cer']) or interval[1]>=0:fails.append(k+' no reliable improvement')
                if term_policy:
                    for value in (False,True):
                        rx=[r for r in rr if bool(r['candidate']['term_n'])==value]
                        if rx:
                            q=roll([r[k] for r in rx]);z=roll([r['candidate'] for r in rx])
                            if z['errors']>q['errors']+max(1,round(q['chars']*.005)):fails.append(k+' category regression')
    return dict(pass_gate=not fails,failures=fails,metrics=res)
