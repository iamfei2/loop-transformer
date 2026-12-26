"""Read-only audit of raw engine outputs. Default mode needs no model or network."""
import hashlib,itertools,json,math,re,sys
from collections import Counter,defaultdict
from pathlib import Path
from tokenizers import Tokenizer
from followup.verify import check_hashes
from p0d.common import R,DIES,get,order,CELLS
from p0d.prepare import prior,canonical,grams
from p0d.source import REV,SRC,HASHES,file

tp=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
def decode(ids):
    return tp.decode(ids,skip_special_tokens=True)
def encode(txt):
    return tp.encode(txt,add_special_tokens=False).ids
instruction='\n\nI must finish now. My best final answer, as an integer in a box, is \\boxed{'
cue=encode(instruction)
assert len(cue)==22
special={i for i,t in tp.get_added_tokens_decoder().items() if t.special}
def integer(text):
    # Independently find the balanced final box, then recognize a narrowly defined scalar.
    pre,sep,body=text.rpartition(r'\boxed')
    if not sep or not body.lstrip().startswith('{'):return None
    body=body.lstrip()[1:]
    level=0
    for j,ch in enumerate(body):
        level+=(ch=='{')-(ch=='}')
        if level<0:break
    else:return None
    v=body[:j].replace(r'\,',' ').replace('\\ ',' ')
    for _ in range(3):
        v=re.sub(r'\\(?:textbf|text|mathrm|mathbf)\{([^{}]*)\}',lambda a:' '+a[1]+' ',v)
    m=re.fullmatch(r'\s*(?:\([A-E]\)\s*)?(?:[a-zA-Z]\s*=\s*)?([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))(?:\.0+)?\s*',v)
    if m:return str(int(m[1].replace(',','')))
    return None
def verify_questions():
    meta=get(R/'manifest.json')
    assert meta['revision']==REV and meta['dataset']==SRC and meta['split']=='train'
    assert meta['file_hashes']=={file(i).name:HASHES[i] for i in (0,2)}
    questions=get(R/'questions.json')
    y=get(R/'answers.json')
    assert len(questions)==len(y)==768 and {r['id'] for r in questions}==set(y)
    bank=set(canonical(x) for x in prior())
    postings=defaultdict(list);sizes=[]
    def insert(g):
        for w in g:postings[w].append(len(sizes))
        sizes.append(len(g))
    for s in bank:insert(grams(s))
    for j,x in enumerate(questions):
        assert set(x)=={'id','q','source','domain','seed'}
        assert x['seed']==14800000+10*j and len(encode(x['q']))<=256
        assert str(int(y[x['id']]))==y[x['id']]
        q=canonical(x['q'])
        assert q not in bank
        g=grams(q)
        matches=Counter(i for w in g for i in postings[w])
        assert all(n/(len(g)+sizes[i]-n)<.75 for i,n in matches.items())
        insert(g);bank.add(q)
    for j in range(8):
        assert Counter(x['source'] for x in questions[j::8])==dict(cn_contest=42,olympiads=42,olympiads_ref=12)
    print('PASS 768 train rows, source balance, canonical and near-duplicate exclusion')
    return questions
def smoke(p,d):
    data=get(p/'smoke.json')
    assert data['die']==d and integer(data['text'])=='42' and data['cue']==cue
    assert set(data['special'])==special
    for i,t in enumerate(data['probe']):
        assert t['cancelled']==2
        for v in t['rows'].values():
            assert v['finish']=='cancel' and len(v['tokens'])>=3 and (v['cached']>0)==bool(i)
def initial_check(rows,qs):
    assert list(rows)==[x['id'] for x in qs]
    keys=[]
    for x in qs:
        k=x['id'];v=rows[k]
        txt='<|im_start|>user\n'+x['q']+' Solve the problem and present the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        assert encode(txt)==v['prompt'] and v['seed']==x['seed']
        assert decode(v['tokens'])==v['text'] and integer(v['text'])==v['parsed']
        assert 0<len(v['tokens'])<=2048 and v['finish'] in ('length','stop')
        if v['finish']=='length':
            assert len(v['tokens'])==2048
            if integer(v['text']) is None:keys.append(k)
    return keys
def validate_part(part,expected,until,lo,hi):
    rows=part['rows']
    assert list(rows)==expected and part['until']==until
    assert lo<=part['begin']<=part['cancel_start']<=part['end']<=hi
    assert part['cancelled']==sum(x['finish']=='cancel' for x in rows.values())
    ticks=part['steps']
    assert ticks==sorted(ticks)
    if ticks:
        assert ticks[0]>=part['begin']-1e-6 and ticks[-1]<=part['cancel_start']+1e-6
    if part['cancelled']:assert part['cancel_start']>=until
    for v in rows.values():
        assert v['finish'] in ('stop','length','cancel')
        assert lo<=v['admit']<=part['begin'] and len(v['tokens'])<=v['cap']
        assert decode(v['tokens'])==v['text']
        if v['finish']=='length':assert len(v['tokens'])==v['cap']
        if v['tokens']:
            assert 0<=v['cached']<v['prompt']
            assert part['begin']<=v['first']<=v['last']<=part['cancel_start']
            assert round(v['first'],6) in ticks and round(v['last'],6) in ticks
        else:assert v['first'] is None and v['last'] is None
def verify_prompt(v,ids,seed,limit):
    assert v['prompt']==len(ids)
    assert v['sha']==hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert v['seed']==seed and v['cap']==limit

def cell_check(trial,d,cell,rows,keys):
    assert trial['die']==d and trial['cell']==cell and list(trial['published'])==keys
    temp,mode=cell.split('-')
    assert (trial['prewarm']>0)==(temp=='hot')
    elapsed=trial['seconds']
    parts=trial['parts']
    first=mode=='early'
    late=mode in ('tail','rewind')
    assert list(parts)==(['short','natural'] if first else ['natural','short'] if late else ['natural'])
    assert first==(trial['early_published'] is not None)
    n=parts['natural']
    nt=trial['natural_published']
    s=parts.get('short')
    st=trial['early_published'] if first else elapsed
    assert nt<=elapsed
    validate_part(n,keys,58. if late else 63.5,st if first else 0.,nt)
    candidates={}
    for k,v in n['rows'].items():
        x=rows[k]
        limit=2048
        if first:limit-=len(cue)+len(s['rows'][k]['tokens'])
        if late:limit-=64
        verify_prompt(v,x['prompt']+x['tokens'],x['seed']+1,limit)
        candidates[k]=integer(decode(x['tokens']+v['tokens']))
    short={}
    if s:
        needed=keys if first else [k for k in keys if candidates[k] is None]
        validate_part(s,needed,63.5,0. if first else nt,st)
        for k,v in s['rows'].items():
            x=rows[k];continuation=n['rows'][k]['tokens']
            tail=continuation if mode=='tail' else []
            if tail and tail[-1] in special:tail=tail[:-1]
            ids=x['tokens']+tail+cue
            verify_prompt(v,x['prompt']+ids,x['seed']+2,42)
            assert len(continuation)+22+len(v['tokens'])<=2048
            short[k]=integer(decode(ids+v['tokens']))
    for k in keys:
        expected={'branch':'none','pred':None}
        if k in short and short[k] is not None and st<=64:
            expected={'branch':'short','pred':short[k]}
        if candidates[k] is not None and nt<=64:
            expected={'branch':'natural','pred':candidates[k]}
        assert trial['published'][k]==expected,(cell,k,trial['published'][k],expected)
    return sum(len(x['rows']) for x in parts.values())
def verify(partial=False):
    check_hashes(R/'frozen.sha256')
    qs=verify_questions()
    smoke(R/'preflight',8)
    counts=Counter()
    for d in DIES:
        root=R/str(d)
        if partial and not (root/'smoke.json').exists():continue
        smoke(root,d)
        if partial and not (root/'initial.json').exists():continue
        z=get(root/'initial.json')
        assert z['die']==d and z['seconds']>0
        rows=z['rows']
        keys=initial_check(rows,qs[d-8::8])
        counts.update(initial=len(rows),trigger=len(keys))
        times=[]
        for name in order(d):
            f=root/(name+'.json')
            if partial and not f.exists():continue
            a=get(f)
            times.append(a['t'])
            counts.update(cells=1,requests=cell_check(a,d,name,rows,keys))
        assert times==sorted(times)
        if not partial:
            status=get(root/'status.json')
            assert status['phase']=='COMPLETE' and status['n']==len(keys)
    print('PASS independent raw grading, admission, prefix hashes, token charges, time and cancellation',dict(counts))
    if not partial:
        assert (R/'driver.log').read_text().splitlines()[-1]=='exit=0'
        assert counts['cells']==64 and counts['initial']==768
        from p0d.report import audit
        audit()
        from p0d.extras import audit as extras_audit
        extras_audit()
        if (R/'SHA256SUMS').exists():print('PASS SHA-256',check_hashes(R/'SHA256SUMS'))
if __name__=='__main__':verify('--partial' in sys.argv)
