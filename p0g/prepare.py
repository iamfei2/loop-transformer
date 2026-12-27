"""One deterministic manifest. Source-only fields never enter worker prompts."""
from p0g.sources import SRC,path
from p0g.core import *
from p0g.score import canonical
from p0g.check import check_hashes,encode
from p0f.prepare import bank
from collections import Counter
import pyarrow.parquet as pq
import json,hashlib
NAMES=['math500_l45','aime24','aime25','aime25','olympiadbench']
def unpack(i):
    f=path(i)
    if f.suffix=='.parquet':return pq.read_table(f).to_pylist()
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
def digest_text(s):return hashlib.sha256(s.encode()).hexdigest()
def convert():
    qs=[];labels={};audit=[];fs=[]
    b=bank()
    for x in get(Path('runs/p0f/questions.json')):b.insert(x['q'],False)
    for i,(repo,rev,name) in enumerate(SRC):
        rows=unpack(i)
        if i<4:assert len(rows)==[500,30,15,15][i]
        else:assert len(rows)>0
        fs.append(dict(repo=repo,revision=rev,name=name,sha256=checksum(path(i)),rows=len(rows)))
        for pos,x in enumerate(rows):
            if i==0 and str(x['level']).split()[-1] not in ('4','5'):continue
            k=f'{i}/{pos}'
            q=x.get('problem') or x.get('question')
            assert isinstance(q,str) and q.strip(),(i,pos,x.keys())
            q=q.strip()
            y=x['final_answer'] if i==4 else x['answer']
            if isinstance(y,list):
                assert y and all(isinstance(v,str) for v in y)
                y=','.join(v.strip().strip('$') for v in y)
            assert y is not None and canonical(y),(i,pos)
            y=str(y).strip()
            count=len(encode('<|im_start|>user\n'+template(q)[0]['content']+'<|im_end|>\n<|im_start|>assistant\n'))
            assert count<=4096 and not any(s in q for s in ('<|im_start|>','<|im_end|>')),k
            fresh=b.insert(q)
            if not fresh:b.insert(q,False)
            qs.append(dict(id=k,q=q,source=NAMES[i]))
            labels[k]=y
            audit.append(dict(id=k,source=NAMES[i],fresh=fresh,prompt_tokens=count,
                 question_sha=digest_text(q),answer_sha=digest_text(y)))
    assert len(qs)==len(labels) and set(NAMES)=={q['source'] for q in qs}
    random.Random(271226).shuffle(qs)
    manifest=dict(files=fs,rows=audit,order=[x['id'] for x in qs],counts=dict(Counter(x['source'] for x in audit)),
        clean=dict(Counter(x['source'] for x in audit if x['fresh'])),shuffle=271226)
    return qs,labels,manifest
if __name__=='__main__':
    check_hashes(G/'frozen.sha256');check_hashes(G/'dev.sha256')
    qs,y,m=convert();DATA.mkdir(exist_ok=True)
    locked=[DATA/'questions.json',DATA/'labels.json',G/'manifest.json']
    for p,data in zip(locked,(qs,y,m)):
        if not p.exists():save(p,data)
        assert get(p)==data
    for w in range(3):
        assert len({x['id'] for d in DIES for x in panel(qs,w,d)})==len(qs)
    print('question counts',m['counts'],'after exclusion',m['clean'],'max prompt',max(x['prompt_tokens'] for x in m['rows']))
    text=''.join(checksum(p)+'  '+str(p)+'\n' for p in locked)
    file=DATA/'data.sha256'
    if not file.exists():file.write_text(text)
    assert file.read_text()==text
    check_hashes(file)
