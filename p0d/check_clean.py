"""Read-only P0-D2 validation and P0-D sensitivity, with optional first-time export."""
from collections import Counter,defaultdict
import sys,re
from p0d.clean import S,R,arms,order2,flagged,screen
from p0d.common import get,save,DIES,CELLS
from p0d.source import SRC,REV,HASHES,file
from p0d.prepare import prior,grams,canonical
from p0d.report import pair,audit,split_counts
from p0d.verify import initial_check,cell_check,smoke,check_hashes,encode

def group_stats(rows,cells):
    active={k:r for k,r in rows.items() if r['eligible']}
    return dict(n=len(rows),eligible=len(active),initial=sum(x['initial']['hit'] for x in rows.values()),
        counts={c:split_counts([x[c] for x in active.values()]) for c in cells},
        main=pair(active,'hot-rewind','hot-direct'),strict=pair(active,'hot-rewind','hot-direct','strict'),
        tail_vs_rewind=pair(active,'hot-tail','hot-rewind'))

def retrospective():
    qs=get(R/'questions.json')
    first=get(R/'scored.json')
    masks={'no_markers':lambda q,y:not flagged(q),'no_markers_or_digits':screen,
           'no_markers_or_digits_abs_ge10':lambda q,y:screen(q,y) and abs(int(y))>=10}
    out={}
    for name,allow in masks.items():
        keep={x['id']:first[x['id']] for x in qs if allow(x['q'],first[x['id']]['y'])}
        out[name]=group_stats(keep,CELLS)
        out[name]['excluded']=[x['id'] for x in qs if x['id'] not in keep]
    explicit=[x['id'] for x in qs if re.search(r'\banswer\s*:|\bthe answer is\b|##\s*result\s*:',x['q'],re.I)]
    out['answer_markers']=explicit
    out['overlap_with_primary_wins']=sorted(set(explicit)&set(get(R/'summary.json')['primary']['eligible']['win_ids']))
    return out


def screened_short():
    """Reuse the first short submission in P0-D. No new or simulated batch timing."""
    rows=get(R/'scored.json')
    active={x['id']:rows[x['id']] for x in get(R/'questions.json')
            if rows[x['id']]['eligible'] and screen(x['q'],rows[x['id']]['y'])}
    out={}
    for cache in ('hot','cold'):
        early=cache+'-early'
        short=cache+'-candidate-only'
        for d in DIES:
            tr=get(R/str(d)/(early+'.json'))
            assert tr['early_published']<=64
            for k,v in tr['parts']['short']['rows'].items():
                if k not in active:continue
                row=active[k]
                row[short]=dict(hit=int(row[early]['candidate']==row['y']),used=22+len(v['tokens']))
        out[cache]=dict(n=len(active),correct=sum(r[short]['hit'] for r in active.values()),
            charged=sum(r[short]['used'] for r in active.values()),
            comparisons={arm:pair(active,cache+'-'+arm,short) for arm in ('direct','rewind','tail','early')})
    return out

def verify_split():
    q=get(S/'questions.json');y=get(S/'answers.json')
    meta=get(S/'manifest.json')
    assert meta['split']=='train' and meta['dataset']==SRC and meta['revision']==REV
    assert meta['file_hashes']=={file(i).name:HASHES[i] for i in [0,2]}
    old=get(R/'questions.json')
    assert len(q)==len(y)==768 and {x['id'] for x in q}==set(y)
    assert set(y).isdisjoint({x['id'] for x in old})
    lookup=defaultdict(list);sizes=[]
    def register(g):
        for word in g:lookup[word].append(len(sizes))
        sizes.append(len(g))
    seen=set(canonical(t) for t in prior())|set(canonical(x['q']) for x in old)
    for key in seen:register(grams(key))
    for j,x in enumerate(q):
        k=x['id'];txt=x['q']
        assert set(x)=={'q','source','seed','domain','id'} and x['seed']==16300000+10*j
        assert str(int(y[k]))==y[k] and screen(txt,y[k]) and len(encode(txt))<=256
        assert not re.search(r'\banswers?\b|##|\bresult\s*:',txt,re.I)
        assert str(abs(int(y[k]))) not in re.findall(r'\d+',txt)
        t=canonical(txt);g=grams(t)
        assert t not in seen
        counts=Counter(i for w in g for i in lookup[w])
        assert all(c/(len(g)+sizes[i]-c)<.75 for i,c in counts.items())
        register(g);seen.add(t)
    for i in range(8):
        assert Counter(x['source'] for x in q[i::8])=={'cn_contest':48,'olympiads':48}
    print('PASS 768 additional questions, IDs, near-duplicates, literal target and marker exclusions')
    return q

def diagnostics():
    panel=get(S/'scored.json');agg=get(S/'summary.json')
    wins=agg['primary']['eligible']['win_ids']
    losses=agg['primary']['eligible']['loss_ids']
    subjects=Counter(panel[k]['source'] for k in wins)
    out=dict(wins_by_source=dict(subjects),discordant={k:panel[k] for k in wins+losses})
    for name,threshold in [('single_digit',0),('two_plus',10)]:
        sub={k:x for k,x in panel.items() if (abs(int(x['y']))>=10)==bool(threshold)}
        out[name]=group_stats(sub,arms)
    return out


def multipart():
    """Post-hoc sensitivity only. Apply the same text-only filters to every row."""
    rows=get(S/'scored.json')
    questions={q['id']:q['q'] for q in get(S/'questions.json')}
    patterns={
        'parts':r'(?<!\w)\(?a\).*?(?<!\w)\(?b\)|(?<!\w)\(i\).*?(?<!\w)\(ii\)',
        'multiple_questions':r'\?.+?\?',
        'extrema':r'\b(?:minimum|maximum|smallest|largest)\b.*?\band\s+(?:the\s+)?(?:minimum|maximum|smallest|largest)\b',
        'plural_target':r'\b(?:find|determine|calculate|list|give)\s+(?:all\b|(?:the\s+)?(?:possible\s+)?values\b)',
        'possible_editorial_text':r'\b(?:solution|translation|translated)\b',
    }
    flags={k:[name for name,pat in patterns.items() if re.search(pat,t,re.I|re.S)]
           for k,t in questions.items()}
    examples={'2/129272','0/149581','0/179962'}
    assert all(flags[k] for k in examples)
    out={'post_hoc':True,'patterns':patterns,'flags':{k:v for k,v in flags.items() if v}}
    for name,drop in [('three_identified_cases',examples),('broad_screen',set(out['flags']))]:
        kept={k:x for k,x in rows.items() if k not in drop}
        out[name]=group_stats(kept,arms)
        out[name]['excluded']=sorted(drop)
    return out

def run(write=False,partial=False):
    check_hashes(S/'frozen.sha256');check_hashes(R/'frozen.sha256')
    q=verify_split()
    counts=Counter()
    for d in DIES:
        root=S/str(d)
        smoke(root,d)
        if partial and not (root/'initial.json').exists():continue
        z=get(root/'initial.json')
        assert z['die']==d and z['seconds']>0
        rows=z['rows'];keys=initial_check(rows,q[d-8::8])
        counts.update(initial=len(rows),trigger=len(keys))
        times=[]
        for cell in order2(d):
            f=root/(cell+'.json')
            if partial and not f.exists():continue
            a=get(f)
            times.append(a['t'])
            counts.update(cells=1,requests=cell_check(a,d,cell,rows,keys))
        assert times==sorted(times)
        if not partial:
            st=get(root/'status.json')
            assert st['phase']=='COMPLETE' and st['n']==len(keys)
    print('PASS P0-D2 natural and short requests, cancellation, clocks, eligibility and prompts',dict(counts))
    if partial:return
    assert counts['cells']==24 and counts['initial']==768
    assert (S/'driver.log').read_text().splitlines()[-1]=='exit=0'
    audit(write,S,arms)
    for f,tab in [(S/'diagnostics.json',diagnostics()),(S/'multipart.json',multipart()),(R/'screening.json',retrospective()),
                  (R/'screened_short.json',screened_short())]:
        if write and not f.exists():save(f,tab)
        assert get(f)==tab
    print('PASS P0-D retrospective and P0-D2 magnitude and multi-part sensitivities')
    if (R/'SHA256SUMS').exists():print('PASS SHA-256',check_hashes(R/'SHA256SUMS'))
if __name__=='__main__':run('--write' in sys.argv,'--partial' in sys.argv)
