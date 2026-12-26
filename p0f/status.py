"""Live progress from local atomic state files only."""
from p0f.core import *
import time,datetime
from statistics import mean
def status():
    done=cells=first=0
    info=[]
    samples=[]
    if (F/'devices.jsonl').exists():
        for s in (F/'devices.jsonl').read_text().splitlines()[-12:]:
            try:samples.append(json.loads(s))
            except json.JSONDecodeError:continue
    for d in DIES:
        a=get(F/f'die{d}.json') if (F/f'die{d}.json').exists() else {}
        now=time.time()
        observed=[q['dies'][str(d)]['core'] for q in samples if q['time']>now-65 and str(d) in q['dies']]
        k=n=t=0
        for w in range(18):
            p=folder(w,d)
            if not p.exists():continue
            n+=int((p/'complete.sha').is_file())
            t+=sum((p/f'initial{i}.sha').is_file() for i in (0,1))*96
            k+=len(list(p.glob('[0-9]-*.sha')))
        done+=n;cells+=k;first+=t
        info.append(dict(die=d,done=n,cells=k,phase=a.get('phase','pending'),block=a.get('block','-'),
           arm=a.get('arm','-'),age=round(now-a.get('time',now)),core=round(mean(observed),1) if observed else '-'))
    return dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),first=first,
                die_blocks=done,cells=cells,devices=info)
if __name__=='__main__':
    o=status();print(o['time'],'first',o['first'],'/ 27648','die-blocks',o['die_blocks'],'/ 144','timed batches',o['cells'])
    for r in o['devices']:print(r)
    if (F/'STATUS.md').exists():print((F/'STATUS.md').read_text()[:1400])
