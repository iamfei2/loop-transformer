"""Progress from files only. Does not inspect other jobs or devices."""
from collections import Counter
import json,time
from statistics import mean
from p0e.core import *
def status():
    n=0;cnt=Counter(); samples=[]
    for line in (E/'devices.jsonl').read_text().splitlines():
        try:samples.append(json.loads(line))
        except json.JSONDecodeError:pass
    for d in DIES:
        root=E/str(d);st=get(root/'status.json')
        completed=[cell for cell in CELLS if (root/(cell+'.json')).exists()]
        cnt.update(completed);n+=len(completed)
        log=[z['dies'][str(d)] for z in samples if str(d) in z['dies'] and z['time']>=time.time()-60]
        avg=round(mean(z['core'] for z in log),1) if log else None
        print(d,st['phase'],round(time.time()-st['t'],1),'seconds',st.get('n','-'),'questions',len(completed),'cells',avg,'%')
    print(n,'/ 152',dict(cnt))
if __name__=='__main__':status()
