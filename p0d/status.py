"""Print progress by completed artifacts. No device access."""
from p0d.common import get,DIES,R,CELLS
from statistics import mean
import time,json
if __name__=='__main__':
    import sys
    if '--clean' in sys.argv:
        from p0d.clean import S as R,arms as CELLS
    now=time.time()
    tele=[json.loads(t) for t in (R/'devices.jsonl').read_text().splitlines() if t.strip()]
    last=tele[-1]['dies'] if tele else {}
    full=0;tasks=0;done=0;overall=0
    for d in DIES:
        f=R/str(d)
        s=get(f/'status.json') if (f/'status.json').exists() else dict(t=now,phase='pending')
        n=sum((f/(cell+'.json')).exists() for cell in CELLS)
        initial=(f/'initial.json').is_file()
        if initial:
            v=get(f/'initial.json')
            overall+=len(v['rows'])
            tasks+=sum(x['finish']=='length' and x['parsed'] is None for x in v['rows'].values())
        done+=n;full+=(s['phase']=='COMPLETE')
        print(d,s['phase'],round(now-s['t'],1),'s',n,'/'+str(len(CELLS)),last.get(str(d),{}).get('core','-'),'%')
    print('initial',overall,'trigger',tasks,'cells',done,'complete',full)
