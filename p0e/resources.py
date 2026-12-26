"""Summarize per-worker wall intervals and telemetry only from this run."""
import datetime,json
from statistics import mean
from p0e.core import *
def resources():
    points=[json.loads(line) for line in (E/'devices.jsonl').read_text().splitlines() if line.strip()]
    out={}
    for name,directory,first,last,phases in [
        ('initial',E,'load','initial-ready',['initial0','initial1']),
        ('smoke127',E/'cache-smoke-127','load-queue',None,[]),
        ('queue',E,'load-queue','status',CELLS)]:
        group={}
        for d in DIES:
            p=directory/f'{"initial" if name=="initial" else "queue"}-{d}.log'
            ts=next(s.split()[0] for s in p.read_text().splitlines() if ' '+first+' {' in s)
            start=datetime.datetime.fromisoformat(ts).replace(tzinfo=datetime.timezone.utc).timestamp()
            stop=get(directory/str(d)/(last+'.json') if last else directory/f'status-{d}.json')['t']
            vals=[v['dies'][str(d)] for v in points if start<=v['time']<=stop and
                  v['dies'].get(str(d),{}).get('phase') in phases]
            assert stop>start and (vals or not phases)
            group[str(d)]=dict(start=start,stop=stop,seconds=stop-start,n=len(vals),
              core=mean(x['core'] for x in vals) if vals else None,
              peak_mib=max((x['hbm'] for x in vals),default=None),temp=max((x['temp'] for x in vals),default=None))
        total=sum(v['n'] for v in group.values())
        out[name]=dict(dies=group,die_hours=sum(v['seconds'] for v in group.values())/3600,
              seconds=max(v['stop'] for v in group.values())-min(v['start'] for v in group.values()),
              core=sum(v['core']*v['n'] for v in group.values())/total if total else None,
              peak_mib=max(v['peak_mib'] or 0 for v in group.values()) or None,
              peak_temp=max(v['temp'] or 0 for v in group.values()) or None)
    return out
