from p0g.core import *
from datetime import datetime,timezone
import json
def live():
    n=len(get(G/'manifest.json')['order']) if (G/'manifest.json').exists() else None
    done=first=cells=0
    lines=[]
    for d in DIES:
        r=get(G/f'die{d}.json')
        parts=[folder(w,d) for w in range(3)]
        completed=sum((p/'complete.sha').exists() for p in parts)
        c=sum(len(list(p.glob('[0-9]*-*.sha'))) for p in parts)
        first+=sum(len(get(f.with_suffix('.json'))['rows']) for p in parts for f in p.glob('initial*.sha'))
        done+=completed;cells+=c
        lines.append(f"|{d}|{r['phase']}|{r['seed']+1}|{r.get('arm','')}|{completed}|{c}|")
    return '\n'.join(['# P0-G 进度',datetime.now(timezone.utc).isoformat(timespec='seconds'),'',
      f"正式首轮 {first} / {3*n if n else '待冻结'}，设备分片 {done} / 24，完成限时批次 {cells}。",'',
      '|物理 die|阶段|轮次|当前策略|完成分片|限时批次|','|---|---|---|---|---|---|',*lines,''])
if __name__=='__main__':print(live())
