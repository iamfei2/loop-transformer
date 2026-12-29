"""Read-only progress inspection. No answer keys are used."""
from p2b4.core import *
import datetime

def lines(message=''):
    view=['# P2-B4 进度',datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'',message,'',
          '|阶段|模型|分片|已封存批次|总批次|','|---|---|---:|---:|---:|']
    for part,n in ROUNDS.items():
        for s in MODELS:
            paths=[folder(s,part,w,d) for w in range(n) for d in DIES]
            done=sum((p/'complete.sha').is_file() for p in paths)
            count=sum(len(list(p.glob('[0-9]*-*.sha'))) for p in paths)
            total=len(paths)*dict(calib=5,smoke=1,confirm=10)[part]*len(schedule(s,part))
            view.append(f'|{part}|{s}|{done}/{len(paths)}|{count}|{total}|')
    view+=['','|物理 die|阶段|模型|种子|状态|策略|批次|','|---|---|---|---:|---|---|---|']
    for d in DIES:
        path=R/f'die{d}.json'
        if path.exists():
            r=get(path)
            step=f"{r['chunk']+1}/{r['chunks']}" if 'chunks' in r else '—'
            view.append(f"|{d}|{r['part']}|{r['stage']}|{r['seed']+1}|{r['phase']}|{r.get('arm','')}|{step}|")
    return '\n'.join(view)+'\n'

if __name__=='__main__':print(lines())
