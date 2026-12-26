import os,time,fcntl,subprocess,re
from p0c.core import *
lock=open('.runtime/p0c-watch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def update():
    states={}
    for d in DIES:
        f=R/str(d)/'status.json'
        s=get(f) if f.exists() else dict(phase='pending')
        if s['phase'] not in ('pending','COMPLETE','ERROR'):
            try:os.kill(s['pid'],0)
            except ProcessLookupError:s['phase']='INTERRUPTED'
        states[d]=s['phase']
    sample={}
    try:
        info=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
        for d in DIES:
            m=re.search(rf'^\|\s*{d//2}\s+Ascend910\S*\s*\|\s*OK\s*\|\s*\S+\s+(\d+)\s+.*\n\|\s*{d%2}\s+{d}\s*\|[^|]*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|',info,re.M)
            if m:sample[d]=dict(temp=int(m[1]),core=int(m[2]),hbm=int(m[3]),phase=states[d])
    except (OSError,subprocess.SubprocessError):pass
    with (R/'devices.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),dies=sample))+'\n')
    lines=['# TTC P0-C · 截断后如何分配预算','',time.strftime('更新于 %F %T UTC',time.gmtime()),'',
           '|物理 die|阶段|首轮题|提前收尾批次|补救臂|AI Core 瞬时|温度|','|---|---|---|---|---|---|---|']
    for d in DIES:
        p=R/str(d);s=sample.get(d,{})
        num=sum((p/(a+'.json')).exists() for a in ARMS)
        lines.append(f"|{d}|{states[d]}|{48*int((p/'initial.json').exists())}/48|{int((p/'early.json').exists())}/1|{num}/3|{s.get('core','—')}%|{s.get('temp','—')}℃|")
    lines+=['',f"完成 {list(states.values()).count('COMPLETE')}/8 个进程。首轮按 48 道一批落盘。三个补救臂按 die 轮换顺序。",'',
        '新题 384 道，旧题 85 道分开汇总。只用 MATH train，Qwen3-8B 关闭 thinking。','',
        '[实验方案](p0c/PLAN.md) · [运行日志](runs/p0c/driver.log) · [上一轮](runs/p0b/REPORT.md)']
    tmp=Path('.progress.tmp')
    tmp.write_text('\n'.join(lines)+'\n');tmp.replace('PROGRESS.md')
    return any(v not in ('INTERRUPTED','ERROR','COMPLETE') for v in states.values())
while update():time.sleep(10)
