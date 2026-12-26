import fcntl,os,time
from followup.design import *
lock=open('.runtime/p0b-monitor.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def update():
    lines=['# TTC · P0-B 补充验证','',time.strftime('更新时间 %F %T UTC',time.gmtime()),'',
           '|物理 die|阶段|并发条件|难题|','|---|---|---|---|']
    n=m=active=ok=0
    for d in DIES:
        p=ROOT/str(d)
        s=load(p/'status.json') if (p/'status.json').exists() else {'phase':'pending'}
        phase=s['phase']
        if phase=='COMPLETE':ok+=1
        elif phase not in ('ERROR','pending'):
            try:os.kill(s['pid'],0);active+=1
            except ProcessLookupError:phase='INTERRUPTED'
        c=len(list(p.glob('c???.json')))
        h=8*len(list(p.glob('h?.json')))
        n+=c
        m+=h
        lines.append(f'|{d}|{phase}|{c}/78|{h}/32|')
    lines+=['',f'并发条件 {n}/624，困难题 {m}/256，已保存生成 {m*8}/2048。',
            f'运行中 {active} 个，已完成 {ok} 个。每六个条件或八道题落盘一次。',
            '','Qwen3-8B · MATH 训练集 · 64 道 L4、192 道 L5 · 无官方测试题。',
            '本轮测量固定长度下的耗时，分配策略按采样次数离线回放。尚未进行在线截止时间对比。',
            '','[实验方案](followup/PLAN.md) · [工作日志](runs/p0b/driver.log) · [上一轮进度](runs/p0b/previous-progress.md)']
    if ok==8:lines+=['','采集完成。核验与分析见 runs/p0b。']
    tmp=Path('.progress-p0b.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace('PROGRESS.md')
    return active
while update():time.sleep(10)
