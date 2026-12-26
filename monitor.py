import time,json,os,re,sys,fcntl
from pathlib import Path
root=Path('runs/pilot1')
lock=open('.runtime/monitor.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
Path('runs/monitor.pid').write_text(str(os.getpid()))
def read(f):return json.loads(f.read_text()) if f.exists() else {}
def update():
    log=Path('runs/driver.log').read_text()
    pids=list(map(int,re.findall('^workers: ([0-9 ]+)$',log,re.M)[-1].split()))
    running=0
    lines=['# P0 TTC · 独立预实验','',time.strftime('更新时间 %F %T UTC',time.gmtime()),
        '','Qwen3-8B BF16 · vLLM-Ascend · MATH train 整数题 · 仅物理 die 8–15',
        '','|die|阶段|E1 题|E2 条件|长思考|校准题|预实验题|','|---|---|---|---|---|---|---|']
    totals=[0]*5
    for d,p in enumerate(pids,8):
        path=root/str(d)
        phase=read(path/'status.json').get('phase','启动')
        try:os.kill(p,0);running+=1
        except ProcessLookupError:
            if phase not in ('COMPLETE','ERROR'):phase='INTERRUPTED'
        def count(s):return sum(len(read(x)['records']) for x in path.glob(s+'*.json'))
        counts=[count('e1'),len(list(path.glob('e2_*.json'))),count('long'),count('calib_'),count('pilot_')]
        totals=[a+b for a,b in zip(totals,counts)]
        lines.append(f'|{d}|{phase}|'+''.join(f'{a}/{b}|' for a,b in zip(counts,[5,45,1,25,25])))
    lines+=['',f'存活进程组 {running}/8。E1 {totals[0]}/40，E2 {totals[1]}/360，长思考 {totals[2]}/8，E3 已落盘 {(totals[3]+totals[4])*32}/12800 条生成。','',
        '运行日志见 runs/pilot1/die*.log。计数只包含已完成批次。正式协议和调度器对比尚未纳入。']
    if totals==[40,360,8,200,200]:lines.append('数据采集完成，统计结果需复核。')
    tmp=Path('PROGRESS.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace('PROGRESS.md')
    return running
while update() and '--once' not in sys.argv:time.sleep(12)
