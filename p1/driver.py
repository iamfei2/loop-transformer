"""Supervise one P1 run and publish independent, verified, answer-free packages."""
from p1.core import *
from p1.report import files
from p1.check import check_hashes
from p0g.driver import guard as previous_guard
import sys,fcntl,datetime,subprocess,traceback
STATE=Path('.runtime/p1')
def guard():
    previous_guard()
    for x in (STATE,R,RAW,Path('p1'),R1):
        assert x.resolve()==Path.cwd()/x

def git(*args):
    guard()
    return subprocess.check_output(['git',*args],timeout=300,text=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()
def publish(s):
    assert git('branch','--show-current')=='main'
    assert git('remote','get-url','origin')=='https://github.com/iamfei2/loop-transformer.git'
    assert git('remote','get-url','--push','origin')=='git@github.com:iamfei2/loop-transformer.git'
    git('fetch','--no-tags','origin','main')
    git('merge-base','--is-ancestor','origin/main','HEAD')
    parent=STATE/'parent'
    assert git('rev-parse','HEAD')==parent.read_text().strip()
    assert not git('status','--porcelain','--','p1') and not git('diff','--cached','--name-only')
    check_hashes(R/f'{s}.sha256')
    paths=[str(x) for x in files(s)+[R/f'{s}.sha256']]
    assert all(Path(p).resolve()==Path.cwd()/p and Path(p).stat().st_size<90_000_000 for p in paths)
    git('add','--',*paths)
    staged=git('diff','--cached','--name-only').splitlines()
    if staged:
        assert set(staged)<=set(paths)
        git('diff','--cached','--check')
        git('-c','user.name=Codex','-c','user.email=codex@localhost','commit','--only','-qm',
            f'Archive verified P1 {s} measurements and paired deadline statistics','--',*paths)
        parent.write_text(git('rev-parse','HEAD')+'\n')
    git('push','origin','main:refs/heads/main')
    head=git('rev-parse','HEAD')
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    print('REMOTE VERIFIED',s,head,flush=True)
    save(STATE/(s+'-published.json'),dict(commit=head))
def progress(msg):
    guard()
    lines=['# P1 进度',datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'',msg,'']
    for s in PLAN:
        packs=[folder(s,w,d) for w in range(3) for d in DIES]
        count=sum((p/'complete.sha').exists() for p in packs)
        n=sum(len(list(p.glob('[0-9]*-*.sha'))) for p in packs)
        pub=STATE/(s+'-published.json')
        flag='已同步 '+get(pub)['commit'] if pub.is_file() else '等待完整归档'
        lines.append(f'- {s} 完成 {count}/24 个正式分片，{n} 个限时批次。{flag}')
    lines+=['','|物理 die|阶段|轮次|当前状态|策略|小批|','|---|---|---|---|---|---|']
    for d in DIES:
        f=R/f'die{d}.json'
        if f.exists():
            q=get(f)
            lines.append(f"|{d}|{q['stage']}|{q['seed']+1 or '小试'}|{q['phase']}|{q.get('arm','')}|{q.get('chunk','')}|")
    tmp=R/'STATUS.part';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'STATUS.md')
def full(s,mode):
    return all((folder(s,w,d)/'complete.sha').is_file() for w in ([-1] if mode=='dev' else range(3)) for d in DIES)
def run(s,mode):
    for attempt in (1,2):
        guard()
        if full(s,mode):return
        if (R/'PAUSE').exists():raise SystemExit('PAUSED')
        if attempt==2:time.sleep(40)
        p=subprocess.Popen(['bash','p1/run.sh',s,mode],stdin=subprocess.DEVNULL)
        print('started',s,mode,attempt,p.pid,flush=True)
        while p.poll() is None:
            progress(f'{s} {mode} 运行中，第 {attempt} 次启动。')
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
        print('driver exit',s,mode,p.returncode,flush=True)
        if p.returncode==0:break
    if not full(s,mode):raise RuntimeError((s,mode,'incomplete'))
def cpu(*args):
    guard()
    subprocess.run([sys.executable,'-B','-m',*args],check=True,timeout=3600)
def await_weights():
    stop=time.time()+7200
    while not (R/'llama.sha256').is_file():
        if (R/'PAUSE').exists():raise SystemExit('PAUSED')
        progress('等待 R1 权重下载和校验，当前不占用设备。')
        if time.time()>stop:raise TimeoutError('weights')
        try:os.kill(int((STATE/'parts.pid').read_text()),0)
        except ProcessLookupError:
            cpu('p1.weights')
        time.sleep(30)
    assert len((R/'llama.sha256').read_text().splitlines())==8
def main():
    guard()
    lock=(STATE/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_hashes(R/'frozen.sha256');check_hashes(R/'engine.sha256');check_hashes(DATA/'data.sha256')
    failed=[]
    for s in PLAN:
        if (STATE/(s+'-published.json')).is_file():continue
        if s=='r1':await_weights()
        run(s,'dev')
        cpu('p1.audit','gate',s)
        window=RAW/s/'window.json'
        if not window.exists():save(window,dict(start=time.time()))
        run(s,'official')
        t=get(window)
        if 'end' not in t:save(window,dict(t,end=time.time()))
        progress(s+' 正式实验结束，正在重放并核验原始证据。')
        try:
            cpu('p1.report','export',s)
            for i in range(3):
                try:publish(s);break
                except Exception:
                    traceback.print_exc()
                    if i==2:raise
                    time.sleep(20)
        except Exception:traceback.print_exc();failed.append(s)
    progress('所有实卡任务已完成。'+('核验或发布待处理 '+str(failed) if failed else '全部归档已核验并同步。'))
if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        progress('队列已暂停或发生异常，已保留原始记录。见 .runtime/p1/driver.log。')
        raise
