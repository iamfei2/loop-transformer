"""Supervise one P2 run and publish independent, verified, answer-free packages."""
from p2.core import *
from p2.report import files
from p2.check import check_hashes
from p0g.driver import guard as previous_guard
import sys,fcntl,datetime,subprocess,traceback
def guard():
    previous_guard()
    for x in (STATE,R,RAW,Path('p2'),R1):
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
    assert not git('status','--porcelain','--','p2') and not git('diff','--cached','--name-only')
    check_hashes(R/f'{s}.sha256')
    paths=[str(x) for x in files(s)+[R/f'{s}.sha256']]
    assert all(Path(p).resolve()==Path.cwd()/p and Path(p).stat().st_size<90_000_000 for p in paths)
    git('add','--',*paths)
    staged=git('diff','--cached','--name-only').splitlines()
    if staged:
        assert set(staged)<=set(paths)
        git('diff','--cached','--check')
        git('-c','user.name=Codex','-c','user.email=codex@localhost','commit','--only','-qm',
            f'Archive verified P2 {s} measurements and paired deadline statistics','--',*paths)
        parent.write_text(git('rev-parse','HEAD')+'\n')
    git('push','origin','main:refs/heads/main')
    head=git('rev-parse','HEAD')
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    print('REMOTE VERIFIED',s,head,flush=True)
    save(STATE/(s+'-published.json'),dict(commit=head))
def complete(s,part):
    return all(verified(folder(s,part,w,d)/'complete.json') for w in range(ROUNDS[part]) for d in DIES)
def progress(msg):
    guard()
    lines=['# P2 进度',datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'',msg,'']
    for part,n in ROUNDS.items():
        for s in MODELS:
            packs=[folder(s,part,w,d) for w in range(n) for d in DIES]
            done=sum((p/'complete.sha').is_file() for p in packs)
            count=sum(len(list(p.glob('[0-9]*-*.sha'))) for p in packs)
            batches={'smoke':1,'dev':2,'confirm':3,'collect':27}[part]
            expected='待选时刻' if part=='confirm' and not (R/'selection.sha').exists() else str(len(packs)*batches*len(schedule(s,part)))
            lines.append(f'- {part} / {s} 完成 {done}/{len(packs)} 个设备分片，{count}/{expected} 个限时批次。')
        f=STATE/(part+'-published.json')
        if f.exists():lines.append('  已同步 '+get(f)['commit'])
    lines+=['','|物理 die|阶段|模型|种子|状态|策略|批次|','|---|---|---|---|---|---|---|']
    for d in DIES:
        path=R/f'die{d}.json'
        if path.exists():
            r=get(path)
            lines.append(f"|{d}|{r['part']}|{r['stage']}|{r['seed']+1}|{r['phase']}|{r.get('arm','')}|{r.get('chunk',-1)+1}/{r.get('chunks','')}|")
    tmp=R/'STATUS.part';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'STATUS.md')
def cpu(*args):
    guard()
    subprocess.run([sys.executable,'-B','-m',*args],check=True,timeout=5400)
def launch(s,part):
    for attempt in (1,2):
        guard()
        if complete(s,part):return
        if attempt==2:time.sleep(45)
        if (R/'PAUSE').exists():raise SystemExit('PAUSED')
        p=subprocess.Popen(['bash','p2/run.sh',s,part],stdin=subprocess.DEVNULL)
        print('started',s,part,attempt,p.pid,flush=True)
        while p.poll() is None:
            progress(f'{s} {part} 正在运行，第 {attempt} 次启动。')
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:pass
        print('exit',s,part,p.returncode,flush=True)
        if p.returncode==0:break
    if not complete(s,part):raise RuntimeError((s,part,'incomplete'))
def main():
    guard()
    lock=(STATE/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (STATE/'driver.pid').write_text(str(os.getpid())+'\n')
    check_hashes(R/'frozen.sha256');check_hashes(R/'engine.sha256')
    if not (STATE/'parent').exists():(STATE/'parent').write_text(git('rev-parse','HEAD')+'\n')
    failed=[]
    for part in ROUNDS:
        if (STATE/(part+'-published.json')).exists():
            check_hashes(R/f'{part}.sha256')
            continue
        for s in MODELS:
            if (R/'PAUSE').exists():raise SystemExit('PAUSED')
            window=RAW/part/s/'window.json'
            window.parent.mkdir(parents=True,exist_ok=True)
            if part!='smoke' and not window.exists():save(window,dict(start=time.time()))
            launch(s,part)
            if part!='smoke':
                t=get(window)
                if 'end' not in t:save(window,dict(t,end=time.time()))
        progress(part+' 原始批次完成，正在复核。')
        if part=='smoke':
            cpu('p2.audit','smoke')
            continue
        cpu('p2.report','export',part)
        for i in range(3):
            try:
                publish(part)
                break
            except Exception:
                traceback.print_exc()
                if i==2:failed.append(part)
                else:time.sleep(20)
    progress('实卡任务和归档复核完成。'+('待同步 '+str(failed) if failed else '远端已核验。'))
if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        progress('已暂停或任务异常。保留全部断点，详见 .runtime/p2/driver.log。')
        raise
