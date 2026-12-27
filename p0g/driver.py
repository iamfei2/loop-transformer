"""Supervise one fixed evaluation matrix and publish only the verified, redacted archive."""
from p0g.status import live
from p0g.core import *
from p0g.check import check_hashes
import fcntl,sys,subprocess,traceback,datetime
BASE=Path('/root/projects/p0_ttc')
STATE=Path('.runtime/p0g')
def guard():
    assert Path('/root/projects/BridgeLoop/AGENTS.md').read_text()
    assert Path.cwd()==BASE and BASE.resolve()==BASE
    if Path('AGENTS.md').is_file():assert Path('AGENTS.md').read_text()
    for x in (G,DATA,STATE,Path('p0g')):
        assert x.resolve()==BASE/x
    assert all(not os.environ.get(k) for k in ('ASCEND_RT_VISIBLE_DEVICES','NPU_DIES'))
def git(*args):
    guard()
    return subprocess.check_output(['git',*args],timeout=300,text=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()
def publish():
    guard()
    assert git('branch','--show-current')=='main'
    assert git('remote','get-url','origin')=='https://github.com/iamfei2/loop-transformer.git'
    assert git('remote','get-url','--push','origin')=='git@github.com:iamfei2/loop-transformer.git'
    git('fetch','--no-tags','origin','main')
    git('merge-base','--is-ancestor','origin/main','HEAD')
    parent=STATE/'parent'
    assert git('rev-parse','HEAD')==parent.read_text().strip()
    assert not git('status','--porcelain','--','p0g') and not git('diff','--cached','--name-only')
    check_hashes(G/'SHA256SUMS')
    paths=[str(G/name) for name in ('events.json.gz','summary.json','REPORT.md','SHA256SUMS')]
    assert all(Path(p).resolve()==BASE/p and Path(p).stat().st_size<90_000_000 for p in paths)
    git('add','--',*paths)
    staged=git('diff','--cached','--name-only').splitlines()
    if staged:
        assert set(staged)<=set(paths)
        git('diff','--cached','--check')
        git('-c','user.name=Codex','-c','user.email=codex@localhost','commit','--only','-qm',
          'Archive verified P0-G paired Thinking evaluation and deadline comparisons','--',*paths)
        parent.write_text(git('rev-parse','HEAD')+'\n')
    git('push','origin','main:refs/heads/main')
    head=git('rev-parse','HEAD')
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    return head
def status_update(note):
    guard()
    p=G/'STATUS.md'
    tmp=p.with_suffix('.part')
    tmp.write_text(live()+'\n'+note+'\n')
    tmp.replace(p)
def full():
    return all((folder(w,d)/'complete.sha').exists() for w in range(3) for d in DIES)
def main():
    guard()
    lock=(STATE/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_hashes(G/'frozen.sha256')
    check_hashes(DATA/'data.sha256')
    marker=DATA/'window.json'
    if not marker.exists():save(marker,dict(start=time.time()))
    for attempt in (1,2):
        if full() or (G/'PAUSE').exists():break
        if attempt==2:time.sleep(40)
        guard()
        if (G/'PAUSE').exists():break
        p=subprocess.Popen(['bash','p0g/run.sh','official'],stdin=subprocess.DEVNULL)
        print('official driver',p.pid,'attempt',attempt,flush=True)
        while p.poll() is None:
            status_update(f'正式评测进行中。驱动第 {attempt} 次启动。')
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
        print('driver exited',p.returncode,flush=True)
        if p.returncode==0:break
    if not full():
        status_update('已保留断点，评测未齐。请检查 .runtime/p0g/official.log。')
        return
    window=get(marker)
    if 'end' not in window:save(marker,dict(window,end=time.time()))
    assert all(get(G/f'die{d}.json')['phase']=='COMPLETE' for d in DIES)
    status_update('24 个正式分片已结束，正在核验。')
    guard()
    subprocess.run([sys.executable,'-B','-m','p0g.archive','export'],timeout=3600,check=True)
    status_update('完整归档核验通过，正在同步 GitHub。')
    for i in range(4):
        try:
            head=publish()
            print('REMOTE VERIFIED',head,flush=True)
            status_update('全部完成，远端提交已核验 '+head)
            return
        except Exception:
            traceback.print_exc()
            if i<3:time.sleep(100)
    status_update('本地归档已通过核验。推送未确认，请查看 .runtime/p0g/official.log。')
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        status_update('任务异常中断，原始记录保留。请查看 .runtime/p0g/official.log。')
        raise
