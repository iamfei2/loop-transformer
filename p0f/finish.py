"""Idempotent postprocessing, independent of the device driver. Never launches inference."""
import time,os,sys,fcntl,traceback,subprocess,datetime
from p0f.archive import *
from p0f.status import status
ROOT=Path('/root/projects/p0_ttc')
AGENTS=Path('/root/projects/BridgeLoop/AGENTS.md')
def guard():
    assert AGENTS.read_text() and Path.cwd()==ROOT and ROOT.resolve()==ROOT
    assert not F.is_symlink() and (ROOT/F).resolve()==ROOT/F
    safe(ARCH)
    if Path('AGENTS.md').is_file():assert Path('AGENTS.md').read_text()

def cpu(*args,timeout=3600):
    guard()
    subprocess.run(['bash','-c','source env.sh cpu; exec python -B -m p0f.finish "$@"','cpu',*args],
                   timeout=timeout,check=True)
def git(*cmd):
    guard()
    return subprocess.check_output(['git',*cmd],timeout=600,text=True,
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()
def push(blocks):
    """Only push verified stage archives, with a fast-forward and clean-index guard."""
    if git('branch','--show-current')!='main':raise RuntimeError('branch changed')
    assert git('remote','get-url','origin')=='https://github.com/iamfei2/loop-transformer.git'
    assert git('remote','get-url','--push','origin')=='git@github.com:iamfei2/loop-transformer.git'
    git('fetch','--no-tags','origin','main')
    git('merge-base','--is-ancestor','origin/main','HEAD')
    lock=Path('.runtime/p0f-archive-parent')
    assert git('rev-parse','HEAD')==lock.read_text().strip(),'HEAD changed since monitor started'
    assert not git('diff','--cached','--name-only'),'staged files present'
    check_hashes(F/'SHA256SUMS')
    paths=[safe(p) for p in files(blocks) if p.parent==ARCH or p.name in ('summary.json','REPORT.md','telemetry.json.gz')]
    paths+=[F/'SHA256SUMS']
    assert all(p.stat().st_size<90_000_000 for p in paths)
    assert all(p.parent in (F,ARCH) for p in paths)
    assert all(not git('diff','--name-only','HEAD','--',str(p)) for p in [Path('p0f')])
    assert not git('ls-files','--others','--exclude-standard','--','p0f')
    args=[str(p) for p in paths]
    git('add','--',*args)
    staged=git('diff','--cached','--name-only').splitlines()
    assert set(staged)<=set(args)
    if staged:
        git('diff','--cached','--check')
        git('-c','user.name=Codex','-c','user.email=codex@localhost','commit','--only','-qm',
            f'Archive {len(blocks)} verified P0-F blocks with paired anytime evidence','--',*args)
        lock.write_text(git('rev-parse','HEAD')+'\n')
    git('push','origin','main:refs/heads/main')
    head=git('rev-parse','HEAD')
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    print('REMOTE VERIFIED',head,flush=True)
    return head

def note(msg):
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    print(stamp,msg,flush=True)
    with open('.runtime/p0f-events.log','a') as f:f.write(stamp+' '+msg+'\n')

def write_status(st,blocks,remote,issues):
    lines=['# P0-F 自动进度','',st['time'],'',
        f"首轮 {st['first']:,} / 27,648，实测策略批次 {st['cells']:,}，完成 {st['die_blocks']} / 144 个设备分片，完整核验 {len(blocks)} / 18 个数据块。",
        '']
    if remote:lines.append('最近已核验的远端提交 '+remote)
    if issues:lines.extend(['','待处理记录见 .runtime/p0f-finish.log。'+issues])
    lines.extend(['','|物理 die|已完成块|批次|当前块|阶段|方法|AI Core 近一分钟均值|','|---|---:|---:|---:|---|---|---:|'])
    for x in st['devices']:
        lines.append('|'+ '|'.join(str(x[k]) for k in ('die','done','cells','block','phase','arm','core'))+'|')
    tmp=F/'STATUS.part';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(F/'STATUS.md')

def manager():
    guard()
    lock=open('.runtime/p0f-archive.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=Path('.runtime/p0f-publication.json')
    saved=get(state) if state.exists() else {}
    published=saved.get('blocks',[]);remote=saved.get('commit','')
    end=get(F/'window.json')['end']
    milestones=[1,4,6,10,12,16,18]
    last_status=None;last_try=0;issues='';last_failed=0
    while True:
        guard()
        now=time.time()
        active=True
        try:os.kill(int(Path('.runtime/p0f-driver.pid').read_text()),0)
        except ProcessLookupError:active=False
        terminal=not active or now>end+75
        st=status()
        try:
            if any(not score_name(w,d).exists() for w,d in rows_to_process()):
                cpu('pack')
            blocks=done()
            target=bool(blocks and published!=blocks and
                        (terminal or len(blocks)==18 or any(len(published)<k<=len(blocks) for k in milestones)))
            if target and now-last_try>150:
                last_try=now
                cpu('export',','.join(map(str,blocks)))
                remote=push(blocks)
                save(state,dict(blocks=blocks,commit=remote));published=blocks
                note(f'Published {len(blocks)} blocks at {remote}')
                issues=''
            if st['die_blocks']!=last_status:
                note(f"progress {st['die_blocks']}/144, complete blocks={blocks}")
                last_status=st['die_blocks']
            if any(x['phase']=='ERROR' for x in st['devices']):issues='检测到设备分片失败，保留已有结果与日志。'
            write_status(st,blocks,remote,issues)
            if len(published)==18 or (terminal and not target):
                note(f"Final complete blocks {blocks}, remote={remote}, device blocks={st['die_blocks']}")
                return
        except Exception as ex:
            traceback.print_exc()
            issues='核验或发布异常。已保留归档，将重试。'
            write_status(st,done(),remote,issues)
            if now-last_failed>90:note('Warning '+repr(ex)[:300]);last_failed=now
        if now>end+3000:
            note('Archive time limit reached. No data removed.');return
        time.sleep(35)
if __name__=='__main__':
    guard()
    if len(sys.argv)==1:manager()
    elif sys.argv[1]=='pack':
        ARCH.mkdir(exist_ok=True)
        qs=get(F/'questions.json');y=get(F/'labels.json')
        for w,d in rows_to_process():pack(w,d,qs,y)
    elif sys.argv[1]=='export':
        blocks=list(map(int,sys.argv[2].split(',')))
        assert blocks and set(blocks)<=set(done())
        check_hashes(F/'engine.sha256');check_hashes(F/'pre.sha256')
        export(blocks)
