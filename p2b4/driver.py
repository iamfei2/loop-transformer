"""Run the frozen two-model smoke and confirmation trials. Validate and stop before publishing."""
from p2b4.core import *
from p2b4.gate import complete,check_hashes
from p0g.driver import guard as previous_guard
from p2b4.status import lines
import sys,fcntl,subprocess,traceback

def guard():
    previous_guard()
    assert DIES==tuple(range(8,16)) and __debug__
    for x in (STATE,R,RAW,Path('p2b4'),R1,QW):
        assert x.resolve()==Path.cwd()/x

def progress(msg):
    guard()
    f=R/'STATUS.md'
    tmp=f.with_suffix('.part')
    tmp.write_text(lines(msg));tmp.replace(f)
    print(time.strftime('%FT%T'),msg,flush=True)

def cpu(*argv):
    guard()
    subprocess.run([sys.executable,'-B','-m',*argv],check=True,timeout=5400)

def launch(s,part):
    for attempt in (1,2):
        guard()
        if complete(s,part):return
        if attempt==2:time.sleep(45)
        if (R/'PAUSE').exists():raise SystemExit('PAUSE')
        p=subprocess.Popen(['bash','p2b4/run.sh',s,part,str(attempt)],stdin=subprocess.DEVNULL)
        print('started',s,part,attempt,p.pid,flush=True)
        while p.poll() is None:
            progress(f'{s} {part} 正在运行，第 {attempt} 次启动。')
            try:p.wait(timeout=60)
            except subprocess.TimeoutExpired:pass
        print('exit',s,part,p.returncode,flush=True)
        if p.returncode==0:break
    if not complete(s,part):raise RuntimeError((s,part,'incomplete'))

def main():
    guard()
    lock=(STATE/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (STATE/'driver.pid').write_text(str(os.getpid())+'\n')
    check_hashes(R/'frozen.sha256');check_hashes(R/'calibration.sha256')
    assert all(complete(s,'calib') for s in MODELS)
    for part in ('smoke','confirm'):
        for s in MODELS:
            if (R/'PAUSE').exists():raise SystemExit('PAUSE')
            window=RAW/part/s/'window.json'
            window.parent.mkdir(parents=True,exist_ok=True)
            if not window.exists():save(window,dict(start=time.time()))
            launch(s,part)
            t=get(window)
            if 'end' not in t:save(window,dict(t,end=time.time()))
        progress(part+' 计时批次完成，正在核验。')
        if part=='smoke':cpu('p2b4.gate','smoke')
        else:cpu('p2b4.report','export')
    progress('实卡任务和脱敏归档复核完成。')

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        progress('暂停或任务异常。保留所有断点，详见 .runtime/p2b4/driver.log。')
        raise
