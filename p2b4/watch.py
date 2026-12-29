"""Append only the requested devices' telemetry. Tied to the driver PID."""
from p2b4.core import *
import os,re,subprocess,time,sys,json
def main():
    parent=int(sys.argv[1])
    def alive():
        if len(sys.argv)==2:return os.getppid()==parent
        return any(get(R/f'die{d}.json')['phase'] not in ('DEV_PASS','ERROR') for d in DIES) and time.time()<float(sys.argv[2])
    while alive():
        sample={}
        try:
            info=subprocess.check_output(['npu-smi','info'],text=True,timeout=20)
            for d in DIES:
                m=re.search(rf'^\|\s*{d//2}\s+Ascend910\S*\s*\|\s*OK\s*\|\s*\S+\s+(\d+)\s+.*\n\|\s*{d%2}\s+{d}\s*\|[^|]*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|',info,re.M)
                s=R/f'die{d}.json'
                phase=get(s)['phase'] if s.exists() else 'pending'
                if m:sample[d]=dict(core=int(m[2]),temp=int(m[1]),hbm=int(m[3]),phase=phase)
        except (OSError,subprocess.SubprocessError):pass
        with (R/'devices.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(),dies=sample))+'\n')
        for _ in range(10):
            if not alive():return
            time.sleep(1)
if __name__=='__main__':main()
