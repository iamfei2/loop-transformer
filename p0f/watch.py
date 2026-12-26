"""Append only the requested devices' telemetry. Tied to the driver PID."""
from p0f.core import *
import os,re,subprocess,time,sys
def main():
    parent=int(sys.argv[1])
    while os.getppid()==parent:
        sample={}
        try:
            info=subprocess.check_output(['npu-smi','info'],text=True,timeout=20)
            for d in DIES:
                m=re.search(rf'^\|\s*{d//2}\s+Ascend910\S*\s*\|\s*OK\s*\|\s*\S+\s+(\d+)\s+.*\n\|\s*{d%2}\s+{d}\s*\|[^|]*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|',info,re.M)
                s=F/f'die{d}.json'
                phase=get(s)['phase'] if s.exists() else 'pending'
                if m:sample[d]=dict(core=int(m[2]),temp=int(m[1]),hbm=int(m[3]),phase=phase)
        except (OSError,subprocess.SubprocessError):pass
        with (F/'devices.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(),dies=sample))+'\n')
        for _ in range(10):
            if os.getppid()!=parent:return
            time.sleep(1)
if __name__=='__main__':main()
