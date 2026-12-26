import re, subprocess, sys, time
def check(ds):
    assert ds and len(set(ds))==len(ds) and set(ds)<=set(range(8,16))
    info=subprocess.check_output(['npu-smi','info'], text=True,timeout=20)
    for d in ds:
        board=d//2
        assert f'No running processes found in NPU {board} ' in info, f'NPU {board} busy'
        m=re.search(rf'^\|\s*{board}\s+Ascend910\S*\s*\|\s*OK\s*\|.*\n\|\s*{d%2}\s+{d}\s*\|[^|]*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|',info,re.M)
        assert m and int(m[1])==0 and int(m[2])<5000, f'die {d} mapping/health/idle check failed'
        print(time.strftime('%FT%T'),d,board,d%2,'OK',m.groups())
if __name__=='__main__':check(list(map(int,sys.argv[1:])))
