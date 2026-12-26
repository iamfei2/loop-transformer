"""Same engine, policy and deadline. Bind the new partition and paired order."""
import os,traceback
from p0d.clean import S,DIES,order2
import p0d.worker as runner
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES
    runner.R=S
    runner.order=order2
    p=S/str(d)
    p.mkdir(exist_ok=True)
    try:runner.execute(d,p)
    except BaseException:
        runner.status(p,'ERROR',trace=traceback.format_exc()[-800:])
        raise
