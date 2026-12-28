"""Assign one checked low port per local worker. No takeover of existing jobs."""
import socket,sys,os
from p2b3.core import DIES
def port(d,attempt):
    assert d in DIES and attempt in (1,2)
    for base in range(19300+(attempt-1)*4000,22300+(attempt-1)*4000,200):
        p=base+10*(d-8)
        try:
            with socket.socket() as srv:srv.bind(('',p))
        except OSError:continue
        return p
    raise RuntimeError('no available port')
if __name__=='__main__':
    d=int(sys.argv[1]);attempt=int(sys.argv[2])
    assert not os.environ.get('ASCEND_RT_VISIBLE_DEVICES')
    print(port(d,attempt))
