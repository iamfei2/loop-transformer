"""Descriptive thinning of the archived P1 E2E progress events, no engine rerun."""
from p2.core import *
from p1.sensitivity import integrate
from p0f.analysis import unpack
from p0g.core import G
from statistics import mean
from p2.check import check_hashes

def replay():
    check_hashes(Path('runs/p1/e2e.sha256'))
    keys={r['id'] for r in get(G/'manifest.json')['rows'] if r['fresh']}
    rows=[r for p in unpack(Path('runs/p1/e2e.json.gz'))['packs'] for r in p['rows'] if r['id'] in keys]
    assert len(rows)==len({(r['id'],r['seed']) for r in rows})==933
    def value(keep):
        return mean(integrate([z for z in r['arms']['progress']['events'] if z[2]<0 or z[2] in keep],0,128) for r in rows)
    when=MARKS['progress']
    return dict(n=len(rows),estimand='event thinning only, original full run times and natural path',
                auc={','.join(str(when[i]) for i in k):value(k) for n in range(5) for k in itertools.combinations(range(4),n)})
if __name__=='__main__':
    x=replay()
    p=R/'replay.json'
    if not p.exists():save(p,x)
    assert get(p)==x
    print(x)
