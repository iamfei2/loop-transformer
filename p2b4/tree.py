"""Listwise cross-entropy boosting. One group is one publication decision."""
import numpy as np

def fit(groups,trees=96,depth=3):
    """groups provides (list of features, local target, time until next opportunity)."""
    lengths=np.asarray([len(v) for v,_,_ in groups])
    assert np.min(lengths)>=2 and np.max(lengths)<=7
    count=len(groups)
    gid=np.repeat(np.arange(count),lengths)
    x=np.asarray([r for rows,_,_ in groups for r in rows],float)
    assert np.isfinite(x).all()
    w=np.asarray([dt for _,_,dt in groups],float)
    assert np.all(w>0)
    w=(w/w.mean())[gid]
    offsets=np.cumsum(lengths)-lengths
    target=np.asarray([i for _,i,_ in groups])
    assert np.all(target>=0) and np.all(target<lengths)
    gold=offsets+target
    y=np.zeros(len(x));y[gold]=1.
    cuts=[np.unique(np.quantile(col,np.arange(1,32)/32)) for col in x.T]
    bins=[np.searchsorted(c,col) for c,col in zip(cuts,x.T)]
    pred=np.zeros(len(x));forest=[]
    def build(ix,level):
        g,h=grad[ix],hess[ix]
        G,H=g.sum(),h.sum()
        best=None
        gain=G*G/(H+3.)+1e-10
        if level and len(ix)>=96:
            for j,b in enumerate(bins):
                idx=b[ix]
                k=len(cuts[j])+1
                n=np.bincount(idx,minlength=k).cumsum()[:-1]
                ok=(n>=48)&(len(ix)-n>=48)
                if not ok.any():continue
                l=np.bincount(idx,weights=g,minlength=k).cumsum()[:-1]
                m=np.bincount(idx,weights=h,minlength=k).cumsum()[:-1]
                scores=np.where(ok,l*l/(m+3.)+(G-l)**2/(H-m+3.),-1.)
                i=int(scores.argmax())
                if scores[i]>gain:gain=scores[i];best=(j,i)
        if best is None:
            leaf=float(.08*np.clip(G/(H+3.),-1.5,1.5))
            pred[ix]+=leaf
            return leaf
        j,i=best
        left=bins[j][ix]<=i
        return [j,float(cuts[j][i]),build(ix[left],level-1),build(ix[~left],level-1)]
    for _ in range(trees):
        mx=np.maximum.reduceat(pred,offsets)
        e=np.exp(pred-mx[gid])
        p=e/np.bincount(gid,weights=e)[gid]
        grad=w*(y-p)
        hess=w*p*(1-p)
        forest.append(build(np.arange(len(x)),depth))
    return dict(base=0.,trees=forest,groups=count,rows=len(x),width=x.shape[1])
