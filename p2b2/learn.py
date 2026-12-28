"""Small deterministic CPU predictors. No LLM or third-party tree runtime required."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
FIELDS=('elapsed','tokens','increment','rate','active','thinking','math_chars','newlines',
        'boxes','repeat4','ends_line','previous','agree_last_two','age')

def vector(x):
    return [float(x[k]) if x[k] is not None else -1. for k in FIELDS]

def logistic(x,y):
    mean=x.mean(axis=0);sd=x.std(axis=0)
    sd[sd==0]=1
    z=np.column_stack(((x-mean)/sd,np.ones(len(y))))
    def solve(t):
        def loss(w):
            a=z@w
            reg=w.copy();reg[-1]=0
            return (np.logaddexp(0,a)-t*a).sum()+reg@reg/2,z.T@(expit(a)-t)+reg
        opt=minimize(loss,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=500,ftol=1e-12))
        assert opt.success,opt.message
        w=opt.x[:-1]/sd
        return [*w.tolist(),float(opt.x[-1]-mean@w)]
    return [solve(y==1),solve(y==-1)]

def boost(x,y):
    cuts=[np.unique(np.quantile(col,np.arange(1,32)/32)) for col in x.T]
    bins=[np.searchsorted(c,col) for c,col in zip(cuts,x.T)]
    first=float(y.mean());pred=np.full(len(y),first);trees=[]
    def node(ix,depth):
        e=res[ix];best=None;gain=0.
        if depth and len(ix)>=200:
            for j,b in enumerate(bins):
                g=b[ix]
                n=np.bincount(g,minlength=len(cuts[j])+1).cumsum()[:-1]
                left=np.bincount(g,weights=e,minlength=len(n)+1).cumsum()[:-1]
                mask=(n>=100)&(len(ix)-n>=100)
                if not mask.any():continue
                scores=np.where(mask,left**2/np.maximum(n,1)+(e.sum()-left)**2/np.maximum(len(ix)-n,1)-e.sum()**2/len(ix),-1)
                k=int(scores.argmax())
                if scores[k]>gain:
                    best=(j,k);gain=scores[k]
        if best is None:
            step=float(.08*e.mean());pred[ix]+=step
            return step
        j,k=best
        yes=bins[j][ix]<=k
        return [j,float(cuts[j][k]),node(ix[yes],depth-1),node(ix[~yes],depth-1)]
    for _ in range(60):
        res=y-pred
        trees.append(node(np.arange(len(y)),3))
    return dict(base=first,trees=trees)

def fit(rows):
    pts=[p for r in rows for p in r['points']]
    assert all(r['split']=='train' for r in rows)
    x=np.array([vector(p['x']) for p in pts]);y=np.array([p['y']['delta'] for p in pts],float)
    return dict(lr=logistic(x,y),gb=boost(x,y))
def decide(model,method,x):
    if not x['previous']:return True
    v=vector(x)
    if method=='lr':
        a,b=model['lr']
        # Comparing the two logits is equivalent to comparing their sigmoids.
        return sum((i-j)*k for i,j,k in zip(a,b,v+[1.],strict=True))>0
    assert method=='gb'
    est=model['gb']['base']
    for node in model['gb']['trees']:
        while isinstance(node,list):
            j,c,l,r=node
            node=l if v[j]<=c else r
        est+=node
    return est>0
