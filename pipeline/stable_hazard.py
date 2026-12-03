"""Cause-specific piecewise exponential models and empirical standardization."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, chi2
from cohort import groups

def design(d,expanded):
    g=pd.get_dummies(pd.Categorical(d.group,categories=groups),dtype=float).iloc[:,1:].to_numpy()
    age=(d.age.to_numpy()-65)/10
    cr=d.basecr.fillna(d.basecr.median()).clip(lower=.1)
    x=np.column_stack([g,age,age**2,d.female,d.ckd,d.dm,d.hf,d.liverhx,np.log(cr),d.k1.fillna(0)])
    if d.basecr.isna().any(): x=np.column_stack([x,d.basecr.isna()])
    if d.sexunknown.any(): x=np.column_stack([x,d.sexunknown])
    if expanded: x=np.column_stack([x,d.press,d.vent])
    return x[:,np.r_[np.ones(4,dtype=bool),np.ptp(x[:,4:],axis=0)>0]]
def model(d,db,expanded=False):
    x=design(d,expanded)
    # Separate baseline rates for days 2, 3-4, 5-7 of ICU. Exact elapsed time within each interval.
    bounds=np.array([0.,1.,3.,6.]); width=np.diff(bounds)
    pid,band=np.where(d.time.to_numpy()[:,None]>bounds[None,:-1])
    dur=np.minimum(d.time.to_numpy()[pid],bounds[band+1])-bounds[band]
    last=d.time.to_numpy()[pid]<=bounds[band+1]
    X=np.column_stack([np.eye(3)[band],x[pid]])
    n=len(d); pars=[]; infl=[]; hrs=[]
    for cause in [1,2,3,4]:
        y=(last & (d.cause.to_numpy()[pid]==cause)).astype(float)
        if not y.any():
            pars.append(None);infl.append(None);continue
        # Weak numeric regularization only to stabilize empty cells in ancillary hazards.
        penalty=1e-5
        def objective(b):
            z=X@b; mu=dur*np.exp(z)
            return (mu-y*z).sum()+.5*penalty*(b@b), X.T@(mu-y)+penalty*b
        init=np.zeros(X.shape[1]);init[:3]=np.log(y.sum()/dur.sum())
        b=init.copy()
        for it in range(100):
            eta=X@b; mu=dur*np.exp(eta)
            score=X.T@(y-mu)-penalty*b
            if np.max(np.abs(score))<1e-6: break
            step=np.linalg.solve((X.T*mu)@X+penalty*np.eye(len(b)),score)
            ll=y@eta-mu.sum()-.5*penalty*(b@b)
            for power in range(36):
                cand=b+step*(.5**power); trial=X@cand
                if trial.max()<500 and y@trial-(dur*np.exp(trial)).sum()-.5*penalty*(cand@cand)>=ll-1e-10: break
            b=cand
        assert np.max(np.abs(score))<1e-5, "Cause-specific score equations did not converge"
        mu=dur*np.exp(X@b)
        info=X.T@(X*mu[:,None])+penalty*np.eye(len(b))
        score=np.zeros((n,len(b)));np.add.at(score,pid,X*(y-mu)[:,None])
        inf=score@np.linalg.pinv(info)
        pars.append(b);infl.append(inf)
        if cause==1:
            cs=pd.DataFrame(inf).groupby(d.site.to_numpy()).sum().to_numpy() if db=='eicu' else inf
            V=cs.T@cs
            block=V[3:7,3:7];bg=b[3:7]
            globalp=chi2.sf(bg@np.linalg.pinv(block)@bg,4)
            for ix in range(4):
                se=np.sqrt(block[ix,ix]);hrs.append((np.exp(bg[ix]),np.exp(bg[ix]-1.96*se),np.exp(bg[ix]+1.96*se)))
    def risks(g):
        xx=x.copy();xx[:,:4]=0
        if g: xx[:,g-1]=1
        rates=np.stack([np.exp(xx@b[3:])[:,None]*np.exp(b[:3])[None,:] if b is not None else np.zeros((n,3)) for b in pars],axis=2)
        tot=rates.sum(axis=2); surv=np.exp(-tot*width)
        before=np.column_stack([np.ones(n),np.cumprod(surv,axis=1)[:,:-1]])
        w=-np.expm1(-tot*width)/tot
        inc=before*rates[:,:,0]*w;prob=inc.sum(axis=1)
        after=np.cumsum(inc[:,::-1],axis=1)[:,::-1]-inc
        wprime=(width*surv-w)/tot
        influence=(prob-prob.mean())/n
        for j,b in enumerate(pars):
            if b is None: continue
            der=((before*rates[:,:,0]*wprime-after*width)*rates[:,:,j])
            if j==0: der+=inc
            grad=np.r_[der.mean(axis=0),xx.T@der.sum(axis=1)/n]
            influence+=infl[j]@grad
        return prob.mean(),influence
    def se(i):
        if db=='eicu':
            i=pd.Series(i).groupby(d.site.to_numpy()).sum().to_numpy()
        return np.sqrt((i@i)*len(i)/(len(i)-1))
    ref,ir=risks(0); result=[]
    for g,name in enumerate(groups):
        p,i=risks(g);diff=p-ref; sr=se(i);sd=se(i-ir)
        sub=d[d.group==name]
        result.append(dict(group=name,n=len(sub),events=int((sub.cause==1).sum()),crude=(sub.cause==1).mean(),risk=p,risk_lo=max(0,p-1.96*sr),risk_hi=min(1,p+1.96*sr),rd=diff,rd_lo=diff-1.96*sd,rd_hi=diff+1.96*sd,global_p=globalp,hr=1 if not g else hrs[g-1][0],hr_lo=1 if not g else hrs[g-1][1],hr_hi=1 if not g else hrs[g-1][2]))
    return result
