from layout import ROOT, V as private, OUTPUT
"""Independent primary-model calculation: damped Poisson Newton fits and numeric derivatives."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
R=OUTPUT/'v3';P=ROOT;O=R/'Source_data';A=R/'Audit'
groups=['reference','ALT','BILI','ALP','combined'];bands=[(0,1),(1,3),(3,6)];checks=[]
for db in ['mimiciv','eicu']:
    q=pd.read_pickle(private/'results_v3'/(db+'_primary.pkl.gz')).sort_values('id')
    n=len(q);ages=(q.age.to_numpy()-65)/10
    cov=np.column_stack([q.group.eq(g) for g in groups[1:]]+[ages,ages**2,q.female,q.ckd,q.dm,q.hf,q.liverhx,np.log(q.basecr.clip(lower=.1)),q.k1]+([q.sexunknown] if q.sexunknown.any() else []))
    X=[];y=[];dur=[];idx=[]
    for j,(start,end) in enumerate(bands):
        active=np.flatnonzero(q.time.to_numpy()>start);ids=q.iloc[active];one=np.zeros((len(ids),3));one[:,j]=1
        X.append(np.c_[one,cov[active]]);dur.extend(np.minimum(ids.time,end)-start);y.extend(np.where(ids.time<=end,ids.cause,0));idx.extend(active)
    X=np.vstack(X);dur=np.asarray(dur);y=np.asarray(y);idx=np.asarray(idx)
    pars=[];infs=[]
    for k in [1,2,3,4]:
        outcome=(y==k).astype(float);b=np.zeros(X.shape[1]);b[:3]=np.log(outcome.sum()/dur.sum());pen=1e-5
        for step in range(100):
            eta=X@b;mu=dur*np.exp(eta);grad=X.T@(outcome-mu)-pen*b;H=(X.T*mu)@X+pen*np.eye(len(b));delta=np.linalg.solve(H,grad)
            if max(abs(grad))<2e-7:break
            old=(outcome@eta)-mu.sum()-.5*pen*(b@b)
            for s in range(28):
                cand=b+delta*2**(-s);new=X@cand
                if max(new)<100 and outcome@new-(dur*np.exp(new)).sum()-.5*pen*(cand@cand)>=old-1e-9:break
            b=cand
        assert max(abs(grad))<1e-4
        U=np.zeros((n,len(b)));np.add.at(U,idx,X*(outcome-mu)[:,None]);infs.append(U@np.linalg.inv(H));pars.append(b)
    B=np.stack(pars);V=np.column_stack(infs);saved=pd.read_csv(O/db/'models.csv').query("anchor=='icu' and spec=='primary'").set_index('group');delta0=None
    for i,g in enumerate(groups):
        z=cov.copy();z[:,:4]=0
        if i:z[:,i-1]=1
        def pred(b):
            mult=np.exp(z@b[:,3:].T);prob=np.zeros(n);surv=np.ones(n)
            for j,(u,v) in enumerate(bands):
                hz=mult*np.exp(b[:,j]);tot=hz.sum(axis=1);mass=-np.expm1(-(v-u)*tot);prob+=surv*mass*hz[:,0]/tot;surv*=1-mass
            return prob
        individual=pred(B);risk=individual.mean();dp=np.empty(B.shape);eps=1e-5
        for a,t in np.ndindex(B.shape):
            off=np.zeros_like(B);off[a,t]=eps;dp[a,t]=(pred(B+off).mean()-pred(B-off).mean())/(2*eps)
        infl=(individual-risk)/n+V@dp.ravel()
        if i==0:r0=risk;delta0=infl
        h=infl-delta0
        if db=='eicu':h=pd.Series(h).groupby(q.site.to_numpy()).sum().to_numpy()
        se=np.sqrt(np.dot(h,h)*len(h)/(len(h)-1));rd=risk-r0
        r=saved.loc[g];err=max(abs(risk-r.risk),abs(rd-r.rd),abs(rd+1.96*se-r.rd_hi),abs(rd-1.96*se-r.rd_lo))
        checks.append([db,g,risk,rd,se,err]);assert err<.0001,(db,g,err)
pd.DataFrame(checks,columns=['db','group','independent_risk','independent_rd','independent_rd_se','max_abs_probability_difference']).to_csv(A/'independent_primary.csv',index=False)
