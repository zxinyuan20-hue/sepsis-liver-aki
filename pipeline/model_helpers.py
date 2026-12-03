from layout import ROOT, V, OUTPUT
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import t as student,chi2
from scipy.spatial import cKDTree
R=OUTPUT/'v4';P=ROOT;O=R/'Data';G=['reference','ALT','BILI','ALP','combined']
def load(db):return pd.read_pickle(V/'results_v4'/(db+'.pkl.gz')).sort_values('id').reset_index(drop=True)
def knots(x):return np.quantile(x,[.05,.35,.65,.95])
def rcs(x,k):
    x=np.asarray(x);z=(x-k[0])/(k[-1]-k[0]);u=(k-k[0])/(k[-1]-k[0]);out=[z]
    for j in [0,1]:
        out.append(np.maximum(z-u[j],0)**3-(1-u[j])/(1-u[-2])*np.maximum(z-u[-2],0)**3+(u[-2]-u[j])/(1-u[-2])*np.maximum(z-1,0)**3)
    return np.column_stack(out)
def basics(q):
    a=(q.age.to_numpy()-65)/10
    return np.column_stack([a,a*a,q.female,q.ckd,q.dm,q.hf,q.liverhx,np.log(np.maximum(q.basecr,.1)),q.k1]+([q.sexunknown] if q.sexunknown.any() else []))
def group(q):return np.column_stack([q.group.eq(g) for g in G[1:]]).astype(float)
def markers(q):return np.log1p(q[['alt','alp','bil']].to_numpy())
def physiology(q):
    a=q[['map_low','lac','plt']].to_numpy(dtype=float);a[:,0]=(a[:,0]-65)/10;a[:,1:]=np.log1p(a[:,1:])
    return a
def support(q):return q[['press','vent']].to_numpy()
def cluster(q,db):
    return pd.factorize(q.site if db=='eicu' else q.id)[0]
def aggregate(z,cl):
    out=np.zeros((cl.max()+1,z.shape[1]));np.add.at(out,cl,z);return out
def impute(q,base,rep):
    a=physiology(q);miss=np.isnan(a);v=np.where(miss,np.nanmedian(a,axis=0),a);rng=np.random.default_rng(62410+rep)
    extra=np.column_stack([np.ones(len(q)),base,group(q),markers(q),support(q),q.time,*[q.cause.eq(i) for i in range(1,5)],np.log1p(q.nprior),np.log1p(q.map_hours.fillna(0)),miss.astype(float)])
    for cycle in range(6):
        for j in range(3):
            m=miss[:,j]
            if not m.any():continue
            z=np.column_stack([extra,np.delete(v,j,axis=1)]);z=z[:,(np.std(z,axis=0)>1e-7)| (np.arange(z.shape[1])==0)]
            seen=z[~m];obs=v[~m,j];inv=np.linalg.inv(seen.T@seen+np.eye(z.shape[1])*.01)
            b=inv@(seen.T@obs);noise=np.dot(obs-seen@b,obs-seen@b)/rng.chisquare(max(len(obs)-len(b),1))
            draw=b+np.linalg.cholesky((inv+inv.T)*noise/2)@rng.normal(size=len(b))
            idx=cKDTree((seen@b)[:,None]).query((z[m]@draw)[:,None],k=5)[1]
            v[m,j]=obs[idx[np.arange(m.sum()),rng.integers(5,size=m.sum())]]
    return v
def fit(X,y,cl):
    b=np.zeros(X.shape[1]);b[0]=np.log(y.mean()/(1-y.mean()));pen=1e-5
    def loss(b):return np.sum(np.logaddexp(0,X@b)-y*(X@b))+.5*pen*(b@b)
    for it in range(80):
        f=expit(X@b);h=(X.T*(f*(1-f)))@X+np.eye(len(b))*pen;score=X.T@(y-f)-pen*b;step=np.linalg.solve(h,score)
        if max(abs(score))<1e-6:break
        old=loss(b);s=1.
        while loss(b+s*step)>old+1e-9 and s>1e-8:s*=.5
        b+=s*step
    assert np.max(abs(score))<1e-4
    inf=(X*(y-f)[:,None])@np.linalg.inv(h)
    return b,inf
def target(q,db,x):
    X=np.column_stack([np.ones(len(q)),group(q),x]);cl=cluster(q,db);b,ib=fit(X,q.cause.eq(1).to_numpy(float),cl);ps=[];ui=[]
    for i in range(5):
        z=X.copy();z[:,1:5]=0
        if i:z[:,i]=1
        p=expit(z@b);ps.append(p.mean());grad=z.T@(p*(1-p))/len(p)
        ui.append((p-p.mean())/len(p)+ib@grad)
    U=np.array(ui).T;U=np.c_[U,U[:,1:]-U[:,[0]]];IF=aggregate(U,cl);V=IF.T@IF*len(IF)/(len(IF)-1)
    return np.r_[ps,np.array(ps[1:])-ps[0]],V
def pool(zs,vs,units):
    z=np.mean(zs,axis=0);u=np.mean(vs,axis=0);m=len(zs);b=np.cov(np.array(zs),rowvar=False) if m>1 else np.zeros_like(u)
    v=u+(1+1/m)*b
    se=np.sqrt(np.maximum(0,np.diag(v)));r=(1+1/m)*np.maximum(0,np.diag(b))/np.maximum(1e-16,np.diag(u));df=np.minimum(units-1,(m-1)*(1+1/np.maximum(r,1e-12))**2) if m>1 else np.full(len(z),units-1)
    return z,se,df
