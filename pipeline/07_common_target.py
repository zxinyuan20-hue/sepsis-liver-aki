from model_helpers import *
from sklearn.linear_model import LogisticRegression
dbs=['mimiciv','eicu'];qs=[load(b).query('sexunknown==0').reset_index(drop=True) for b in dbs];ns=[len(q) for q in qs];bases=[basics(q) for q in qs];phys=[physiology(q) for q in qs]
# Use common values for imputing the domain classifier. Exclude constant columns.
raw=np.vstack(phys);missing=np.isnan(raw);aux=np.where(missing,np.nanmedian(raw,axis=0),raw)
X=np.c_[np.vstack(bases),np.vstack([support(q) for q in qs]),aux,missing.astype(float)]
sel=X.std(axis=0)>1e-8;X=(X[:,sel]-X[:,sel].mean(axis=0))/X[:,sel].std(axis=0)
dbid=np.repeat([0,1],ns);w=np.concatenate([np.repeat(len(X)/(2*n),n) for n in ns])
domain=LogisticRegression(C=2,max_iter=250).fit(X,dbid,sample_weight=w).predict_proba(X)[:,1]
ix=[(domain[dbid==j]>=.1)&(domain[dbid==j]<=.9) for j in range(2)]
clusters=[cluster(q,b) for q,b in zip(qs,dbs)];gids=np.r_[clusters[0],clusters[1]+clusters[0].max()+1];nall=sum(ns);Z=[];Vs=[]
for rep in range(30):
    vals=[impute(q,b,rep) for q,b in zip(qs,bases)]
    fitstats=[];infl=[]
    for j in [0,1]:
        k=[knots(x[np.isfinite(x)]) for x in phys[j].T]
        features=[np.c_[np.ones(len(q)),group(q),b,support(q),*[rcs(v[:,n],k[n]) for n in range(3)]] for q,b,v in zip(qs,bases,vals)]
        beta,ib=fit(features[j],qs[j].cause.eq(1).to_numpy(float),clusters[j]);stats=[];ui=[]
        for gr in range(5):
            means=[];grads=[];u=np.zeros(nall)
            for h in [0,1]:
                idx=np.flatnonzero(ix[h]);z=features[h][idx].copy();z[:,1:5]=0
                if gr:z[:,gr]=1
                prob=expit(z@beta);means.append(prob.mean());grads.append(z.T@(prob*(1-prob))/len(z))
                off=0 if h==0 else ns[0];u[idx+off]+=.5*(prob-prob.mean())/len(z)
            off=0 if j==0 else ns[0];u[off:off+ns[j]]+=ib@np.mean(grads,axis=0)
            stats.append(np.mean(means));ui.append(u)
        fitstats.append(np.array(stats[1:])-stats[0]);infl.append(np.array(ui[1:]).T-ui[0][:,None])
    U=np.c_[infl[0],infl[1],infl[1]-infl[0]];z=np.r_[fitstats[0],fitstats[1],fitstats[1]-fitstats[0]]
    V=0
    for j,cl in enumerate(clusters):
        u=aggregate(U[:ns[0]] if j==0 else U[ns[0]:],cl);V=V+u.T@u*len(u)/(len(u)-1)
    Z.append(z);Vs.append(V)
z,se,df=pool(Z,Vs,units=len(np.unique(clusters[1])));rows=[]
for j,label in enumerate(dbs+['eicu_minus_mimiciv']):
    for k,g in enumerate(G[1:]):
        i=4*j+k;t=student.ppf(.975,df[i]);rows.append([label,g,z[i],z[i]-t*se[i],z[i]+t*se[i],sum(ix[0]),sum(ix[1]),ns[0],ns[1]])
pd.DataFrame(rows,columns=['contrast','group','estimate','lo','hi','target_mimic','target_eicu','source_mimic','source_eicu']).to_csv(O/'common_target.csv',index=False)
