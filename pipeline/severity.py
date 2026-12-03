from common import *
from scipy.special import expit
from statsmodels.stats.multitest import multipletests
db=sys.argv[1];q=cohort(db);pre=pd.read_pickle(V/('optimization_panel_'+db+'.pkl.gz')).reset_index().sort_values('id').reset_index(drop=True)
assert np.array_equal(q.id,pre.id)
out=[];joints=[]
def one(q,x,y):
    X=np.c_[np.ones(len(q)),st.group(q),x];cl=st.cluster(q,db);b,inf=st.fit(X,np.asarray(y,dtype=float),cl);pr=[];us=[]
    for g in range(5):
        xx=X.copy();xx[:,1:5]=0
        if g:xx[:,g]=1
        p=expit(xx@b);pr.append(p.mean());us.append((p-p.mean())/len(p)+inf@(xx.T@(p*(1-p))/len(p)))
    return np.array(pr[1:])-pr[0],st.aggregate((np.array(us[1:])-us[0]).T,cl)
def analyze(name,z,style,both=None,cc=False):
    base=st.basics(z);obs=st.physiology(z);units=len(np.unique(st.cluster(z,db)))
    ks=[st.knots(col[np.isfinite(col)]) for col in obs.T]
    pairs=[]; zvals=[];vv=[]
    for rep in range(1 if cc or style=='base' else 30):
        aux=base if both is None else np.c_[base,both.time,*[both.cause.eq(c) for c in range(1,5)]]
        if style=='base':x=base
        else:
            raw=obs if cc else st.impute(z,aux,rep)
            support=z[['press']].to_numpy() if style=='early' and db=='eicu' else st.support(z)
            x=np.c_[base,support,*[st.rcs(raw[:,j],ks[j]) for j in range(3)]]
        a,u=one(z,x,z.cause.eq(1))
        if both is not None:
            b,v=one(z,x,both.cause.eq(1));a=np.r_[a,b,b-a];u=np.c_[u,v,v-u]
        zvals.append(a);vv.append(u.T@u*units/(units-1))
    m=len(vv);a,se,df=st.pool(zvals,vv,units);cov=np.mean(vv,axis=0)+(1+1/m)*np.cov(zvals,rowvar=False) if m>1 else vv[0]
    for k,setname in enumerate([''] if both is None else [' creatinine',' inclusive',' paired change']):
        sl=slice(4*k,4*k+4);va=a[sl];cv=cov[sl,sl];w=va@np.linalg.solve(cv,va);joints.append([db,name+setname,w,chi2.sf(w,4)])
        for j,g in enumerate(groups[1:],4*k):
            cut=t.ppf(.975,df[j])*se[j];out.append([db,name+setname,g,len(z),int(z.cause.eq(1).sum()),a[j],a[j]-cut,a[j]+cut])
ok=pre[['map_low','lac','plt']].notna().all(axis=1)
assert ok.sum()==(2255 if db=='mimiciv' else 2188)
for name,d,style in [('Matched base',q,'base'),('Matched by panel',pre,'early'),('Matched full day',q,'full')]:
    analyze(name,d.loc[ok].reset_index(drop=True),style,cc=True)
analyze('By panel MI',pre,'early')
analyze('Full day MI',q,'full')
analyze('AKI or new dialysis MI',events(q,composite=True),'full')
analyze('Exclude cirrhosis or obstruction MI',q[q.cirrob.eq(0)].reset_index(drop=True),'full')
if db=='mimiciv':
    full=pd.read_pickle(V/'results_v3/mimiciv_risksets.pkl.gz').query("anchor=='icu' and spec=='full_KDIGO'").set_index('id')
    z=q[q.id.isin(full.index)].reset_index(drop=True);v=full.loc[z.id].reset_index()
    assert len(z)==4383 and z.cause.eq(1).sum()==317 and v.cause.eq(1).sum()==1695
    analyze('Paired full day MI',z,'full',v)
pd.DataFrame(out,columns=['db','analysis','group','N','first_endpoint_events','rd','lo','hi']).to_csv(Q/(db+'_severity.csv'),index=False)
pd.DataFrame(joints,columns=['db','analysis','wald','global_p']).to_csv(Q/(db+'_wald.csv'),index=False)
