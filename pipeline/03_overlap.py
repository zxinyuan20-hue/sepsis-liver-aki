from model_helpers import *
from scipy.optimize import minimize
from scipy.special import logsumexp
db=sys.argv[1];q=load(db);n=len(q);c=cluster(q,db);y=q.cause.eq(1).to_numpy(float)
g=pd.Categorical(q.group,categories=G).codes;one=np.eye(5)[g]
phys=physiology(q);miss=np.isnan(phys);phys=np.where(miss,np.nanmedian(phys,axis=0),phys)
a=basics(q)
lab=['Age','Age squared','Female sex','Kidney history','Diabetes','Heart failure','Liver history','Log reference creatinine','First-day stage 1']+(['Unknown sex'] if q.sexunknown.any() else [])
X=np.column_stack([a,support(q),phys,miss,phys**2])
lab+=['Vasopressor','Ventilation','Lowest MAP','Log lactate','Log platelets','MAP missing','Lactate missing','Platelets missing','MAP squared','Log lactate squared','Log platelets squared']
scale=X.std(axis=0);keep=scale>1e-8;lab=np.array(lab)[keep];X=(X[:,keep]-X[:,keep].mean(axis=0))/scale[keep]
Z=np.column_stack([np.ones(n),X]);p=Z.shape[1];init=np.zeros((p,4));init[0]=np.log(one.sum(axis=0)[1:]/one[:,0].sum());pen=.5
def estimate(freq,initial):
    def fun(b):
        B=b.reshape(p,4);eta=np.c_[np.zeros(n),Z@B];ld=logsumexp(eta,axis=1);prob=np.exp(eta-ld[:,None]);L=freq@(ld-eta[np.arange(n),g])+.5*pen*np.sum(B[1:]**2);grad=Z.T@((prob-one)[:,1:]*freq[:,None]);grad[1:]+=pen*B[1:]
        return L,grad.ravel()
    fit=minimize(fun,initial.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':350,'ftol':1e-11,'gtol':1e-5});assert fit.success,fit.message
    eta=np.c_[np.zeros(n),Z@fit.x.reshape(p,4)];pr=np.exp(eta-logsumexp(eta,axis=1)[:,None]);h=1/(1/pr).sum(axis=1);w=h/pr[np.arange(n),g];wt=w*freq;rr=np.bincount(g,wt*y)/np.bincount(g,wt);return rr,w,fit.x
rr,w,initial=estimate(np.ones(n),init);B=499;seeds=np.random.default_rng(47520);ng=c.max()+1;boot=[]
if "--balance-only" not in sys.argv:
    for rep in range(B):
        count=np.bincount(seeds.integers(ng,size=ng),minlength=ng)
        boot.append(estimate(count[c],initial)[0])
    ar=np.array(boot);res=[]
    for j,k in enumerate(G):
        for typ in ['risk','difference']:
            est=rr[j] if typ=='risk' else rr[j]-rr[0];b=ar[:,j] if typ=='risk' else ar[:,j]-ar[:,0]
            weights=w[g==j];res.append([db,k,typ,est,*np.quantile(b,[.025,.975]),len(weights),weights.sum()**2/(weights@weights),weights.max(),B])
    pd.DataFrame(res,columns=['db','group','measure','estimate','lo','hi','n','ess','max_weight','bootstrap']).to_csv(O/(db+'_overlap.csv'),index=False)
bal=[]
for j,nm in enumerate(lab):
    for state,ww in [('Before',np.ones(n)),('Weighted',w)]:
        for i in range(5):
            for k in range(i):
                x1=X[g==i,j];x0=X[g==k,j];den=np.sqrt((x1.var()+x0.var())/2)
                if den>1e-8:bal.append([db,nm,state,G[i],G[k],(np.average(x1,weights=ww[g==i])-np.average(x0,weights=ww[g==k]))/den])
pd.DataFrame(bal,columns=['db','covariate','state','group1','group0','smd']).to_csv(O/(db+'_balance.csv'),index=False)
if db=='eicu' and '--balance-only' not in sys.argv:
    loo=np.array([estimate((c!=i).astype(float),initial)[0] for i in range(ng)])
    rows=[[k,ng,rr[j]-rr[0],*(np.quantile(loo[:,j]-loo[:,0],[0,.25,.5,.75,1]))] for j,k in enumerate(G[1:],1)]
    pd.DataFrame(rows,columns=['group','hospitals','full','min','q25','median','q75','max']).to_csv(O/'center_influence.csv',index=False)
