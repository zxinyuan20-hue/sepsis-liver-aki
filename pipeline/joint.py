from common import *
from scipy.optimize import minimize
def standardized(d):
    x=design(d,False);cuts=np.array([0.,1.,3.,6.]);dt=np.diff(cuts);t=d.time.to_numpy()
    pid,band=np.where(t[:,None]>cuts[:-1]);dur=np.minimum(t[pid],cuts[band+1])-cuts[band]
    X=np.c_[np.eye(3)[band],x[pid]];p=X.shape[1];fits=[];ifs=[]
    for cause in (1,2,3,4):
        y=((d.cause.to_numpy()[pid]==cause)&(t[pid]<=cuts[band+1])).astype(float)
        init=np.zeros(p);init[:3]=np.log(y.sum()/dur.sum());pen=1e-5
        def obj(beta):
            eta=X@beta;mu=dur*np.exp(eta)
            return mu.sum()-y@eta+pen*beta@beta/2,X.T@(mu-y)+pen*beta
        res=minimize(obj,init,jac=True,method='L-BFGS-B',bounds=[(-20,12)]*p,options={'ftol':1e-14,'gtol':1e-7,'maxiter':1000})
        assert res.success;beta=res.x;mu=dur*np.exp(X@beta)
        info=(X.T*mu)@X+pen*np.eye(p);score=np.zeros((len(d),p))
        np.add.at(score,pid,(y-mu)[:,None]*X);ifs.append(score@np.linalg.pinv(info));fits.append(beta)
    betas=np.stack(fits);uis=[];risks=[]
    for j,g in enumerate(groups):
        xx=x.copy();xx[:,:4]=0
        if j:xx[:,j-1]=1
        rates=np.exp((xx@betas[:,3:].T)[:,None,:]+betas[:,:3].T[None,:,:])
        def prob(rr):
            total=rr.sum(axis=2);at_end=np.exp(-total*dt);surv=np.c_[np.ones(len(rr)),np.cumprod(at_end,axis=1)[:,:-1]]
            inc=surv*rr[:,:,0]*(-np.expm1(-total*dt))/total
            return inc.sum(axis=1)
        pred=prob(rates);influence=(pred-pred.mean())/len(d)
        # Differentiate the cumulative incidence with respect to each interval log-rate.
        for k in range(4):
            daily=[]
            for h in range(3):
                v=rates.astype(complex);v[:,h,k]*=np.exp(1j*1e-20)
                daily.append(prob(v).imag/1e-20)
            dv=np.stack(daily,axis=1);grad=np.r_[dv.mean(axis=0),dv.sum(axis=1)@xx/len(d)]
            influence+=ifs[k]@grad
        uis.append(influence);risks.append(pred.mean())
    return np.array(risks),np.asarray(uis)

