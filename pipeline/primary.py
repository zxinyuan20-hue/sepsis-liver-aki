from layout import V, OUTPUT, ROOT
from pathlib import Path
import sys,os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from joint import standardized
from common import np,pd,st,groups
from scipy.stats import chi2,norm
from statsmodels.stats.multitest import multipletests
r=[]
for db in ['mimiciv','eicu']:
 d=pd.read_pickle(V/'results_v4'/f'{db}.pkl.gz')
 risks,ifs=standardized(d);u=st.aggregate((ifs[1:]-ifs[0]).T,st.cluster(d,db));cov=u.T@u*len(u)/(len(u)-1);v=risks[1:]-risks[0];se=np.sqrt(np.diag(cov));w=v@np.linalg.solve(cov,v);prob=chi2.sf(w,4)
 for g,rd,s,h in zip(groups[1:],v,se,multipletests(2*norm.sf(abs(v/se)),method='holm')[1]):
  r.append([db,g,len(d),int(d.cause.eq(1).sum()),rd,s,rd-1.96*s,rd+1.96*s,h,prob])
out=pd.DataFrame(r,columns='db group n events rd se lo hi holm global_p'.split())
old=pd.read_csv(ROOT/'expected_primary.csv');assert np.allclose(out[['rd','se','holm','global_p']],old[['rd','se','holm','global_p']],atol=1e-5)
out.to_csv(OUTPUT/'primary_refit.csv',index=False)

