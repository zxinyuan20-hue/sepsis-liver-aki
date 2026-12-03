from model_helpers import *
sys.path.insert(0,str(P))
import stable_hazard as hazard
db=sys.argv[1];q=load(db);base=basics(q);a=physiology(q);ks=[knots(x[np.isfinite(x)]) for x in a.T];Z=[];V=[]
for rep in range(30):
    v=impute(q,base,rep);nuis=np.column_stack([base,support(q)]+[rcs(v[:,i],ks[i]) for i in range(3)])
    u,sv,_=np.linalg.svd(nuis-nuis.mean(axis=0),full_matrices=False)
    x=np.column_stack([group(q),u[:,sv>1e-8]*np.sqrt(len(q))])
    hazard.design=lambda d,expanded:x
    h=pd.DataFrame(hazard.model(q,db)).set_index('group').loc[G]
    Z.append(np.r_[h.risk,h.rd.iloc[1:]])
    se=np.r_[np.maximum(h.risk_hi-h.risk,h.risk-h.risk_lo),h.rd_hi.iloc[1:]-h.rd.iloc[1:]]/1.96
    V.append(np.diag(se**2))
z,se,df=pool(Z,V,cluster(q,db).max()+1);rows=[]
for j in range(9):
    t=student.ppf(.975,df[j]);rows.append([db,G[j if j<5 else j-4],'risk' if j<5 else 'difference',z[j],z[j]-t*se[j],z[j]+t*se[j]])
pd.DataFrame(rows,columns=['db','group','measure','estimate','lo','hi']).to_csv(O/(db+'_hazard.csv'),index=False)
