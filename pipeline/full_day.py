from model_helpers import *
db=sys.argv[1];q=load(db);base=basics(q);obs=physiology(q);yy=q.cause.eq(1).to_numpy(float);cl=cluster(q,db);units=cl.max()+1
ks=[np.quantile(x[np.isfinite(x)],[.05,.35,.65,.95]) for x in obs.T]
def sev(q,base,vals):return np.column_stack([base,support(q)]+[rcs(vals[:,j],ks[j]) for j in range(3)])
sets={};rescurve=[];resdist=[];zcont=[];vcont=[]
m=markers(q);mk=[knots(x) for x in m.T];refs=[40,100,1]
grid=[np.geomspace(max(.01,np.percentile(np.expm1(x),5)),np.percentile(np.expm1(x),95),51) for x in m.T]
spline=np.column_stack([rcs(m[:,j],mk[j]) for j in range(3)])
def add(label,fitres):sets.setdefault(label,[]).append(fitres)
add('Base',target(q,db,base));allok=~np.isnan(obs).any(axis=1)
cc=q[allok].reset_index(drop=True);add('Complete physiology',target(cc,db,sev(cc,base[allok],obs[allok])))
for rep in range(30):
    vals=impute(q,base,rep)
    for shift,name in [(1.,'Physiology MI'),(1.5,'Higher unmeasured lactate'),(1/1.5,'Lower unmeasured lactate')]:
        a=vals.copy();mis=np.isnan(obs[:,1]);a[mis,1]=np.log1p(shift*np.expm1(a[mis,1]));add(name,target(q,db,sev(q,base,a)))
    X=np.column_stack([np.ones(len(q)),spline,sev(q,base,vals)]);beta,ib=fit(X,yy,cl)
    phi=aggregate(ib,cl);V=phi.T@phi*units/(units-1);zs=[];us=[]
    for j,values in enumerate(grid):
        xx=rcs(np.log1p(values),mk[j])-rcs(np.log1p([refs[j]]),mk[j]);sl=slice(1+3*j,4+3*j)
        zs.extend(xx@beta[sl]);us.extend(np.einsum('ij,jk,ik->i',xx,V[sl,sl],xx))
    zcont.append(np.array(zs));vcont.append(np.diag(us))
out=[]
for name,results in sets.items():
    z,se,df=pool(*zip(*results),units=units if name!='Complete physiology' else len(np.unique(cluster(cc,db))))
    frame=cc if name=='Complete physiology' else q
    for j in range(9):
        quant=student.ppf(.975,df[j]);adj=student.ppf(1-.05/8,df[j]);idx=j if j<5 else j-4;subset=frame[frame.group==G[idx]]
        out.append([db,name,'risk' if j<5 else 'difference',G[idx],len(subset),subset.cause.eq(1).sum(),z[j],z[j]-quant*se[j],z[j]+quant*se[j],z[j]-adj*se[j],z[j]+adj*se[j]])
pd.DataFrame(out,columns=['db','fit','measure','group','n','events','estimate','lo','hi','family_lo','family_hi']).to_csv(O/(db+'_fits.csv'),index=False)
z,se,df=pool(zcont,vcont,units)
for j,(marker,values) in enumerate(zip(['ALT','ALP','Bilirubin'],grid)):
    for k,val in enumerate(values):
        ix=51*j+k;quant=student.ppf(.975,df[ix]);rescurve.append([db,marker,val,refs[j],np.exp(z[ix]),np.exp(z[ix]-quant*se[ix]),np.exp(z[ix]+quant*se[ix])])
    bins=np.geomspace(values[0],values[-1],18);cnt,edges=np.histogram(np.expm1(m[:,j]),bins=bins)
    for x,y,n in zip(edges,edges[1:],cnt):resdist.append([db,marker,x,y,n])
pd.DataFrame(rescurve,columns=['db','marker','value','reference','odds_ratio','lo','hi']).to_csv(O/(db+'_continuous.csv'),index=False)
pd.DataFrame(resdist,columns=['db','marker','low','high','n']).to_csv(O/(db+'_distribution.csv'),index=False)
print(db,'30 imputations complete',flush=True)
