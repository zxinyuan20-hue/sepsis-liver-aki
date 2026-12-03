from model_helpers import *
import psycopg2
sys.path.insert(0,str(P))
from cohort import riskset,events
db=sys.argv[1];folder=V;z=pd.read_pickle(folder/'results_v3'/(db+'_analysis.pkl.gz')).query("anchor=='icu' and group!='missing'");q=z[riskset(z,secondary=True)].sort_values('id').reset_index(drop=True)
with psycopg2.connect(dbname=db,options='-c default_transaction_read_only=on -c statement_timeout=600000') as c,c.cursor() as cur:
    cur.execute((O/(db+'_source.sql')).read_text(),(q.id.astype(int).tolist(),));aux=pd.DataFrame(cur.fetchall(),columns=[v[0] for v in cur.description])
for v in ['map_low','map_hours','lac','plt']:aux[v]=pd.to_numeric(aux[v])
q=q.merge(aux,on='id',validate='one_to_one');q.to_pickle(folder/'results_v4'/(db+'_secondary.pkl.gz'))
ref=pd.read_csv(OUTPUT/'v3/Source_data/models.csv');rows=[]
for event,spec in [('worsen','secondary_progress'),('aki3','secondary_stage3')]:
    a=events(q,event);base=basics(a);cl=cluster(a,db);raw=physiology(a);ks=[knots(x[np.isfinite(x)]) for x in raw.T];results=[]
    for rep in range(30):
        val=impute(a,base,rep);features=np.c_[base,support(a),*[rcs(val[:,j],ks[j]) for j in range(3)]]
        results.append(target(a,db,features))
    est,se,df=pool(*zip(*results),units=cl.max()+1)
    for j,g in enumerate(G):
        sub=a[a.group==g];old=ref.query("db==@db and spec==@spec and group==@g and anchor=='icu'").iloc[0];assert (len(sub),sub.cause.eq(1).sum())==(old.n,old.events)
        t=student.ppf(.975,df[j]);row=[db,spec,g,len(sub),sub.cause.eq(1).sum(),est[j],est[j]-t*se[j],est[j]+t*se[j]]
        if j:
            k=j+4;t=student.ppf(.975,df[k]);row.extend([est[k],est[k]-t*se[k],est[k]+t*se[k]])
        else:row.extend([0.,0.,0.])
        rows.append(row)
pd.DataFrame(rows,columns=['db','endpoint','group','n','events','risk','risk_lo','risk_hi','rd','rd_lo','rd_hi']).to_csv(O/(db+'_progression.csv'),index=False)
