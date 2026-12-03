from model_helpers import *
import json
rows=[];dat=[];coverage=[];admit=[]
for db in ['mimiciv','eicu']:
    q=load(db);raw=pd.read_csv(V/'results_v3'/(db+'.csv.gz'),usecols=['id','anchor','ca_data']);raw=raw[raw.anchor=='icu'].set_index('id')
    for g,x in q.groupby('group'):
        counts=np.zeros((6,4),int);none=0
        for r in x.itertuples():
            end=1440+r.time*1440
            vals=json.loads(raw.at[r.id,'ca_data']);valid=[v[0] for v in vals if v[4] is not None and v[0]>1440 and (v[0]<end-1e-6 or (r.cause not in (2,3) and abs(v[0]-end)<=1e-6))]
            none+=not valid
            if r.cause==1:assert valid and abs(max(valid)-end)<.0001
            for j in range(6):
                left=1440*(j+1);right=left+1440
                if end<=left+1e-6:continue
                complete=end>=right-1e-6;meas=any(left<t<=right+1e-6 for t in valid)
                counts[j,0]+=1;counts[j,1]+=meas;counts[j,2]+=complete;counts[j,3]+=complete and meas
        dat.append([db,g,len(x),int(x.cause.eq(1).sum()),none,int(x.cause.eq(2).sum()),int(x.cause.eq(3).sum()),int(x.cause.eq(4).sum())])
        for j,z in enumerate(counts):rows.append([db,g,j+2,*z])
    for g,x in [('all',q)]+list(q.groupby('group')):
        for k in ['map_low','map_hours','lac','plt']:
            col=x[k];coverage.append([db,g,k,len(x),col.notna().sum(),col.quantile(.25),col.median(),col.quantile(.75),col.min(),col.max()])
    sel=pd.read_csv(OUTPUT/'v3/Source_data/panel_selection.csv')
    for r in sel[sel.db==db].itertuples():admit.append([db,r.panel,r.n,r.no_follow,r.stage1,r.events])
pd.DataFrame(dat,columns=['db','group','n','events','no_test_before_first','deaths','dialyses','discharges']).to_csv(O/'observation.csv',index=False)
pd.DataFrame(rows,columns=['db','group','day','entered','tested','completed','completed_tested']).to_csv(O/'windows.csv',index=False)
pd.DataFrame(coverage,columns=['db','group','marker','n','measured','q25','median','q75','minimum','maximum']).to_csv(O/'physiology.csv',index=False)
pd.DataFrame(admit,columns=['db','panel','n','no_follow','stage1','events']).to_csv(O/'panel_selection.csv',index=False)
