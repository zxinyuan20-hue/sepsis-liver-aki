from layout import V
from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
groups=['reference','ALT','BILI','ALP','combined']
def arr(x):
    return json.loads(x) if isinstance(x,str) else []
def build(db):
    d=pd.read_csv(V/(db+'.csv.gz'))
    assert not d.duplicated(['id','anchor']).any()
    bools=['esrd','history_esrd','ckd','dm','hf','liverhx','cirrob','press','vent','exitunknown']
    for k in bools: d[k]=d[k].eq('t').astype(int)
    d['female']=d.gender.str.lower().isin(['f','female']).astype(int)
    d['sexunknown']=(~d.gender.str.lower().isin(['f','female','m','male'])).astype(int)
    rows=[]
    for r in d.itertuples():
        c=arr(r.ca_data)
        assert all(v[0]<w[0] for v,w in zip(c,c[1:]))
        early=[v for v in c if 0<=v[0]<=1440 and v[4] is not None]
        late=[v for v in c if v[0]>1440 and v[0]<=min(r.los,10080) and v[4] is not None]
        k1=max((v[4] for v in early),default=np.nan)
        k2=max((v[4] for v in late),default=np.nan)
        def fst(series,fn):
            return min((t for t,s in series if t>1440 and s is not None and fn(s)),default=np.nan)
        st=[(v[0],v[4]) for v in late]
        full=arr(r.fa)
        fk=max((v[1] for v in full if 0<=v[0]<=1440 and v[1] is not None),default=np.nan)
        before=[v for v in c if v[0]<0]
        rows.append((k1,k2,early[0][2] if early else np.nan,len(before),len(late),fst(st,lambda s:s>=2),fst(st,lambda s:s>k1),fst(st,lambda s:s==3),fk,fst(full,lambda s:s>=2),max((v[0] for v in late),default=np.nan)))
    cols='k1 k2 basecr nprior nlate aki2 worsen aki3 full1 full2 lastcr'.split()
    d[cols]=pd.DataFrame(rows,index=d.index,columns=cols)
    return d.drop(columns=['fa','ca_data'])
def label(d,cut=240):
    a=d.alt.ge(120); p=d.alp.ge(cut); j=d.bil.ge(2)
    return np.select([d.alt.isna(),a&(p|j),a,p,j],['missing','combined','ALT','ALP','BILI'],default='reference')
def riskset(d,stage='k1',secondary=False):
    s=d[stage]
    return (d.los>1440)&(d.death.isna()|(d.death>1440))&~d.esrd.astype(bool)&~d.history_esrd.astype(bool)&(d.rt.isna()|(d.rt>1440))&(s.isin([1,2]) if secondary else s.isin([0,1]))
def events(d,endpoint='aki2',composite=False):
    # At the same timestamp: death, RRT, AKI, then live ICU exit. Administrative end last.
    t=np.column_stack([d.death,d.rt,d[endpoint],d.los,np.full(len(d),10080.)])
    t[~np.isfinite(t)]=np.inf
    idx=t.argmin(axis=1)
    d=d.copy()
    d['time']=(t.min(axis=1)-1440)/1440
    d['cause']=np.array([2,1 if composite else 3,1,4,0])[idx]
    assert d.time.between(0,6,inclusive='right').all()
    return d
