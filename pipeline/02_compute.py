from layout import ROOT, V, OUTPUT
from pathlib import Path
import os,sys,json,hashlib
from decimal import Decimal
import numpy as np,pandas as pd
R=OUTPUT/'v3';P=ROOT;sys.path.insert(0,str(P))
from cohort import label,riskset,events,groups
from models import model
db=sys.argv[1];priv=V/'results_v3';O=R/'Source_data'/db;O.mkdir(parents=True,exist_ok=True)
raw=pd.read_csv(priv/(db+'.csv.gz'));assert not raw.duplicated(['id','anchor']).any()
assert raw[['alt','alp','bil','panel_time']].notna().sum(1).isin([0,4]).all()
for k in ['esrd','history_esrd','ckd','dm','hf','liverhx','cirrob','press','vent','exitunknown']:raw[k]=raw[k].eq('t').astype(int)
raw['female']=raw.gender.str.lower().isin(['f','female']).astype(int)
raw['sexunknown']=(~raw.gender.str.lower().isin(['f','female','m','male'])).astype(int)
def arr(a):return json.loads(a) if isinstance(a,str) else []
def first(s):return min(s,default=np.nan)
derived=[];measurements=0;stage_checks=0;clock_tolerance=0
for row in raw.itertuples():
    c=arr(row.ca_data); full=arr(row.fa); h=[];times=[]
    for index,(t,v,r7,r2,k) in enumerate(c):
        assert not times or t>times[-1]
        # The SQL clock is numeric minutes. Compare rounded times to avoid float boundary noise.
        past7=[val for time,val in h if round(t-time,6)<=10080]
        past2=[val for time,val in h if round(t-time,6)<=2880]
        a=min(past7,default=None);b=min(past2,default=None)
        assert a==r7 and b==r2, 'rolling reference mismatch'
        if a is None:assert k is None
        else:
            val,base=Decimal(str(v)),Decimal(str(a))
            ac=(val>=Decimal('1.5')*base or (b is not None and val-Decimal(str(b))>=Decimal('0.3')))
            calc=3 if val>=3*base or (val>=4 and ac) else 2 if val>=2*base else int(ac)
            if calc!=k:
                assert min(abs(v/a-z) for z in (1.5,2,3))<1e-9 or (b is not None and abs(v-b-.3)<1e-9), 'non-boundary staging mismatch'
                clock_tolerance+=1
                c[index][4]=calc
            stage_checks+=1
        h.append((t,v));times.append(t)
    measurements+=len(c)
    early=[z for z in c if 0<=z[0]<=1440 and z[4] is not None]
    late=[z for z in c if 1440<z[0]<=min(row.los,10080) and z[4] is not None]
    k=max((z[4] for z in early),default=np.nan)
    derived.append([k,max((z[4] for z in late),default=np.nan),early[0][2] if early else np.nan,sum(z[0]<0 for z in c),len(late),first(z[0] for z in late if z[4]>=2),first(z[0] for z in late if z[4]>k),first(z[0] for z in late if z[4]==3),max((v for t,v in full if 0<=t<=1440 and v is not None),default=np.nan),first(t for t,v in full if 1440<t<=min(row.los,10080) and v is not None and v>=2)])
d=raw.drop(columns=['ca_data','fa']).copy()
d['k1 k2 basecr nprior nlate aki2 worsen aki3 full1 full2'.split()]=pd.DataFrame(derived,index=d.index)
clock=pd.read_csv(priv/(db+'_clock.csv.gz'));assert clock.id.is_unique
d=d.merge(clock,on='id',how='left',validate='many_to_one')
d['verified']=(d.anchor=='icu') & d.tm.eq(d.panel_time)&d.stored.between(d.tm,1440)
d['group']=label(d)
d.to_pickle(priv/(db+'_analysis.pkl.gz'))
rawinfo={'candidate_anchor_rows':len(d),'distinct_candidates':d.id.nunique(),'creatinine_measurements_in_anchor_records':measurements,'stages_reconstructed':stage_checks,'threshold_roundoff_corrections':clock_tolerance,'icu_rows':int(d.anchor.eq('icu').sum())}
(R/'Audit'/(db+'_rebuild.json')).write_text(json.dumps(rawinfo,indent=2),encoding='utf8')
M=[];Flow=[];E=[];membership=[]
for a,u in d.groupby('anchor'):
    keep=pd.Series(True,index=u.index)
    filters=[('Early sepsis',keep.copy()),('Alive and in ICU at hour 24',(u.los>1440)&~u.death.le(1440)),('No documented ESKD or maintenance dialysis',(u.esrd+u.history_esrd)==0),('No early dialysis',~u.rt.le(1440)),('First-day creatinine stage assessable',u.k1.notna()),('Highest first-day stage 0 or 1',u.k1.isin([0,1])),('Complete liver panel',u.group!='missing')]
    for step,cond in filters:
        start=keep.sum();keep &=cond;Flow.append([a,step,keep.sum(),start-keep.sum()])
    specs=['primary'] if a!='icu' else ['primary','severity','ALP210','ALP260','exclude_cirr_obstr','repeat_measured','prior_creatinine','timestamp','composite','secondary_progress','secondary_stage3']+(['full_KDIGO'] if db=='mimiciv' else [])
    for spec in specs:
        full=spec=='full_KDIGO';sec=spec.startswith('secondary')
        x=u[riskset(u,'full1' if full else 'k1',sec)].copy()
        x['group']=label(x,210 if spec=='ALP210' else 260 if spec=='ALP260' else 240)
        x=x[x.group!='missing'].copy()
        if spec=='exclude_cirr_obstr':x=x[x.cirrob==0].copy()
        if spec=='repeat_measured':x=x[x.k2.notna()].copy()
        if spec=='prior_creatinine':x=x[x.nprior>0].copy()
        if spec=='timestamp':x=x[x.verified].copy()
        if full:x.k1=x.full1
        endpoint='full2' if full else 'worsen' if spec=='secondary_progress' else 'aki3' if spec=='secondary_stage3' else 'aki2'
        y=events(x,endpoint,spec=='composite').sort_values('id').copy()
        assert set(y.group)==set(groups)
        membership.append(y[['id','group','time','cause']].assign(anchor=a,spec=spec))
        if spec=='primary':
            assert y.basecr.notna().all()
            for g,z in y.groupby('group'):
                E.append([a,g,len(z)]+[int(z.cause.eq(i).sum()) for i in [1,2,3,4,0]])
            if a=='icu':y.to_pickle(priv/(db+'_primary.pkl.gz'))
        for row in model(y,db,spec=='severity'): M.append(dict(anchor=a,spec=spec,**row))
pd.concat(membership).to_pickle(priv/(db+'_risksets.pkl.gz'))
pd.DataFrame(M).to_csv(O/'models.csv',index=False)
pd.DataFrame(Flow,columns=['anchor','step','remaining','excluded']).to_csv(O/'flow.csv',index=False)
pd.DataFrame(E,columns=['anchor','group','n','aki','death','dialysis','discharge','horizon']).to_csv(O/'events.csv',index=False)
print(db,'Rebuilt and fitted',len(M),'rows',flush=True)
