from layout import V, OUTPUT, ROOT
from pathlib import Path
import sys,numpy as np,pandas as pd,json
R=OUTPUT/'v3';P=ROOT;sys.path.insert(0,str(P))
from cohort import riskset,events,groups
O=R/'Source_data';priv=V/'results_v3'
class Bank:
    def __init__(self):self.data={}
    def put(self,name,**row):self.data.setdefault(name,[]).append(row)
bank=Bank()
continuous={'age':'Age, years','basecr':'Reference creatinine, mg/dL','alt':'ALT, U/L','alp':'ALP, U/L','bil':'Total bilirubin, mg/dL','panel_time':'Panel time, hours from ICU admission'}
binary={'female':'Female sex','sexunknown':'Unknown sex','ckd':'Recorded kidney disease','dm':'Recorded diabetes','hf':'Recorded heart failure','liverhx':'Recorded liver disease','k1':'Highest day-1 stage 1','press':'Vasopressor record','vent':'Ventilation record'}
for db in ['mimiciv','eicu']:
    allrows=pd.read_pickle(priv/(db+'_analysis.pkl.gz'));u=allrows[allrows.anchor=='icu'];x=pd.read_pickle(priv/(db+'_primary.pkl.gz'));z=u[riskset(u)]
    model=pd.read_csv(O/db/'models.csv');m=model.query("spec=='primary' and anchor=='icu'").set_index('group')
    for g,q in [('all',x)]+[(g,x[x.group==g]) for g in groups]:
        for col,lab in {**continuous,**binary}.items():
            v=q[col]/60 if col=='panel_time' else q[col];f=v.dropna();stat='median [IQR]' if col in continuous else 'n (%)'
            val=(f'{f.median():.2f} [{f.quantile(.25):.2f}, {f.quantile(.75):.2f}]' if col in continuous else f'{int(sum(f)):,} ({100*f.mean():.1f}%)')
            bank.put('baseline',db=db,group=g,indicator=lab,statistic=stat,N=len(q),available=len(f),missing=len(q)-len(f),value=val)
        if g=='all':continue
        for day,s in q.groupby('k1'):
            bank.put('starting_stage',db=db,group=g,stage=int(day),n=len(s),events=int(s.cause.eq(1).sum()))
        for hour in range(24,169,6):
            t=(hour-24)/24;first=q.time<=t
            rec=dict(db=db,group=g,hour=hour,n=len(q),at_risk_before=int((q.time>=t).sum()),no_first_event_after=int((~first).sum()))
            for i,k in [(1,'aki'),(2,'death'),(3,'dialysis'),(4,'discharge'),(0,'horizon')]:rec[k]=int((first&q.cause.eq(i)).sum())
            bank.put('time_course',**rec)
        bank.put('monitoring',db=db,group=g,n=len(q),no_follow=int(q.k2.isna().sum()),tests_med=q.nlate.median(),tests_q1=q.nlate.quantile(.25),tests_q3=q.nlate.quantile(.75),icu_days_med=((q.los-1440)/1440).clip(upper=6).median(),n_hospitals=q.site.nunique())
        assert (len(q),q.cause.eq(1).sum())==(m.loc[g,'n'],m.loc[g,'events'])
    for complete,s in z.groupby(z.group!='missing'):
        bank.put('panel_selection',db=db,panel='Complete' if complete else 'Incomplete',n=len(s),age_median=s.age.median(),renal_history=int(s.ckd.sum()),stage1=int(s.k1.sum()),no_follow=int(s.k2.isna().sum()),events=int(events(s).cause.eq(1).sum()))
    c=x[x.group=='combined'].copy();c['combo']=np.select([(c.alp>=240)&(c.bil>=2),c.alp>=240],['ALT + ALP + bilirubin','ALT + ALP'],default='ALT + bilirubin')
    for combo,s in c.groupby('combo'):bank.put('components',db=db,combination=combo,n=len(s),events=int(s.cause.eq(1).sum()))
    if db=='mimiciv':
        ms=pd.read_pickle(priv/(db+'_risksets.pkl.gz')).query("anchor=='icu'")
        def status(spec):
            return ms[ms.spec==spec].set_index('id').cause.map(lambda v:'Event' if v==1 else 'Event-free or competing event')
        ov=pd.concat([status('primary').rename('primary'),status('full_KDIGO').rename('inclusive')],axis=1).fillna('Ineligible')
        for (a,b),n in ov.value_counts().items():bank.put('staging_overlap',creatinine=a,inclusive=b,n=n)
for name,rows in bank.data.items():pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
for name in ['models','flow','events']:
    pd.concat([pd.read_csv(O/db/(name+'.csv')).assign(db=db) for db in ['mimiciv','eicu']]).to_csv(O/(name+'.csv'),index=False)
