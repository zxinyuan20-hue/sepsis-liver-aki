from layout import ROOT, V, OUTPUT
from pathlib import Path
import sys,io,json,hashlib
import pandas as pd,psycopg2
R=OUTPUT/'v4';P=ROOT
private=V/'results_v4'; private.mkdir(parents=True,exist_ok=True)
out=R/'Data';out.mkdir(parents=True,exist_ok=True)
db=sys.argv[1];q=pd.read_pickle(V/'results_v3'/(db+'_primary.pkl.gz')).sort_values('id')
if db=='mimiciv':
    sql="""with b as materialized (select stay_id id,hadm_id,intime from mimiciv_icu.icustays where stay_id=any(%s)), 
    v as (select b.id,least(23,floor(extract(epoch from (charttime-intime))/3600)) hr,
    percentile_cont(0.5) within group(order by coalesce(mbp,mbp_ni)) m
    from b join mimiciv_derived.vitalsign v on v.stay_id=b.id and charttime between intime and intime+interval '24 hours'
    where coalesce(mbp,mbp_ni) between 20 and 200 group by 1,2),
    pressure as (select id,min(m) map_low,count(*) map_hours from v group by id),
    labs as (select b.id,max(valuenum) filter(where itemid=50813 and valueuom='mmol/L' and valuenum>0 and valuenum<=50) lac,
    min(valuenum) filter(where itemid=51265 and lower(valueuom) in ('k/ul','10^3/ul') and valuenum between 0 and 2000) plt
    from b join mimiciv_hosp.labevents l on l.hadm_id=b.hadm_id and l.charttime between b.intime and b.intime+interval '24 hours' and itemid in (50813,51265) group by b.id)
    select b.id,p.map_low,p.map_hours,l.lac,l.plt from b left join pressure p using(id) left join labs l using(id)"""
else:
    sql="""with b as materialized (select patientunitstayid id from eicu.patient where patientunitstayid=any(%s)),
    obs as (select b.id,least(23,observationoffset/60) hr,systemicmean v,1 priority from b join eicu.vitalperiodic t on t.patientunitstayid=b.id where observationoffset between 0 and 1440 and systemicmean between 20 and 200
    union all select b.id,least(23,observationoffset/60),noninvasivemean,2 from b join eicu.vitalaperiodic t on t.patientunitstayid=b.id where observationoffset between 0 and 1440 and noninvasivemean between 20 and 200),
    v as (select distinct on(id,hr) id,hr,percentile_cont(0.5) within group(order by v) m from obs group by id,hr,priority order by id,hr,priority),
    pressure as (select id,min(m) map_low,count(*) map_hours from v group by id),
    labs as (select b.id,max(labresult) filter(where labname='lactate' and labmeasurenamesystem='mmol/L' and labresult>0 and labresult<=50) lac,
    min(labresult) filter(where labname='platelets x 1000' and labmeasurenamesystem='K/mcL' and labresult between 0 and 2000) plt
    from b join eicu.lab l on l.patientunitstayid=b.id and labresultoffset between 0 and 1440 and labname in ('lactate','platelets x 1000') group by b.id)
    select b.id,p.map_low,p.map_hours,l.lac,l.plt from b left join pressure p using(id) left join labs l using(id)"""
with psycopg2.connect(dbname=db,options='-c default_transaction_read_only=on -c statement_timeout=600000') as c,c.cursor() as cur:
    cur.execute(sql,(q.id.astype(int).tolist(),)); aug=pd.DataFrame(cur.fetchall(),columns=[v[0] for v in cur.description])
assert len(q)==len(aug) and set(q.id)==set(aug.id)
for k in ['map_low','lac','plt','map_hours']:aug[k]=pd.to_numeric(aug[k])
q=q.merge(aug,on='id',validate='one_to_one');q.to_pickle(private/(db+'.pkl.gz'))
(out/(db+'_source.sql')).write_text(sql,encoding='utf8')
print(db,len(q),q[['map_low','lac','plt']].notna().sum().to_dict(),flush=True)
