from common import *
import numpy as np,sys
DB=sys.argv[1];mi=DB=='mimiciv';q=cohort(DB).set_index('id')
args=(q.index.astype(int).tolist(),q.panel_time.astype(float).tolist())
prefix="with cohort(id,panel) as (select a,round(b::numeric,6) from unnest(%s::integer[],%s::double precision[]) as t(a,b)), "
prefix+=("b as materialized (select c.*,s.hadm_id,s.intime from cohort c join mimiciv_icu.icustays s on s.stay_id=c.id), " if mi else "b as materialized (select * from cohort), ")
def tm(col):
    return 'round(extract(epoch from ('+col+'-b.intime))/60,6)' if mi else col
if mi:
    labs=f"""select b.id,panel,{tm('l.charttime')} tm,case when itemid=50813 then 'lac' else 'plt' end var,valuenum val
    from b join mimiciv_hosp.labevents l on l.hadm_id=b.hadm_id and l.charttime between b.intime and b.intime+interval '24 hours'
    where (itemid=50813 and valueuom='mmol/L' and valuenum>0 and valuenum<=50) or (itemid=51265 and lower(valueuom) in ('k/ul','10^3/ul') and valuenum between 0 and 2000)"""
    vit=f"""select b.id,panel,{tm('v.charttime')} tm,coalesce(mbp,mbp_ni) val,1 priority from b join mimiciv_derived.vitalsign v on v.stay_id=b.id
    and v.charttime between b.intime and b.intime+interval '24 hours' where coalesce(mbp,mbp_ni) between 20 and 200"""
    support=f"""select b.id,'press' var,min(greatest(0,{tm('v.starttime')})) first from b join mimiciv_derived.vasoactive_agent v on v.stay_id=b.id and v.starttime<=b.intime+interval '24 hours' and v.endtime>=b.intime where coalesce(v.norepinephrine,v.epinephrine,v.dopamine,v.phenylephrine,v.vasopressin) is not null group by b.id
    union all select b.id,'vent',min(greatest(0,{tm('v.starttime')})) from b join mimiciv_derived.treatment_ventilation v on v.stay_id=b.id and v.starttime<=b.intime+interval '24 hours' and v.endtime>=b.intime and v.ventilation_status='InvasiveVent' group by b.id"""
else:
    labs="""select b.id,panel,labresultoffset tm,case when labname='lactate' then 'lac' else 'plt' end var,labresult val from b join eicu.lab l on l.patientunitstayid=b.id and labresultoffset between 0 and 1440 where (labname='lactate' and labmeasurenamesystem='mmol/L' and labresult>0 and labresult<=50) or (labname='platelets x 1000' and labmeasurenamesystem='K/mcL' and labresult between 0 and 2000)"""
    vit="""select b.id,panel,observationoffset tm,systemicmean val,1 priority from b join eicu.vitalperiodic v on v.patientunitstayid=b.id where observationoffset between 0 and 1440 and systemicmean between 20 and 200 union all select b.id,panel,observationoffset,noninvasivemean,2 from b join eicu.vitalaperiodic v on v.patientunitstayid=b.id where observationoffset between 0 and 1440 and noninvasivemean between 20 and 200"""
    support="""select b.id,'press' var,min(chartoffset) first from b join eicu.pivoted_infusion v on v.patientunitstayid=b.id where chartoffset between 0 and 1440 and greatest(dopamine,epinephrine,norepinephrine,phenylephrine,vasopressin)>0 group by b.id"""
with connect(DB) as conn:
    lab=query(conn,prefix+"l as ("+labs+"""), levels as (select id,var,case when var='lac' then max(val) else min(val) end fullval,
    case when var='lac' then max(val) filter(where tm<=panel) else min(val) filter(where tm<=panel) end preval from l group by id,var)
    select l.id,l.var,fullval,preval,min(tm) filter(where val=fullval) first from l join levels using(id,var) group by l.id,l.var,fullval,preval""",args)
    maps=query(conn,prefix+"obs as ("+vit+"""), scopes as (select id,panel,tm,val,priority,least(23,floor(tm/60.0)) hr,m from obs cross join (values ('full'),('pre')) u(m) where m='full' or tm<=panel),
    hourly as (select distinct on(id,m,hr) id,m,hr,min(tm) first,max(tm) last,percentile_cont(.5) within group(order by val) med from scopes group by id,m,hr,priority order by id,m,hr,priority)
    select distinct on(id,m) id,m,med,first,last from hourly order by id,m,med,hr""",args)
    supp=query(conn,prefix+'s as ('+support+') select * from s',args)
panel=q.panel_time.round(6);levels={}
for var in ['lac','plt','map_low','press','vent']:
    first=pd.Series(np.nan,index=q.index);last=first.copy();prev=first.copy()
    if var in ('lac','plt'):
        x=lab[lab['var']==var].set_index('id').reindex(q.index)
        np.testing.assert_allclose(x.fullval.astype(float),q[var],equal_nan=True)
        first=x['first'].astype(float);last=first;prev=x.preval.astype(float)
    elif var=='map_low':
        x=maps[maps.m=='full'].set_index('id').reindex(q.index);first=x['first'].astype(float);last=x['last'].astype(float)
        np.testing.assert_allclose(x.med.astype(float),q[var],equal_nan=True)
        prev=maps[maps.m=='pre'].set_index('id').med.reindex(q.index).astype(float)
    else:
        x=supp[supp['var']==var].set_index('id').reindex(q.index);first=x['first'].astype(float);last=first
        if mi or var=='press':np.testing.assert_array_equal(first.notna(),q[var].astype(bool))
        prev=first.where(first<=panel)
    status=pd.Series('no_record',index=q.index)
    status.loc[last<panel]='before';status.loc[(last==panel)&(first==panel)]='at'
    status.loc[first>panel]='after'
    status.loc[(first<=panel)&(last>=panel)&((first!=panel)|(last!=panel))]='touch_or_span'
    if var=='vent' and not mi:status.loc[q.vent.eq(1)]='positive_untimed'
    levels[var]=(status,prev)
pre=q.copy()
for var,(status,prev) in levels.items():pre[var]=prev.notna().astype(int) if var in ['press','vent'] else prev
pre.to_pickle(V/('optimization_panel_'+DB+'.pkl.gz'))

