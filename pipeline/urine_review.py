from common import *
R=OUTPUT
LAST=Path(__file__).resolve().parent
from scipy.special import expit
db='mimiciv';q=cohort(db);full=pd.read_pickle(V/'results_v3/mimiciv_risksets.pkl.gz').query("anchor=='icu' and spec=='full_KDIGO'").set_index('id')
z=q[q.id.isin(full.index)].reset_index(drop=True);orig=full.loc[z.id].reset_index()
# Fixed before reviewing migration: a maximum 2 h gap and no more than 2 h excess accumulated duration.
sql="""with b as materialized (select stay_id,intime,outtime from mimiciv_icu.icustays where stay_id=any(%s)),
g as (select u.stay_id,u.charttime,min(urineoutput) vol,count(*) copies from mimiciv_derived.urine_output u join b using(stay_id) group by 1,2),
l as (select *,extract(epoch from charttime-lag(charttime) over(partition by stay_id order by charttime))/3600 gap from g),
w as (select *, max(coalesce(gap,9999)) over a gap12,max(coalesce(gap,9999)) over c gap24,
bool_and(vol>=0 and copies=1 and vol is not null) over a good12,bool_and(vol>=0 and copies=1 and vol is not null) over c good24
from l window a as(partition by stay_id order by charttime range between interval '12 hours' preceding and current row),
c as(partition by stay_id order by charttime range between interval '24 hours' preceding and current row)),
s as (select b.stay_id id,extract(epoch from k.charttime-b.intime)/60 tm,
k.aki_stage_creat>=2 cr,k.aki_stage_crrt>=2 rr,k.aki_stage_uo>=2 uo,u.uo_tm_12hr>24 and u.uo_rt_12hr is not null long12,
w.gap12<=2 and w.good12 and u.uo_tm_12hr between 12 and 14 and u.uo_rt_12hr is not null and wd.weight=u.weight and u.weight>0 ok12,
w.gap24<=2 and w.good24 and u.uo_tm_24hr between 24 and 26 and u.uo_rt_24hr is not null and wd.weight=u.weight and u.weight>0 ok24,
u.uo_rt_12hr r12,u.uo_rt_24hr r24 from b join mimiciv_derived.kdigo_stages k using(stay_id)
left join mimiciv_derived.kdigo_uo u using(stay_id,charttime) left join w using(stay_id,charttime)
left join mimiciv_derived.weight_durations wd on wd.stay_id=b.stay_id and wd.starttime<=k.charttime and k.charttime<wd.endtime
where k.charttime>b.intime+interval '24 hours' and k.charttime<=least(b.outtime,b.intime+interval '168 hours'))
select id,min(tm) filter(where cr) cr,min(tm) filter(where rr) rr,min(tm) filter(where uo) uo,
min(tm) filter(where uo and ((ok12 and r12<0.5) or (ok24 and r24<0.3))) uog,
min(tm) filter(where long12 and uo) long_event,min(tm) filter(where long12) any_long,
min(tm) filter(where ok12 or ok24) assess from s group by id"""
with connect(db) as c:d=query(c,sql,(z.id.tolist(),)).set_index('id').reindex(z.id).astype(float).reset_index(drop=True)
for k,u in [('original','uo'),('restricted','uog')]:
 z[k]=d[['cr','rr',u]].min(axis=1)
a=events(z,'original');b=events(z,'restricted');assert np.array_equal(orig.cause,a.cause) and np.allclose(orig.time,a.time)
ya=a.cause.eq(1);yb=b.cause.eq(1);assert (ya|~yb).all()
at=a.time*1440+1440;bt=b.time*1440+1440
res=pd.DataFrame({'group':z.group,'N':1,'creat':z.cause.eq(1),'original':ya,'restricted':yb,'lost':ya&~yb,'later':ya&yb&(b.time>a.time+1e-9),'any_long':d.any_long.notna(),'original_first_with_long':ya&np.isclose(at,d.long_event,rtol=0,atol=1e-6),'no_valid_UO_by_disposition':~(d.assess<=bt+1e-6),'no_valid_UO_and_no_recorded_endpoint':~yb&~(d.assess<=bt+1e-6)})
for name,t,y,u in [('original',at,ya,'uo'),('restricted',bt,yb,'uog')]:
 bits=np.stack([np.isclose(t,d[c],rtol=0,atol=1e-6) for c in ['cr','rr',u]],1)
 for j in range(1,8):res[name+'_first_'+str(j)]=y&((bits@np.array([1,2,4]))==j)
 assert np.array_equal(y,(bits.any(axis=1)&y))
res.groupby('group').sum().to_csv(R/'urine_counts.csv')
from scipy.stats import t
out=[];joints=[];s=(LAST/'severity.py').read_text('utf-8');exec(s[s.index('def one('):s.index('ok=pre[')])
analyze('Restricted vs creatinine',z,'full',b)
analyze('Restricted vs original',a,'full',b)
pd.DataFrame(out,columns=['db','analysis','group','N','first_endpoint_events','rd','lo','hi']).to_csv(R/'urine_rd.csv',index=False)
print(res.sum(numeric_only=True).to_dict())


