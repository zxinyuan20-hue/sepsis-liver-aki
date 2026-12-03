with first_icu as (
select distinct on(subject_id) subject_id,hadm_id,stay_id,icu_intime t,icu_outtime o, hospital_expire_flag from mimiciv_derived.icustay_detail where admission_age>=18 order by subject_id,icu_intime,stay_id
), pop as materialized (
select i.*,greatest(s.suspected_infection_time,s.sofa_time) onset from first_icu i join mimiciv_derived.sepsis3 s using(stay_id) where s.sepsis3 and greatest(s.suspected_infection_time,s.sofa_time) between t-interval '24h' and least(t+interval '24h',o)
), chronic as (select distinct hadm_id from mimiciv_hosp.diagnoses_icd where trim(icd_code) in ('N186','5856','Z992','V4511','V451')), 
base as materialized (select p.stay_id id,p.hadm_id,p.t,p.o, a.anchor,a.z, extract(epoch from(p.o-a.z))/60 los,(c.hadm_id is not null) esrd, 1 site from pop p cross join lateral(values ('onset',p.onset),('icu',p.t)) a(anchor,z) left join chronic c using(hadm_id)),
liver as (select b.id,b.anchor, extract(epoch from(e.charttime-b.z))/60 tm,e.specimen_id panel,e.alt,e.alp,e.bilirubin_total bil from base b join mimiciv_derived.enzyme e on e.hadm_id=b.hadm_id and e.charttime between b.z-interval '7 days' and least(b.o,b.z+interval '24h')),
renal as (select b.id,b.anchor,extract(epoch from(l.charttime-b.z))/60 tm,min(l.valuenum) cr from base b join mimiciv_hosp.labevents l on l.hadm_id=b.hadm_id and l.charttime between b.z-interval '7 days' and least(b.o,b.z+interval '7 days') where l.itemid=50912 and l.valueuom='mg/dL' and l.valuenum>0 and l.valuenum<=50 group by 1,2,3),
rr as (select b.id,b.anchor,min(extract(epoch from(r.charttime-b.z))/60) rt from base b join mimiciv_derived.rrt r on r.stay_id=b.id and r.charttime between b.t and least(b.o,b.z+interval '7 days') where r.dialysis_active=1 group by 1,2),
fullstage as (select b.id,b.anchor,max(k.aki_stage) filter(where k.charttime<=b.z+interval '24h') f1,max(k.aki_stage) filter(where k.charttime>b.z+interval '24h') f2 from base b join mimiciv_derived.kdigo_stages k on k.stay_id=b.id and k.charttime between greatest(b.t,b.z) and least(b.o,b.z+interval '7 days') where k.creat>0 or k.uo_rt_6hr is not null or k.uo_rt_12hr is not null or k.uo_rt_24hr is not null or k.aki_stage_crrt=3 group by 1,2),
pan as (select distinct on (id,anchor) id,anchor,alt,alp,bil,tm from liver where tm>=0 and alt>0 and alp>0 and bil>=0 order by id,anchor,tm,panel),
prev as (select distinct on (id,anchor) id,anchor,alt pa,alp pp,bil pb from liver where tm<0 and alt>0 and alp>0 and bil>=0 order by id,anchor,tm desc,panel),
rolling as (select renal.*,min(cr) over(partition by id,anchor order by tm range between 10080 preceding and 0.000001 preceding) ref7,min(cr) over(partition by id,anchor order by tm range between 2880 preceding and 0.000001 preceding) ref2 from renal),
kst as (select *,case when ref7 is null then null when cr>=3*ref7 or (cr>=4 and (cr>=1.5*ref7 or cr-ref2>=0.3-1e-8)) then 3 when cr>=2*ref7 then 2 when cr>=1.5*ref7 or cr-ref2>=0.3-1e-8 then 1 else 0 end st from rolling),

cov as (select hadm_id,
bool_or(trim(icd_code) ~ '^(585|N18)') ckd,
bool_or(trim(icd_code) ~ '^(250|E1[013])') dm,
bool_or(trim(icd_code) ~ '^(428|I50)') hf,
bool_or(trim(icd_code) ~ '^(571|K7[034]|B18|070|K760|K7581)') liverhx,
bool_or(trim(icd_code) ~ '^(571[256]|K74[3-6]|K703|K717|K831|5762|574[0-9]1)') cirrob
from mimiciv_hosp.diagnoses_icd group by 1),
person as (select distinct subject_id,stay_id,admission_age age,gender from mimiciv_derived.icustay_detail),
death as (select distinct hadm_id,deathtime from mimiciv_hosp.admissions),
supp as (select distinct b.id,b.anchor from base b join mimiciv_derived.vasoactive_agent v on v.stay_id=b.id and v.starttime<=b.z+interval '24h' and v.endtime>=b.z where coalesce(v.norepinephrine,v.epinephrine,v.dopamine,v.phenylephrine,v.vasopressin) is not null),
vent as (select distinct b.id,b.anchor from base b join mimiciv_derived.treatment_ventilation v on v.stay_id=b.id and v.starttime<=b.z+interval '24h' and v.endtime>=b.z and v.ventilation_status='InvasiveVent'),
covs as (select b.id,b.anchor,p.age,p.gender,ckd,dm,hf,liverhx,cirrob,(s.id is not null) press,(v.id is not null) vent,
case when d.deathtime between b.t and b.o then extract(epoch from(d.deathtime-b.z))/60 end death,
false exitunknown from base b join person p on p.stay_id=b.id left join death d using(hadm_id) left join cov c using(hadm_id) left join supp s using(id,anchor) left join vent v using(id,anchor)),
fulltimes as (select b.id,b.anchor,json_agg(json_build_array(extract(epoch from(k.charttime-b.z))/60,k.aki_stage) order by k.charttime) fa from base b join mimiciv_derived.kdigo_stages k on k.stay_id=b.id and k.charttime between greatest(b.t,b.z) and least(b.o,b.z+interval '7 days') where k.creat>0 or k.uo_rt_6hr is not null or k.uo_rt_12hr is not null or k.uo_rt_24hr is not null or k.aki_stage_crrt=3 group by 1,2),
series as (select id,anchor,json_agg(json_build_array(tm,cr,ref7,ref2,st) order by tm) ca from kst group by 1,2)
select b.id,b.anchor,b.site,b.los,b.esrd,p.alt,p.alp,p.bil,p.tm panel_time,prev.pa,prev.pp,prev.pb,r.rt,c.age,c.gender,c.ckd,c.dm,c.hf,c.liverhx,c.cirrob,c.press,c.vent,c.death,c.exitunknown,rs.ca ca_data,f.fa,
false history_esrd from base b join covs c using(id,anchor) left join pan p using(id,anchor) left join prev using(id,anchor) left join series rs using(id,anchor) left join rr r using(id,anchor) left join fulltimes f using(id,anchor)