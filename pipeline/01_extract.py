from layout import ROOT, V, OUTPUT
from pathlib import Path
import gzip,sys,json,hashlib
import psycopg2
R=OUTPUT/'v3';P=ROOT
private=V/'results_v3';private.mkdir(parents=True,exist_ok=True)
audit=R/'Audit';audit.mkdir(parents=True,exist_ok=True)
db=sys.argv[1];assert db in ('mimiciv','eicu')
source=(P/(db+'_frozen.sql')).read_text(encoding='utf8')
if db=='mimiciv':
    clocks=source.split('rolling as (')[0]+"""clock_panel as (
    select distinct on(id,anchor) id,anchor,tm,panel from liver where anchor='icu' and tm>=0 and alt>0 and alp>0 and bil>=0 order by id,anchor,tm,panel)
    select c.id,c.tm,max(extract(epoch from(l.storetime-b.z))/60) stored
    from clock_panel c join base b using(id,anchor) join mimiciv_hosp.labevents l on l.hadm_id=b.hadm_id and l.specimen_id=c.panel and l.charttime=b.z + c.tm::double precision * interval '1 minute'
    where l.itemid in (50861,50863,50885) and l.valuenum is not null
    group by c.id,c.tm having count(distinct l.itemid) filter(where l.storetime is not null)=3"""
else:
    clocks=source.split('rolling as (')[0]+"""clock_panel as (select id,tm from pan)
    select c.id,c.tm,max(l.labresultrevisedoffset) stored from clock_panel c join eicu.lab l on c.id=l.patientunitstayid and c.tm=l.labresultoffset
    where l.labname in ('ALT (SGPT)','alkaline phos.','total bilirubin') and l.labresult is not null group by c.id,c.tm having count(distinct l.labname) filter(where l.labresultrevisedoffset is not null)=3"""
with psycopg2.connect(dbname=db,options='-c default_transaction_read_only=on -c enable_nestloop=off -c statement_timeout=900000') as conn:
    conn.set_session(isolation_level='REPEATABLE READ',readonly=True)
    with conn.cursor() as cur:
        cur.execute('select current_database(),current_setting(\'transaction_read_only\'),txid_current_snapshot()::text')
        meta=dict(zip(['database','read_only','transaction_snapshot'],cur.fetchone()))
        for n,s in [(db,source),(db+'_clock',clocks)]:
            dest=private/(n+'.csv.gz')
            tmp=dest.with_suffix('.partial')
            with gzip.open(tmp,'wt',encoding='utf8',newline='') as stream:cur.copy_expert('copy ('+s+') to stdout with csv header',stream)
            tmp.replace(dest)
            meta[n+'_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
meta['sql_sha256']=hashlib.sha256(source.encode()).hexdigest()
(audit/(db+'_extract.json')).write_text(json.dumps(meta,indent=2),encoding='utf8')
print(db,'completed',flush=True)
