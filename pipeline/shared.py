from layout import V
import psycopg2, pandas as pd
def cohort(db):
    return pd.read_pickle(V/'results_v4'/(db+'.pkl.gz')).sort_values('id').reset_index(drop=True)
def connect(db):
    c=psycopg2.connect(dbname=db,options='-c default_transaction_read_only=on -c statement_timeout=600000')
    c.set_session(readonly=True,isolation_level='REPEATABLE READ')
    return c
def query(conn,sql,args):
    with conn.cursor() as c:
        c.execute(sql,args)
        return pd.DataFrame(c.fetchall(),columns=[d.name for d in c.description])
