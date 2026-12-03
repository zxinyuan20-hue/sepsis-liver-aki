from pathlib import Path
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from layout import V, OUTPUT, ROOT
Q=OUTPUT
P=ROOT
import numpy as np,pandas as pd
import model_helpers as st
from shared import cohort,connect,query
from cohort import riskset,events,groups
from models import model,design
from scipy.stats import norm,chi2,t
def save(rows,n):pd.DataFrame(rows).to_csv(Q/(n+'.csv'),index=False,encoding='utf-8-sig')
def conf(q,db,mode,x):
    return [dict(db=db,analysis=mode,**r) for r in model(q,db)]

