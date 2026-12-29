import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'model/experiments/mandatory_20260918'))
import run_followup as source
from mpc_followup import solve_mpc
import numpy as np
import pandas as pd

WEIGHTS=(0.02,0.0,0.04)
MODES=('full','full_mean')

def cases():
    for job in source.jobs_for('precision'):
        if job['mode'] in MODES:
            for weight in WEIGHTS:
                folder=ROOT/'runs'/f'{weight:.2f}'/Path(job['output']).name
                yield {**job,'output':str(folder),'weight':weight}

def run(job):
    folder=Path(job['output'])
    if folder.exists():
        raise FileExistsError(f'Use a fresh working copy without runs/ to rerun {folder.name}')
    checks=[]
    def solve(*args):
        cfg=args[8]
        assert cfg['health_constraints'] and cfg['thermal_limit']-cfg['margin']==107
        assert cfg['rainflow_tolerance']==1e-6 and cfg['max_cuts']==160
        cfg['temperature_weight']=job['weight']
        result=solve_mpc(*args)
        plan=result['plan']
        if plan is not None:
            tj=plan['Tj'][:,1:]
            exc=np.maximum(tj-80,0)
            kh=0.25*np.dot(cfg['scenario_weights'],exc.sum(axis=1))
            paid=source.diagnostics(result,cfg)['planned_temperature_penalty_weighted_USD']
            checks.append((len(checks),cfg['temperature_weight'],cfg['health_constraints'],tj.max(),kh,paid,paid-cfg['temperature_weight']*kh))
        return result
    source.solve_mpc=solve
    metrics=source.episode(job)
    pd.DataFrame(checks,columns=['interval','weight_USD_Kh','hard_bounds','peak_prediction_C','predicted_excess_Kh','planned_penalty_USD','slack_minus_direct_USD']).to_csv(folder/'penalty.csv',index=False)
    return metrics['numerical_gate']

if __name__=='__main__':
    jobs=list(cases())
    assert len(jobs)==len({j['output'] for j in jobs})==288
    with ProcessPoolExecutor(max_workers=3) as pool:
        bad=0
        for i,status in enumerate(pool.map(run,jobs),1):
            bad+=status!='PASS'
            if i%12==0:
                print(i,'of',len(jobs),'episodes, numerical flags',bad,flush=True)
