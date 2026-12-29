import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS']:
    os.environ[key] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from builder import inputs, problem
from observer_followup import ThermalObserver
from mpc_audit import solve_mpc

out = inputs.parent / 'results'
keys = pd.read_csv(inputs / 'original_replay.csv', float_precision='round_trip')
with np.load(inputs / 'history.npz') as bundle:
    histories, soc, cols = bundle['history'], bundle['SOC'], bundle['columns']
modes = {'Full':'full', 'IR':'full_mean', 'MC':'mean_contrast'}
methods = {'highs':(1e-7,1e-6), 'highs-ds':(1e-9,1e-8), 'highs-ipm':(1e-9,1e-8)}


def solve(args, context, method, fixed=None):
    tol, rf = methods[method]
    p = dict(args[-2], health_constraints=bool(context['hard']), solver_method=method,
             solver_tolerance=tol, rainflow_tolerance=rf)
    assert p['temperature_weight']==0.02 and p['thermal_limit']-p['margin']==107
    if fixed is not None:
        p['fixed_first_power_kW'] = fixed
    r = solve_mpc(*args[:-2],p,args[-1])
    row = dict(context, method=method, kind='free' if fixed is None else 'fixed',
               fixed_input_kW=fixed, status=r['status'], code=r['solver_status'],
               iterations=r['iterations'], rainflow_gap_USD=r['rainflow_gap'])
    if r['plan'] is None:
        return dict(row, message=r['message'])
    plan = r['plan']
    row.update(action_kW=r['power'], U_USD=r['objective_upper'], D_USD=r['lp_diagnostics']['dual_objective'],
               regularization_USD=r['regularization_value'], simultaneous_kW=r['simultaneous_charge_discharge_kW'],
               nonanticipativity_kW=r['nonanticipativity_error'], **r['constraint_residuals'])
    for key,source in [('master','lp_diagnostics'), ('evaluation','worst_expectation_diagnostics')]:
        for k,v in r[source].items():
            row[f'{key}_{k}'] = v
    for key,margin in [('Tj',107-plan['Tj'][:,1:]),('short',107-(plan['Ts'][:,:-1]+6*plan['q']))]:
        s,t = np.unravel_index(np.argmin(margin),margin.shape)
        row[f'{key}_min_C'] = margin[s,t]
        row[f'{key}_argmin'] = f'{s+1}/{t+1}'
        row[f'{key}_first_C'] = np.min(margin[:,0])
        row[f'{key}_active'] = ' '.join(f'{a+1}/{b+1}' for a,b in np.argwhere(margin<=1e-5)) if context['hard'] else ''
    row['min_C'] = min(row['Tj_min_C'],row['short_min_C'])
    return row


def run_cell(i):
    meta = keys.iloc[i].to_dict()
    k = int(meta['interval'])
    tab = pd.DataFrame(histories[i],columns=cols)
    assert tab.planned_thermal_margin_min_C.idxmin()==k
    rows, args, states = [], {}, {}
    first = tab.ambient_C.iloc[0]
    for name,mode in modes.items():
        obs = ThermalObserver(mode,[first+5.2,first+4],model_cooling=meta['cooling'])
        rng = np.random.default_rng(41)
        previous = (0.,first,0.4)
        for rec in tab.iloc[:k+1].itertuples():
            x,r = obs.update([rec.Tj_start_C,rec.Ts_start_C],*previous,rng)
            previous = rec.executed_mean_kW,rec.ambient_C,rec.ripple
        states[name] = dict(cell=i+1,receiver=name,Tj_est_C=x[0],Ts_est_C=x[1],r_est=r)
        args[name] = problem(meta,k,x,r,soc[i,:k+1])['args']
    rows.append(solve(args['MC'],dict(states['MC'],hard=1),'highs'))
    for hard in [1,0]:
        context = {a:dict(states[a],hard=hard) for a in ['Full','IR']}
        base = {a:solve(args[a],context[a],'highs') for a in context}
        assert all(r['status']=='optimal' for r in base.values())
        rows.extend(base.values())
        for a,b in [('Full','IR'),('IR','Full')]:
            for method in methods:
                if method!='highs':
                    rows.append(solve(args[a],context[a],method))
                rows.append(solve(args[a],context[a],method,base[b]['action_kW']))
    return rows


if __name__ == '__main__':
    out.mkdir(exist_ok=True)
    results = []
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=2) as pool:
        for i,block in enumerate(pool.map(run_cell,range(len(keys))),1):
            results.extend(block)
            if i%12==0:
                print(i,'cells',flush=True)
    table = pd.DataFrame(results)
    table.to_csv(out / 'solves.csv',index=False)
    print(table.groupby(['method','kind','status','code']).size())
    from audit import audit
    audit()

