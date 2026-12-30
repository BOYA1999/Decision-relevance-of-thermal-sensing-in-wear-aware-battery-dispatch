from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '01_cross'))
from builder import problem
from mpc_audit import solve_mpc as audit
from mpc_fixed import solve_mpc as original

KEY = ['date', 'mode', 'seed', 'load_multiplier', 'ambient_shift_C', 'cooling', 'interval', 'run_relative_path']


def read(path):
    return pd.read_csv(ROOT / path, float_precision='round_trip')


def select():
    rows = read('inputs/screening_population_31104.csv.gz')
    assert len(rows) == 31104 and rows.run_relative_path.nunique() == 324
    assert not rows.duplicated(KEY).any()
    delta = rows.constrained_action_kW - rows.logged_free_action_kW
    np.testing.assert_allclose(delta, rows.hard_thermal_action_effect_kW, atol=1e-12, rtol=0)
    changed = delta.abs() > 1e-4
    active = rows.planned_margin_C <= 1e-5
    assert changed.equals(rows.action_difference) and active.equals(rows.planned_active)
    assert (active & changed).equals(rows.joint_candidate)
    assert (changed.sum(), active.sum()) == (4312, 1812)
    cases = rows[active & changed]
    assert len(cases) == 361 and cases.run_relative_path.nunique() == 198
    assert len(cases.drop_duplicates(['date', 'load_multiplier', 'ambient_shift_C', 'cooling', 'interval'])) == 121
    states = read('inputs/states.csv')
    assert cases[['run_relative_path', 'interval']].reset_index(drop=True).equals(states[['run_relative_path', 'interval']])
    return cases.merge(states, on=['run_relative_path', 'interval'], validate='one_to_one')


def replay(row):
    k = row['interval']
    soc = np.fromstring(row['soc_prefix'], sep=' ')
    assert len(soc) == k + 1
    x = [row['Tj_estimate_C'], row['Ts_estimate_C']]
    args = problem(row, k, x, row['ripple_estimate'], soc)['args']
    p = dict(args[8], health_constraints=False)
    assert p['temperature_weight'] == 0.02 and p['rainflow_tolerance'] == 1e-6 and p['max_cuts'] == 160

    def solve(fn, **params):
        r = fn(*args[:8], dict(p, **params), args[9])
        assert r['status'] == 'optimal'
        return r

    free = solve(original)
    fixed = solve(original, fixed_first_power_kW=row['constrained_action_kW'])
    p.update(throughput_regularizer=1e-7, solver_method='highs-ds', solver_tolerance=1e-9)
    con = solve(audit, health_constraints=True)
    plan = con['plan']
    margin = 107 - max(plan['Tj'][:, 1:].max(), (plan['Ts'][:, :-1] + 6 * plan['q']).max())
    afree = solve(audit)
    afixed = solve(audit, fixed_first_power_kW=con['power'])
    assert margin <= 1e-5 and abs(con['power'] - afree['power']) > 1e-4
    dual = afixed['lp_diagnostics']['dual_objective']
    return dict(
        free_action_kW=free['power'], fixed_returned_action_kW=fixed['power'],
        free_objective_lower_USD=free['objective_lower'], free_objective_upper_USD=free['objective_upper'],
        fixed_objective_lower_USD=fixed['objective_lower'], fixed_objective_upper_USD=fixed['objective_upper'],
        delta_objective_certified_lower_USD=fixed['objective_lower'] - free['objective_upper'],
        delta_objective_certified_upper_USD=fixed['objective_upper'] - free['objective_lower'],
        fixed_target_action_kW=con['power'], recomputed_planned_margin_C=margin,
        free_power_kW=afree['power'], fixed_power_kW=afixed['power'],
        fixed_lp_dual_objective=dual, audit_free_upper_USD=afree['objective_upper'],
        dual_reconstructed_gap_lower_USD=dual - afree['objective_upper'])


if __name__ == '__main__':
    cases = select()
    print('31,104 rows, 4,312 changes, 1,812 active, 361 selected', flush=True)
    with ProcessPoolExecutor(max_workers=2, initializer=threadpool_limits, initargs=(1,)) as pool:
        values = pd.DataFrame(pool.map(replay, cases.to_dict('records'), chunksize=6))
    generated = ROOT / 'generated'
    generated.mkdir(exist_ok=True)
    pd.concat([cases[KEY], values], axis=1).to_csv(generated / 'replay.csv', index=False)
    for file, field in [('fixed_action_certificates', 'delta_objective_certified_lower_USD'),
                        ('dual_gaps', 'dual_reconstructed_gap_lower_USD')]:
        archive = read(f'results/{file}.csv')
        assert archive[KEY].equals(cases[KEY])
        if file == 'dual_gaps':
            archive = archive.rename(columns={'free_objective_upper_USD': 'audit_free_upper_USD'})
        columns = values.columns.intersection(archive.columns)
        np.testing.assert_allclose(values[columns], archive[columns], atol=1e-9, rtol=0)
        gap = values[field]
        counts = [int((gap > t).sum()) for t in (1e-6, 1e-5, 1e-4, 1e-3)]
        assert counts == [361, 351, 307, 216]
        print(file, 'min, median, max (USD):', gap.min(), gap.median(), gap.max(), 'counts:', counts)
    print('PASS: 722 original solves and 1,083 audit solves on the same 361 intervals')
