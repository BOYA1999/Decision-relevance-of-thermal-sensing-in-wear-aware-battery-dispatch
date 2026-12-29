import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(BASE)]

from mpc_followup import solve_mpc
from observer_followup import ThermalObserver
from plant import battery_wear, converter_wear, power_loss, simulate_interval


def load_data():
    frame = pd.read_csv(BASE / 'data/household4_hourly_2016_2017.csv')
    frame['date'] = frame.utc_timestamp.str[:10]
    return frame[frame.strict_usable_day].copy()


def diagnostics(result, parameters):
    plan = result.get('plan')
    if plan is None:
        return {k: np.nan for k in [
            'planned_Tj_margin_min_C', 'planned_surface_margin_min_C',
            'planned_thermal_margin_min_C', 'planned_temperature_penalty_weighted_USD',
            'planned_temperature_penalty_max_USD']}
    limit = parameters['thermal_limit'] - parameters['margin']
    tj_margin = float(limit - np.max(plan['Tj'][:, 1:]))
    surface_margin = float(limit - np.max(plan['Ts'][:, :-1] + 6.0 * plan['q']))
    penalty = 0.25 * parameters['temperature_weight'] * plan['excess'].sum(axis=1)
    weights = np.asarray(parameters['scenario_weights'])
    return {
        'planned_Tj_margin_min_C': tj_margin,
        'planned_surface_margin_min_C': surface_margin,
        'planned_thermal_margin_min_C': min(tj_margin, surface_margin),
        'planned_temperature_penalty_weighted_USD': float(weights @ penalty),
        'planned_temperature_penalty_max_USD': float(penalty.max()),
    }


def episode(job):
    threadpool_limits(1)
    output = Path(job['output'])
    metrics_file = output / 'metrics.json'
    if metrics_file.exists():
        return json.loads(metrics_file.read_text(encoding='utf-8'))
    cfg = json.loads((BASE / 'config.json').read_text(encoding='utf-8'))
    contract = json.loads((HERE / 'contract.json').read_text(encoding='utf-8'))
    frame = load_data()
    date, mode, regime, seed = job['date'], job['mode'], job['regime'], int(job['seed'])
    load_multiplier = float(job.get('load_multiplier', 1.0))
    ambient_shift = float(job.get('ambient_shift_C', 0.0))
    cooling = float(job.get('cooling', 1.0))
    g = frame[frame.date == date]
    previous = frame[frame.date == frame.loc[frame.date < date, 'date'].max()]
    assert len(g) == len(previous) == 24
    load = np.repeat(g.load_kWh.to_numpy() * cfg['load_scale'] * load_multiplier, 4)
    pv = np.repeat(g.PV_kWh.to_numpy() * cfg['pv_scale'], 4)
    persistence = np.repeat((previous.load_kWh.to_numpy() * cfg['load_scale'] * load_multiplier
                             - previous.PV_kWh.to_numpy() * cfg['pv_scale']), 4)
    net = load - pv
    hours = np.arange(96) / 4
    doy = pd.Timestamp(date).dayofyear
    ambient = 22 + 8 * np.sin(2 * np.pi * (doy - 80) / 365) + 4 * np.sin(2 * np.pi * (hours - 9) / 24)
    if regime == 'heatwave_dr':
        ambient += 10
    ambient += ambient_shift
    ripple = .25 + .45 * (.5 + .5 * np.sin(2 * np.pi * hours / 6 + doy / 20))
    buy = np.where(hours < 6, .12, np.where((hours >= 17) & (hours < 21), .32, .20))
    dr = (hours >= 17) & (hours < 18.5) & (regime == 'heatwave_dr')
    actual_limit = np.where(dr, .6 * np.maximum(net + .2, 0), 1e4)
    parameters = dict(cfg['mpc'])
    parameters.update(
        rho=cfg['rho'], scenario_weights=cfg['weights'], health_constraints=True,
        rainflow_tolerance=contract['uniform_solver_rule']['rainflow_tolerance_USD'],
        max_cuts=contract['uniform_solver_rule']['max_cuts'], controller_cooling=cooling,
    )
    observer = ThermalObserver(mode, [ambient[0] + 5.2, ambient[0] + 4], model_cooling=cooling)
    capacity = parameters['energy_capacity']
    rng = np.random.default_rng(seed)
    state = np.array([ambient[0] + 5.2, ambient[0] + 4.])
    energy, soc = capacity / 2, [.5]
    junction = [state[0]]
    rows, solves = [], []
    tripped, last_p, last_ambient, last_ripple = False, 0., ambient[0], .4
    started = time.perf_counter()
    for t in range(96):
        estimate, rhat = observer.update(state, last_p, last_ambient, last_ripple, rng)
        h = min(cfg['horizon_intervals'], 96 - t)
        adjustment = (net[t] - persistence[t]) * np.exp(-np.arange(h) / 8)
        scenarios = persistence[None, t:t+h] + adjustment + np.asarray(cfg['centers'])[:, t:t+h]
        scenarios[:, 0] = net[t]
        parameters['grid_limit'] = np.where(dr[t:t+h], .6 * np.maximum(persistence[t:t+h] + adjustment + .2, 0), 1e4)
        parameters['grid_limit'][0] = actual_limit[t]
        if tripped:
            result = {'power': 0., 'status': 'latched_trip', 'solve_seconds': 0., 'iterations': 0,
                      'rainflow_gap': 0., 'constraint_residuals': {}, 'plan': None}
        else:
            result = solve_mpc(scenarios, ambient[t:t+h], buy[t:t+h], np.full(h, .04), energy,
                               estimate, rhat, np.asarray(soc), parameters, np.asarray(cfg['distance']))
        valid = result['status'] in ['optimal', 'cut_limit', 'latched_trip']
        action = float(result.get('power', 0.)) if valid else 0.
        action = float(np.clip(action, -(capacity * .9 - energy) / (.25 * .98),
                               (energy - capacity * .1) * .98 / .25))
        diag = diagnostics(result, parameters)
        counter_action = np.nan
        counter_status = 'not_run'
        if job.get('counterfactual') and not tripped and result.get('plan') is not None:
            counter_parameters = dict(parameters)
            counter_parameters['health_constraints'] = False
            counter = solve_mpc(scenarios, ambient[t:t+h], buy[t:t+h], np.full(h, .04), energy,
                                estimate, rhat, np.asarray(soc), counter_parameters, np.asarray(cfg['distance']))
            counter_status = counter['status']
            if counter_status in ['optimal', 'cut_limit']:
                counter_action = float(np.clip(counter['power'], -(capacity * .9 - energy) / (.25 * .98),
                                               (energy - capacity * .1) * .98 / .25))
        event = simulate_interval(state, action, ambient[t], ripple[t], cooling=cooling, protection=True)
        p = event['power_kW']
        q = power_loss(p, ripple[t])
        grid = net[t] - p + q
        cost = float((buy[t] * np.maximum(grid, 0) - .04 * np.maximum(-grid, 0)).sum() / 3600)
        shortfall = float(np.maximum(grid - actual_limit[t], 0).sum() / 3600)
        energy += float(np.sum(np.maximum(-p, 0) * .98 - np.maximum(p, 0) / .98) / 3600)
        row = {
            'interval': t, 'hour_utc': hours[t], 'load_kW': load[t], 'PV_kW': pv[t],
            'ambient_C': ambient[t], 'ripple': ripple[t], 'ripple_estimate': rhat,
            'Tj_start_C': state[0], 'Tj_estimate_C': estimate[0], 'Ts_start_C': state[1],
            'Ts_estimate_C': estimate[1], 'Tj_peak_C': event['peak_Tj'], 'action_kW': action,
            'counterfactual_no_hard_thermal_action_kW': counter_action,
            'hard_thermal_action_effect_kW': action - counter_action,
            'executed_mean_kW': float(p.mean()), 'energy_kWh': energy,
            'operating_cost_USD': cost, 'DR_shortfall_kWh': shortfall,
            'grid_energy_kWh': float(grid.sum() / 3600), 'loss_energy_kWh': float(q.sum() / 3600),
            'trip': int(event['tripped']), 'thermal_exceedance_seconds': int(np.sum(event['Tj'][1:] > 110)),
            'solver_status': result['status'], 'counterfactual_solver_status': counter_status,
            'solver_seconds': result['solve_seconds'], 'rainflow_gap_USD': result.get('rainflow_gap', np.nan),
            'iterations': result['iterations'], **diag,
        }
        rows.append(row)
        solves.append({
            'interval': t,
            **{k: result.get(k) for k in ['status', 'solver_status', 'message', 'constraint_residuals',
                                          'simultaneous_charge_discharge_kW', 'nonanticipativity_error',
                                          'objective_lower', 'objective_upper', 'objective_gap']},
            **diag,
        })
        tripped = tripped or event['tripped']
        state = event['state']
        junction.extend(event['Tj'][1:])
        soc.append(energy / capacity)
        last_p, last_ambient, last_ripple = float(p.mean()), ambient[t], ripple[t]
    table = pd.DataFrame(rows)
    bw, cw = battery_wear(soc), converter_wear(junction)
    operating = table.operating_cost_USD.sum()
    dr_cost = table.DR_shortfall_kWh.sum() * parameters['dr_penalty']
    wear_cost = 250 * capacity * bw + cfg['converter_capex'] * cw
    terminal_deficit = capacity / 2 - energy
    terminal_correction = max(terminal_deficit, 0) / .98 * buy[-1] - max(-terminal_deficit, 0) * .98 * .04
    activity_tol = contract['experiment_1_thermal_activity']['activity_tolerance_C']
    near_tol = contract['experiment_1_thermal_activity']['near_limit_threshold_C']
    action_tol = contract['experiment_1_thermal_activity']['action_change_threshold_kW']
    finite_margin = table.planned_thermal_margin_min_C.dropna()
    summary = {
        'kind': job['kind'], 'date': date, 'mode': mode, 'regime': regime, 'seed': seed,
        'load_multiplier': load_multiplier, 'ambient_shift_C': ambient_shift, 'cooling': cooling,
        'operating_cost_USD': float(operating), 'DR_cost_USD': float(dr_cost),
        'battery_wear': bw, 'converter_wear': cw, 'wear_cost_USD': float(wear_cost),
        'terminal_correction_USD': float(terminal_correction),
        'total_cost_USD': float(operating + dr_cost + wear_cost),
        'energy_adjusted_cost_USD': float(operating + dr_cost + wear_cost + terminal_correction),
        'terminal_SOC': float(energy / capacity), 'terminal_SOC_error': float(energy / capacity - .5),
        'trip': int(tripped), 'thermal_exceedance_hours': float(table.thermal_exceedance_seconds.sum() / 3600),
        'DR_shortfall_kWh': float(table.DR_shortfall_kWh.sum()),
        'Tj_RMSE_C': float(np.sqrt(np.mean((table.Tj_estimate_C - table.Tj_start_C) ** 2))),
        'Tj_peak_C': float(max(junction)), 'FEC': float(np.abs(np.diff(soc)).sum() / 2),
        'minimum_planned_thermal_margin_C': float(finite_margin.min()) if len(finite_margin) else np.nan,
        'hard_thermal_active_intervals': int((finite_margin <= activity_tol).sum()),
        'hard_thermal_near_intervals': int(((finite_margin > activity_tol) & (finite_margin <= near_tol)).sum()),
        'hard_thermal_action_limiting_intervals': int(((table.planned_thermal_margin_min_C <= activity_tol)
                                                       & (table.hard_thermal_action_effect_kW.abs() > action_tol)).sum()),
        'max_hard_thermal_action_effect_kW': float(table.hard_thermal_action_effect_kW.abs().max()) if job.get('counterfactual') else np.nan,
        'planned_temperature_penalty_weighted_sum_USD': float(table.planned_temperature_penalty_weighted_USD.sum()),
        'planned_temperature_penalty_weighted_max_USD': float(table.planned_temperature_penalty_weighted_USD.max()),
        'solver_p95_seconds': float(table.solver_seconds.quantile(.95)),
        'max_rainflow_gap_USD': float(table.rainflow_gap_USD.max()),
        'max_iterations': int(table.iterations.max()),
        'solver_status_counts': table.solver_status.value_counts().to_dict(),
        'numerical_gate': 'PASS' if table.solver_status.isin(['optimal', 'latched_trip']).all() else 'REVISE',
        'terminal_service_met': bool(abs(energy / capacity - .5) < 1e-6),
        'elapsed_seconds': time.perf_counter() - started,
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'intervals.csv', index=False)
    np.savez_compressed(output / 'physical_traces.npz', Tj=np.asarray(junction), SOC=np.asarray(soc))
    metrics_file.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (output / 'solver_checks.json').write_text(json.dumps(solves, indent=2), encoding='utf-8')
    return summary


def output_name(date, regime, mode, seed):
    return f'{date}_{regime}_{mode}_{seed}'


def jobs_for(kind):
    contract = json.loads((HERE / 'contract.json').read_text(encoding='utf-8'))
    jobs = []
    if kind == 'precision':
        spec = contract['experiment_3_all_date_precision']
        for date in spec['dates']:
            for regime in spec['regimes']:
                for mode in spec['modes']:
                    for seed in spec['seeds']:
                        jobs.append({'kind': kind, 'date': date, 'regime': regime, 'mode': mode, 'seed': seed,
                                     'output': str(HERE / 'runs' / kind / output_name(date, regime, mode, seed))})
    else:
        spec = contract['experiment_1_thermal_activity']
        for date in spec['dates']:
            for load_multiplier in spec['load_multipliers']:
                for ambient_shift in spec['ambient_additional_shifts_C']:
                    for cooling in spec['cooling_resistance_multipliers']:
                        cell = f'L{round(load_multiplier*100):03d}_A{round(ambient_shift*10):03d}_C{round(cooling*100):03d}'
                        for mode in spec['modes']:
                            jobs.append({'kind': kind, 'date': date, 'regime': spec['regime'], 'mode': mode,
                                         'seed': spec['seed'], 'load_multiplier': load_multiplier,
                                         'ambient_shift_C': ambient_shift, 'cooling': cooling, 'counterfactual': True,
                                         'output': str(HERE / 'runs' / kind / cell /
                                                       output_name(date, spec['regime'], mode, spec['seed']))})
    return jobs


def run(kind, workers):
    jobs = jobs_for(kind)
    destination = HERE / 'runs' / kind
    destination.mkdir(parents=True, exist_ok=True)
    summaries = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(episode, job): job for job in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            result = future.result()
            summaries.append(result)
            pd.DataFrame(summaries).sort_values(['date', 'mode', 'seed']).to_csv(destination / 'summary.csv', index=False)
            if count % 12 == 0 or count == len(jobs):
                failures = sum(x['numerical_gate'] != 'PASS' for x in summaries)
                print(f'{kind}: {count}/{len(jobs)} completed; numerical_gate_failures={failures}', flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['precision', 'thermal', 'all'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.command in ('precision', 'all'):
        run('precision', args.workers)
    if args.command in ('thermal', 'all'):
        run('thermal', args.workers)


if __name__ == '__main__':
    main()
