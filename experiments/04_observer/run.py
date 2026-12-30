import json
import sys
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / '03_weight' / 'model'
SPEC = MODEL / 'experiments' / 'mandatory_20260918'
OUT = HERE / 'generated'
sys.path[:0] = [str(SPEC), str(MODEL)]

from observer_followup import (CONTRAST_DENOMINATOR, CONTRAST_WEIGHTS,
                               SENSOR_SIGMA_C, ThermalObserver)
from plant import simulate_interval, thermal_discretization


def profile(name):
    t = np.arange(96)
    if name == 'fit_profile':
        action = np.clip(80 * np.sin(2 * np.pi * t / 20) + 20 * np.sin(2 * np.pi * t / 7), -100, 100)
        ambient = 24 + 7 * np.sin(2 * np.pi * (t - 18) / 96)
        ripple = .25 + .45 * (.5 + .5 * np.sin(2 * np.pi * t / 19))
    else:
        action = np.clip(85 * np.cos(2 * np.pi * (t + 3) / 27) - 18 * np.sin(2 * np.pi * t / 11), -100, 100)
        ambient = 26 + 9 * np.sin(2 * np.pi * (t - 11) / 96)
        ripple = .25 + .45 * (.5 + .5 * np.cos(2 * np.pi * (t + 2) / 23))
    return action, ambient, ripple


@cache
def physical_trajectory(name, cooling):
    action, ambient, ripple = profile(name)
    states = [np.array([ambient[0] + 3.0, ambient[0] + 2.0])]
    for step in range(95):
        states.append(simulate_interval(states[-1], action[step], ambient[step], ripple[step],
                                        cooling=cooling, protection=False)['state'])
    return np.asarray(states), action, ambient, ripple


def observe(name, cooling, bias, seed, mode, process_scale, measurement_scale, keep_rows=False):
    states, action, ambient, ripple = physical_trajectory(name, cooling)
    observer = ThermalObserver(mode, states[0], process_scale=process_scale,
                               measurement_scale=measurement_scale, model_cooling=1.0)
    rng = np.random.default_rng(seed)
    squared = []
    rows = []
    for step, state in enumerate(states):
        last_p = action[step - 1] if step else 0.0
        last_ambient = ambient[step - 1] if step else ambient[0]
        last_ripple = ripple[step - 1] if step else .4
        estimate, ripple_hat = observer.update(state, last_p, last_ambient, last_ripple, rng, common_bias=bias)
        squared.append((estimate[0] - state[0]) ** 2)
        if keep_rows:
            rows.append({
                'profile': name, 'cooling': cooling, 'image_bias_C': bias, 'seed': seed,
                'mode': mode, 'step': step, 'Tj_true_C': state[0], 'Ts_true_C': state[1],
                'Tj_estimate_C': estimate[0], 'Ts_estimate_C': estimate[1],
                'ripple_true': last_ripple, 'ripple_estimate': ripple_hat,
                'process_scale': process_scale, 'measurement_scale': measurement_scale,
            })
    return float(np.mean(squared)), rows


def transformed_covariance_check():
    transform = np.vstack([np.full(16, 1 / 16), CONTRAST_WEIGHTS / CONTRAST_DENOMINATOR])
    direct = transform @ (np.eye(16) * SENSOR_SIGMA_C ** 2) @ transform.T
    analytic = np.diag([SENSOR_SIGMA_C ** 2 / 16,
                        SENSOR_SIGMA_C ** 2 / CONTRAST_DENOMINATOR])
    return float(np.max(np.abs(direct - analytic)))


def equivalence_check():
    states, action, ambient, ripple = physical_trajectory('independent_eval_profile', 1.0)
    observers = {mode: ThermalObserver(mode, states[0]) for mode in ['mean_contrast', 'full']}
    rngs = {mode: np.random.default_rng(20260918) for mode in observers}
    state_differences, covariance_differences = [], []
    for step, state in enumerate(states):
        last_p = action[step - 1] if step else 0.0
        last_ambient = ambient[step - 1] if step else ambient[0]
        last_ripple = ripple[step - 1] if step else .4
        estimates = {}
        for mode in observers:
            estimates[mode], _ = observers[mode].update(
                state, last_p, last_ambient, last_ripple, rngs[mode], common_bias=-2.0)
        state_differences.append(np.max(np.abs(estimates['mean_contrast'] - estimates['full'])))
        covariance_differences.append(np.max(np.abs(observers['mean_contrast'].covariance
                                                    - observers['full'].covariance)))
    return {
        'transformed_covariance_max_abs_error': transformed_covariance_check(),
        'full_vs_mean_contrast_state_max_abs_error_C': float(max(state_differences)),
        'full_vs_mean_contrast_covariance_max_abs_error': float(max(covariance_differences)),
        'pass_threshold': 1e-10,
        'pass': bool(max(state_differences + covariance_differences + [transformed_covariance_check()]) < 1e-10),
    }


def calibrate():
    contract = json.loads((SPEC / 'contract.json').read_text(encoding='utf-8'))
    spec = contract['experiment_2_mean_contrast']['covariance_calibration']
    def cases(stage):
        design = spec[stage]
        return product(design['cooling'], design['image_bias_C'], design['seeds'])

    grid_rows, choices = [], {}
    for mode in spec['modes']:
        candidates = []
        for q, r in product(spec['process_scales'], spec['measurement_scales']):
            errors = [observe('fit_profile', cooling, bias, seed, mode, q, r)[0]
                      for cooling, bias, seed in cases('fitting')]
            candidates.append(dict(mode=mode, process_scale=q, measurement_scale=r,
                                   fit_Tj_RMSE_C=float(np.sqrt(np.mean(errors)))))
        grid_rows.extend(candidates)
        chosen = min(candidates, key=lambda row: (row['fit_Tj_RMSE_C'],
                                                   abs(np.log10(row['process_scale'])),
                                                   abs(np.log2(row['measurement_scale']))))
        choices[mode] = {k: v for k, v in chosen.items() if k != 'mode'}
    pd.DataFrame(grid_rows).to_csv(OUT / 'observer_calibration_grid.csv', index=False)
    (OUT / 'observer_calibration_choices.json').write_text(json.dumps(choices, indent=2), encoding='utf-8')
    eval_rows = []
    for setting, mode in product(['fixed', 'calibrated'], spec['modes']):
        q = 1.0 if setting == 'fixed' else choices[mode]['process_scale']
        r = 1.0 if setting == 'fixed' else choices[mode]['measurement_scale']
        for cooling, bias, seed in cases('evaluation'):
            _, rows = observe('independent_eval_profile', cooling, bias, seed, mode, q, r, keep_rows=True)
            eval_rows.extend(dict(row, parameterization=setting) for row in rows)
    perstep = pd.DataFrame(eval_rows)
    perstep.to_csv(OUT / 'observer_independent_eval_perstep.csv', index=False, float_format='%.10f')
    (OUT / 'mean_contrast_equivalence.json').write_text(json.dumps(equivalence_check(), indent=2), encoding='utf-8')


def loss_envelope(power, ripple):
    throughput = abs(float(power))
    quadratic = 0.00018 * (1 + float(ripple) ** 2)
    knots = np.linspace(0, 100, 5)
    return max(0.2 + (0.009 + quadratic * (left + right)) * throughput - quadratic * left * right
               for left, right in zip(knots[:-1], knots[1:]))


def observer_mismatch_metrics():
    perstep = pd.read_csv(OUT / 'observer_independent_eval_perstep.csv')
    action, ambient, ripple = profile('independent_eval_profile')
    f, g = thermal_discretization(cooling=1.0, dt=900.0)
    rows = []
    group_keys = ['parameterization', 'cooling', 'image_bias_C', 'seed', 'mode']
    for keys, frame in perstep.groupby(group_keys, sort=True):
        frame = frame.sort_values('step')
        tj_one_step_error, margin_error = [], []
        for row in frame.iloc[:-1].itertuples(index=False):
            step = int(row.step)
            q_pred = loss_envelope(action[step], row.ripple_estimate)
            predicted = f @ np.array([row.Tj_estimate_C, row.Ts_estimate_C]) + g @ np.array([q_pred, ambient[step]])
            tj_one_step_error.append(predicted[0] - frame.loc[frame.step == step + 1, 'Tj_true_C'].iloc[0])
            q_true = loss_envelope(action[step], ripple[step])
            predicted_margin = 107 - (row.Ts_estimate_C + 6 * q_pred)
            actual_margin = 107 - (row.Ts_true_C + 6 * q_true)
            margin_error.append(predicted_margin - actual_margin)
        rows.append({
            **dict(zip(group_keys, keys)),
            'Tj_current_RMSE_C': float(np.sqrt(np.mean((frame.Tj_estimate_C - frame.Tj_true_C) ** 2))),
            'Ts_current_RMSE_C': float(np.sqrt(np.mean((frame.Ts_estimate_C - frame.Ts_true_C) ** 2))),
            'Tj_one_step_RMSE_C': float(np.sqrt(np.mean(np.asarray(tj_one_step_error) ** 2))),
            'short_time_margin_RMSE_C': float(np.sqrt(np.mean(np.asarray(margin_error) ** 2))),
        })
    condition = pd.DataFrame(rows)
    condition.to_csv(OUT / 'observer_mismatch_control_metrics_by_seed.csv', index=False)
    metric_columns = ['Tj_current_RMSE_C', 'Ts_current_RMSE_C', 'Tj_one_step_RMSE_C', 'short_time_margin_RMSE_C']
    summary = condition.groupby(['parameterization', 'mode'], as_index=False)[metric_columns].mean()
    summary.to_csv(OUT / 'observer_mismatch_control_metrics_summary.csv', index=False)
    return summary


def verify():
    ref = HERE / 'results'
    for name in ('observer_calibration_grid.csv', 'observer_independent_eval_perstep.csv',
                 'observer_mismatch_control_metrics_by_seed.csv', 'observer_mismatch_control_metrics_summary.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(OUT / name), pd.read_csv(ref / name),
                                      check_exact=False, atol=1e-8, rtol=0)
    name = 'observer_calibration_choices.json'
    pd.testing.assert_frame_equal(pd.read_json(OUT / name), pd.read_json(ref / name),
                                  check_exact=False, atol=1e-8, rtol=0)
    name = 'mean_contrast_equivalence.json'
    expected, computed = [json.loads((path / name).read_text(encoding='utf-8')) for path in (ref, OUT)]
    assert computed['pass'] and computed['pass_threshold'] == expected['pass_threshold']


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        calibrate()
        summary = observer_mismatch_metrics()
    verify()
    print(summary.round(4).to_string(index=False))
    print('PASS: matched calibration, independent evaluation and RMSE records.')
