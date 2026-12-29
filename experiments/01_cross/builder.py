import json
from pathlib import Path
import numpy as np
import pandas as pd

inputs = Path(__file__).resolve().parent / 'inputs'
cfg = json.loads((inputs / 'config.json').read_text(encoding='utf8'))
frame = pd.read_csv(inputs / 'profiles.csv', float_precision='round_trip')

def problem(meta, interval, estimate, ripple_estimate, soc_prefix):

    date = meta['date']
    load_multiplier = float(meta['load_multiplier'])
    ambient_shift = float(meta['ambient_shift_C'])
    cooling = float(meta['cooling'])
    g = frame[frame.date == date]
    previous = frame[frame.date == frame.loc[frame.date < date, 'date'].max()]
    load = np.repeat(g.load_kWh.to_numpy() * cfg['load_scale'] * load_multiplier, 4)
    pv = np.repeat(g.PV_kWh.to_numpy() * cfg['pv_scale'], 4)
    persistence = np.repeat((previous.load_kWh.to_numpy() * cfg['load_scale'] * load_multiplier
                             - previous.PV_kWh.to_numpy() * cfg['pv_scale']), 4)
    net = load - pv
    hours = np.arange(96) / 4
    doy = pd.Timestamp(date).dayofyear
    ambient = 22 + 8 * np.sin(2 * np.pi * (doy - 80) / 365) + 4 * np.sin(2 * np.pi * (hours - 9) / 24)
    ambient += 10 + ambient_shift
    buy = np.where(hours < 6, .12, np.where((hours >= 17) & (hours < 21), .32, .20))
    dr = (hours >= 17) & (hours < 18.5)
    actual_limit = np.where(dr, .6 * np.maximum(net + .2, 0), 1e4)
    t = int(interval)
    horizon = min(cfg['horizon_intervals'], 96 - t)
    adjustment = (net[t] - persistence[t]) * np.exp(-np.arange(horizon) / 8)
    scenarios = persistence[None, t:t+horizon] + adjustment + np.asarray(cfg['centers'])[:, t:t+horizon]
    scenarios[:, 0] = net[t]
    parameters = dict(cfg['mpc'])
    parameters.update(
        rho=cfg['rho'], scenario_weights=cfg['weights'], health_constraints=True,
        rainflow_tolerance=cfg['solver']['rainflow_tolerance_USD'],
        max_cuts=cfg['solver']['max_cuts'], controller_cooling=cooling,
    )
    parameters['grid_limit'] = np.where(
        dr[t:t+horizon], .6 * np.maximum(persistence[t:t+horizon] + adjustment + .2, 0), 1e4)
    parameters['grid_limit'][0] = actual_limit[t]
    capacity = parameters['energy_capacity']
    return {
        'args': (scenarios, ambient[t:t+horizon], buy[t:t+horizon], np.full(horizon, .04),
                 float(soc_prefix[-1] * capacity), np.asarray(estimate), float(ripple_estimate),
                 np.asarray(soc_prefix), parameters, np.asarray(cfg['distance'])),
        'ambient': ambient,
        'parameters': parameters,
    }

