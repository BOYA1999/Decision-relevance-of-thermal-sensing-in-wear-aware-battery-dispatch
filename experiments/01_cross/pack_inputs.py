"""Optional extraction from the original reconstruction directory."""
import json, sys
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent / 'inputs'
old = root / 'experiments' / 'mandatory_20260918'
closure = root / 'experiments' / 'mechanism_closure_20260918'
source = closure / 'results' / 'common_history_key_moment_replay.csv'
copyfile(source, out / 'original_replay.csv')
keys = pd.read_csv(source)
cfg = json.loads((root / 'config.json').read_text(encoding='utf8'))
data = pd.read_csv(root / 'data' / 'household4_hourly_2016_2017.csv')
data['date'] = data.utc_timestamp.str[:10]
data = data[data.strict_usable_day]
dates = sorted(set(keys.date))
days = dates + [data.loc[data.date < d, 'date'].max() for d in dates]
data.loc[data.date.isin(days), ['date','load_kWh','PV_kWh']].to_csv(out / 'profiles.csv', index=False)
contract = json.loads((old / 'contract.json').read_text(encoding='utf8'))
params = {k:cfg[k] for k in ['mpc','load_scale','pv_scale','centers','rho','weights','distance','horizon_intervals']}
params['solver'] = contract['uniform_solver_rule']
(out / 'config.json').write_text(json.dumps(params, indent=2), encoding='utf8')
cols = ['planned_thermal_margin_min_C','planned_Tj_margin_min_C','planned_surface_margin_min_C',
        'ambient_C','ripple','Tj_start_C','Ts_start_C','executed_mean_kW','Tj_estimate_C',
        'Ts_estimate_C','ripple_estimate','action_kW','counterfactual_no_hard_thermal_action_kW']
histories, soc, hashes = [], [], {}
for row in keys.itertuples():
    cell = f'L{round(row.load_multiplier*100):03d}_A{round(row.ambient_shift_C*10):03d}_C{round(row.cooling*100):03d}'
    run = old / 'runs' / 'thermal' / cell / f'{row.date}_heatwave_dr_full_41'
    tab = pd.read_csv(run / 'intervals.csv')
    assert tab.interval.tolist() == list(range(96)) and tab.planned_thermal_margin_min_C.idxmin() == row.interval
    histories.append(tab[cols].to_numpy())
    soc.append(np.load(run / 'physical_traces.npz')['SOC'])
    for name in ['intervals.csv','physical_traces.npz']:
        hashes[(run/name).relative_to(root).as_posix()] = sha256((run/name).read_bytes()).hexdigest()
np.savez_compressed(out / 'history.npz', columns=cols, history=histories, SOC=soc)
for file in [source, root / 'config.json', root / 'data' / 'household4_hourly_2016_2017.csv',
             old / 'contract.json', closure / 'run_closure.py']:
    hashes[file.relative_to(root).as_posix()] = sha256(file.read_bytes()).hexdigest()
(out / 'sources.json').write_text(json.dumps(hashes, indent=2), encoding='utf8')
