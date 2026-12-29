import hashlib
import io
import json
import math
import zipfile
from run import ROOT, MODES, cases, source, np, pd

OUT=ROOT/'results'
REF=ROOT/'reference'
COST=['total_cost_USD','operating_cost_USD','DR_cost_USD','battery_USD','converter_USD']
KEY=['weight','regime','date','seed']
THRESHOLDS=(0.0001,0.01,0.1,0.2,1)

def scale(delta):
    v=np.abs(delta)
    counts={f'n_gt_{t}_kW':int(sum(v>t)) for t in THRESHOLDS}
    return dict(n=len(v),**counts,max_abs_kW=max(v),max_abs_kWh=max(v)/4,
                sum_abs_kWh=math.fsum(v)/4,sum_signed_kWh=math.fsum(delta)/4)

def save(rows,name):
    table=pd.DataFrame(rows)
    table.to_csv(OUT/(name+'.csv'),index=False)
    return table

def check_run(job,archive):
    folder=ROOT/job['output']
    row={k:job[k] for k in KEY+['mode']}
    m=json.loads((folder/'metrics.json').read_text())
    t=pd.read_csv(folder/'intervals.csv',float_precision='round_trip')
    p=pd.read_csv(folder/'penalty.csv',float_precision='round_trip')
    s=json.loads((folder/'solver_checks.json').read_text())
    assert all(m[k]==job[k] for k in ('date','mode','regime','seed'))
    assert list(t.interval)==list(p.interval)==[x['interval'] for x in s]==list(range(96))
    assert all(x['solver_status']==0 and x['status']=='optimal' for x in s)
    assert t.solver_status.eq('optimal').all() and m['numerical_gate']=='PASS'
    assert p.hard_bounds.all() and p.weight_USD_Kh.eq(job['weight']).all()
    assert p.planned_penalty_USD.equals(t.planned_temperature_penalty_weighted_USD)
    assert t.trip.sum()==m['trip']==0 and m['terminal_service_met']
    assert t.rainflow_gap_USD.max()<=1e-6 and t.iterations.max()<=160
    res=max(max(x['constraint_residuals'].values()) for x in s)
    simultaneous=max(x['simultaneous_charge_discharge_kW'] for x in s)
    na=max(x['nonanticipativity_error'] for x in s)
    assert max(res,simultaneous,na)<=2e-6
    with np.load(folder/'physical_traces.npz') as a:
        tj,soc=a['Tj'],a['SOC']
    assert len(tj)==86401 and len(soc)==97 and abs(soc[-1]-.5)<1e-6
    assert max(abs(t.energy_kWh/200-soc[1:]))<1e-10 and max(tj)==m['Tj_peak_C']
    battery=50000*source.battery_wear(soc)
    converter=30000*source.converter_wear(tj)
    price=np.where(t.hour_utc<6,.12,np.where(t.hour_utc.between(17,21,inclusive='left'),.32,.20))
    grid=t.grid_energy_kWh.to_numpy()
    op=np.sum(price*np.maximum(grid,0)-.04*np.maximum(-grid,0))
    dr=2*t.DR_shortfall_kWh.sum()
    ledger_error=abs(op+dr+battery+converter-m['total_cost_USD'])
    assert max(ledger_error,abs(op-m['operating_cost_USD']),abs(dr-m['DR_cost_USD']),abs(battery+converter-m['wear_cost_USD']))<1e-9
    direct=p.predicted_excess_Kh*job['weight']
    assert max(abs(p.planned_penalty_USD-direct-p.slack_minus_direct_USD))<1e-10
    row.update({k:m[k] for k in COST[:3]+['terminal_SOC_error','terminal_correction_USD','trip','Tj_peak_C','hard_thermal_active_intervals','max_rainflow_gap_USD','max_iterations']})
    row.update(battery_USD=battery,converter_USD=converter,ledger_error_USD=ledger_error,solves=len(s),
               predicted_above80=int((p.peak_prediction_C>80+1e-8).sum()),positive_penalty=int((p.planned_penalty_USD>1e-10).sum()),
               max_penalty_USD=p.planned_penalty_USD.max(),max_slack_difference_USD=p.slack_minus_direct_USD.abs().max(),
               max_residual=res,max_simultaneous_kW=simultaneous,max_nonanticipativity_kW=na,
               max_action_execution_error_kW=(t.action_kW-t.executed_mean_kW).abs().max())
    if job['weight']==0.02:
        def load(name):
            return archive.read(folder.name+'/'+name)
        base=json.loads(load('metrics.json'))
        b=pd.read_csv(io.BytesIO(load('intervals.csv')),float_precision='round_trip')
        row.update(ref_cost_error_USD=abs(base['total_cost_USD']-m['total_cost_USD']),
                   ref_action_error_kW=max(abs(b.action_kW-t.action_kW)),
                   ref_interval_match=t.drop(columns='solver_seconds').equals(b.drop(columns='solver_seconds')),
                   ref_solver_match=s==json.loads(load('solver_checks.json')))
    return row,t.action_kW.to_numpy(),t.executed_mean_kW.to_numpy()

def summarize(episodes,deltas):
    pairs=[]
    scales=[]
    impacts=[]
    for (weight,regime),frame in episodes.groupby(KEY[:2]):
        commands=[]
        executed=[]
        for (date,seed),g in frame.groupby(KEY[2:]):
            x=g.set_index('mode')
            delta=x.loc['full',COST]-x.loc['full_mean',COST]
            a,b=[deltas[weight,regime,date,seed,m] for m in MODES]
            commands.extend(a[0]-b[0])
            executed.extend(a[1]-b[1])
            pairs.append(dict(weight=weight,regime=regime,date=date,seed=seed,**delta.to_dict(),**scale(a[0]-b[0])))
        assert len(commands)==2304
        for kind,values in [('command',commands),('executed',executed)]:
            scales.append(dict(source=kind,weight=weight,regime=regime,**scale(values)))
        impacts.append(dict(weight=weight,regime=regime,solves=frame.solves.sum(),active=frame.hard_thermal_active_intervals.sum(),
                            predicted_above80=frame.predicted_above80.sum(),positive_penalty=frame.positive_penalty.sum(),
                            max_penalty_USD=frame.max_penalty_USD.max(),max_slack_difference_USD=frame.max_slack_difference_USD.max()))
    r=pd.read_csv(REF/'common_history_key_moment_replay.csv',float_precision='round_trip')
    assert len(r)==108 and not r.duplicated(['date','load_multiplier','ambient_shift_C','cooling']).any()
    scales.append(dict(source='common_history',weight=.02,regime='selected_stress',**scale(-r.IR_mean_minus_full_action_kW.to_numpy())))
    save(scales,'action_scales')
    save(impacts,'thermal_checks')
    paired=save(pairs,'seed_pairs')
    daily=save(paired.groupby(KEY[:3],as_index=False)[COST].mean(),'date_differences')
    summary=[]
    for (weight,regime),g in daily.groupby(KEY[:2]):
        v=g.total_cost_USD.to_numpy()
        assert len(v)==12
        samples=np.random.default_rng(20260918).integers(0,12,size=(20000,12))
        lo,hi=np.quantile(v[samples].mean(axis=1),[.025,.975])
        summary.append(dict(weight=weight,regime=regime,dates=len(v),mean_USD=v.mean(),median_USD=np.median(v),
                            lo_USD=lo,hi_USD=hi,positive=sum(v>0),negative=sum(v<0),zero=sum(v==0),
                            min_USD=v.min(),max_USD=v.max(),max_abs_USD=max(abs(v))))
    table=save(summary,'cost_summary')
    orig=pd.read_csv(REF/'precision_pairwise_summary.csv')
    for r in table[table.weight==.02].itertuples():
        base=orig[(orig.regime==r.regime)&(orig.comparator=='full_mean')].iloc[0]
        assert np.allclose([r.mean_USD,r.lo_USD,r.hi_USD],[-base.mean_cost_delta_comparator_minus_full_USD,-base.bootstrap_95_high_USD,-base.bootstrap_95_low_USD],rtol=0,atol=1e-12)

def main():
    for line in (ROOT/'inputs.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
    OUT.mkdir(exist_ok=True)
    rows=[]
    traces={}
    with zipfile.ZipFile(REF/'baseline.zip') as z:
        for job in cases():
            row,command,executed=check_run(job,z)
            rows.append(row)
            traces[tuple(row[k] for k in KEY+['mode'])]=(command,executed)
    assert len(rows)==len(traces)==288
    ep=save(rows,'episodes')
    ref=ep[ep.weight==.02]
    assert len(ref)==96 and ref.ref_interval_match.all() and ref.ref_solver_match.all() and ref.ref_cost_error_USD.max()==0
    assert ep[ep.weight==0].max_penalty_USD.max()==0
    summarize(ep,traces)
    maxima={k:float(ep[k].abs().max()) for k in ep if k.startswith('max_') or k in ['terminal_SOC_error','terminal_correction_USD','ledger_error_USD','Tj_peak_C','ref_cost_error_USD','ref_action_error_kW']}
    qa=dict(status='PASS',episodes=len(ep),optimal_solves=int(ep.solves.sum()),trips=int(ep.trip.sum()),baseline_matches=len(ref),
            all_terminal_soc_within_1e_6=True,all_hard_bounds_enabled=True,abs_max=maxima)
    (OUT/'QA.json').write_text(json.dumps(qa,indent=2,allow_nan=False)+'\n')
    print(qa)

if __name__=='__main__':
    main()
