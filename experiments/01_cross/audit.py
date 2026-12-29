import json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy

here = Path(__file__).resolve().parent
out = here / 'results'
inp = here / 'inputs'
activity, change, gap = 1e-5, 1e-4, 1e-6


def classify(lo,hi):
    if lo>gap:
        return 'worse'
    if hi<=gap:
        return 'near'
    return 'unresolved'


def audit():
    t = pd.read_csv(out / 'solves.csv', float_precision='round_trip')
    src = pd.read_csv(inp / 'original_replay.csv', float_precision='round_trip')
    with np.load(inp / 'history.npz') as history:
        raw = dict(zip(history['columns'],history['history'].transpose(2,0,1)))
    assert len(src)==108 and len(t)==2700
    idx = t.set_index(['cell','hard','receiver','method','kind'],verify_integrity=True)
    moments, methods, pairs = [], [], []
    for i,key in src.iterrows():
        cell,k = i+1,int(key.interval)
        m = {a:key[a] for a in ['date','load_multiplier','ambient_shift_C','cooling','interval']}
        m.update(cell=cell,seed=41)
        margins = raw['planned_thermal_margin_min_C'][i]
        assert k==margins.argmin()
        m['minimum_ties'] = int(np.sum(margins==margins[k]))
        f,ir,mc = [idx.loc[cell,1,a,'highs','free'] for a in ['Full','IR','MC']]
        estimate = ['Tj_est_C','Ts_est_C']
        m['MC_state_error_C'] = (mc[estimate]-f[estimate]).abs().max()
        m['MC_action_delta_kW'] = mc.action_kW-f.action_kW
        m['MC_margin_delta_C'] = mc.min_C-f.min_C
        m['IR_Tj_delta_C'] = ir.Tj_est_C-f.Tj_est_C
        m['IR_Ts_delta_C'] = ir.Ts_est_C-f.Ts_est_C
        m['IR_margin_delta_C'] = ir.min_C-f.min_C
        m['original_changed'] = abs(key.IR_mean_minus_full_action_kW)>change
        m['reference_Full_removal_delta_kW'] = raw['action_kW'][i,k]-raw['counterfactual_no_hard_thermal_action_kW'][i,k]
        for a,r in [('Full',f),('IR',ir)]:
            for col in ['Tj_est_C','Ts_est_C','Tj_min_C','short_min_C','Tj_first_C','short_first_C',
                        'Tj_argmin','short_argmin','Tj_active','short_active']:
                m[f'{a}_{col}']=r[col]
            m[f'{a}_active'] = r.min_C<=activity
        for hard,label in [(1,'on'),(0,'off')]:
            base = {a:idx.loc[cell,hard,a,'highs','free'] for a in ['Full','IR']}
            delta = base['IR'].action_kW-base['Full'].action_kW
            m[f'{label}_IR_minus_Full_kW'] = delta
            m[f'{label}_changed'] = abs(delta)>change
            for a,b in [('Full','IR'),('IR','Full')]:
                m[f'{label}_{a}_kW'] = base[a].action_kW
                direction = dict(cell=cell,hard=hard,receiver=a,donor=b,original_changed=m['original_changed'],
                                 receiver_kW=base[a].action_kW,donor_kW=base[b].action_kW)
                decisions=[]
                for method in ['highs','highs-ds','highs-ipm']:
                    free,fixed = [idx.loc[cell,hard,a,method,z] for z in ['free','fixed']]
                    assert fixed.fixed_input_kW==base[b].action_kW
                    lo=hi=np.nan
                    status='unresolved'
                    if free.status=='optimal' and fixed.code==2:
                        status='infeasible'
                    if free.status==fixed.status=='optimal':
                        lo=fixed.D_USD-free.U_USD
                        hi=fixed.U_USD-free.D_USD
                        status=classify(lo,hi)
                    row=dict(direction,method=method,free_status=free.status,fixed_status=fixed.status,
                             fixed_code=fixed.code,free_D=free.D_USD,free_U=free.U_USD,fixed_D=fixed.D_USD,
                             fixed_U=fixed.U_USD,lower_USD=lo,upper_USD=hi,classification=status)
                    decisions.append(row)
                    methods.append(row)
                ds,ipm=decisions[1:]
                final = ds['classification'] if ds['classification']==ipm['classification'] else 'unresolved'
                limits=[ds['lower_USD'],ipm['lower_USD'],ds['upper_USD'],ipm['upper_USD']]
                low,high=(np.nan,np.nan) if not np.isfinite(limits).all() else (max(0,min(limits)),max(0,max(limits)))
                pairs.append(dict(direction,lower_USD=low,upper_USD=high,classification=final,
                                  base_class=decisions[0]['classification'],ds_class=ds['classification'],
                                  ipm_class=ipm['classification']))
                m[f'{label}_{a}_receives_{b}']=final
                m[f'{label}_{a}_lower_USD']=low
                m[f'{label}_{a}_upper_USD']=high
        moments.append(m)
    z,tests,pairs = map(pd.DataFrame,[moments,methods,pairs])
    z.to_csv(out/'moments.csv',index=False)
    z[z.original_changed].to_csv(out/'selected22.csv',index=False)
    pairs.to_csv(out/'directions.csv',index=False)
    tests.to_csv(out/'methods.csv',index=False)
    checks = {
        'on_IR_minus_Full_kW':'IR_mean_minus_full_action_kW',
        'IR_margin_delta_C':'IR_mean_minus_full_planned_margin_C',
        'IR_Tj_delta_C':'IR_mean_minus_full_Tj_estimate_C',
        'IR_Ts_delta_C':'IR_mean_minus_full_Ts_estimate_C',
        'MC_state_error_C':'mean_contrast_minus_full_state_max_abs_C',
        'MC_action_delta_kW':'mean_contrast_minus_full_action_kW',
        'MC_margin_delta_C':'mean_contrast_minus_full_planned_margin_C'}
    errors = {a:float((z[a]-src[b]).abs().max()) for a,b in checks.items()}
    for a,b in [('Full_Tj_min_C','planned_Tj_margin_min_C'),('Full_short_min_C','planned_surface_margin_min_C'),
                ('on_Full_kW','action_kW'),('off_Full_kW','counterfactual_no_hard_thermal_action_kW'),
                ('Full_Tj_est_C','Tj_estimate_C'),('Full_Ts_est_C','Ts_estimate_C')]:
        errors[a]=float((z[a]-raw[b][np.arange(108),z.interval]).abs().max())
    assert max(errors.values())<1e-9
    assert (z.original_changed==z.on_changed).all() and z.on_changed.sum()==22
    assert len(t)==len(idx) and len(pairs)==432 and len(tests)==1296
    good=t[t.status=='optimal']
    bad=t[t.status!='optimal']
    assert (good.code==0).all() and good[['U_USD','D_USD']].notna().all().all()
    assert (bad.code==2).all() and (bad.kind=='fixed').all() and (bad.hard==1).all()
    assert (good.U_USD-good.D_USD).min()>-1e-9
    assert (tests.upper_USD-tests.lower_USD).min()>-1e-9 and tests.upper_USD.min()>-1e-9
    assert (pairs.base_class==pairs.ds_class).all() and (pairs.ds_class==pairs.ipm_class).all()
    assert (pairs.loc[pairs.classification=='worse','lower_USD']>gap+1e-9).all()
    assert (pairs.loc[pairs.classification=='near','upper_USD']<gap-1e-9).all()
    assert (good[good.hard==1].min_C>=-1e-7).all()
    tracking=(good.fixed_input_kW-good.action_kW).abs().max()
    assert tracking<1e-9 and good.simultaneous_kW.abs().max()<1e-9 and good.nonanticipativity_kW.abs().max()<1e-9
    residuals={}
    for method,table in good.groupby('method'):
        tol,rf=(1e-7,1e-6) if method=='highs' else (1e-9,1e-8)
        assert table.rainflow_gap_USD.max()<=rf and table.iterations.max()<=160
        for prefix in ['master','evaluation']:
            for name in ['max_dual_stationarity_residual','max_dual_sign_violation','max_primal_violation']:
                assert table[prefix+'_'+name].abs().max()<=tol
            assert table[prefix+'_primal_minus_dual'].abs().max()<1e-9
        residuals[method]=table.filter(regex='residual|primal_minus_dual|violation|^equality|^inequality|^bounds|^simultaneous|^rainflow|^iterations|^nonanticipativity').abs().max().to_dict()
    from builder import problem
    from mpc_audit import solve_mpc
    repeated=[]
    direct=good[['equality','inequality','bounds']].max(axis=1)
    outliers=good[direct>np.where(good.method=='highs',1e-7,1e-9)]
    for row in outliers.itertuples():
        key=z.iloc[row.cell-1]
        s=np.load(inp/'history.npz')['SOC'][row.cell-1,:key.interval+1]
        args=problem(key,key.interval,[row.Tj_est_C,row.Ts_est_C],row.r_est,s)['args']
        cfg=dict(args[-2],health_constraints=bool(row.hard),solver_method=row.method,
                 solver_tolerance=1e-9,rainflow_tolerance=1e-8,presolve=False)
        target=idx.loc[row.cell,row.hard,row.receiver,row.method,'fixed'].fixed_input_kW
        f=solve_mpc(*args[:-2],cfg,args[-1])
        x=solve_mpc(*args[:-2],dict(cfg,fixed_first_power_kW=target),args[-1])
        assert f['status']==x['status']=='optimal' and abs(x['power']-target)<1e-9
        lo=x['lp_diagnostics']['dual_objective']-f['objective_upper']
        hi=x['objective_upper']-f['lp_diagnostics']['dual_objective']
        residual=max(max(r['constraint_residuals'].values()) for r in [f,x])
        assert residual<1e-9 and classify(lo,hi)==pairs.set_index(['cell','hard','receiver']).loc[row.cell,row.hard,row.receiver].classification
        repeated.append(dict(cell=row.cell,hard=row.hard,receiver=row.receiver,method=row.method,
                             donor_kW=target,original_max_residual=direct.loc[row.Index],new_max_residual=residual,
                             lower_USD=lo,upper_USD=hi,classification=classify(lo,hi)))
    pd.DataFrame(repeated).to_csv(out/'presolve_check.csv',index=False)
    from plant import thermal_discretization
    evidence=[]
    for row in pairs[pairs.classification=='infeasible'].itertuples():
        key=z.iloc[row.cell-1]
        r=idx.loc[row.cell,1,row.receiver,'highs','free']
        amb=raw['ambient_C'][row.cell-1,key.interval]
        a=abs(row.donor_kW)
        q=0.2+0.009*a+0.00018*(1+r.r_est**2)*max((2*i+25)*a-i*(i+25) for i in [0,25,50,75])
        M,N=thermal_discretization(cooling=key.cooling,dt=900.)
        lower=(M@[r.Tj_est_C,r.Ts_est_C]+N@[q,amb])[0]
        assert N[0,0]>0 and lower>107+1e-5
        evidence.append(dict(cell=row.cell,receiver=row.receiver,fixed_kW=row.donor_kW,
                             minimum_q_kW=q,ambient_C=amb,Tj_first_lower_C=lower,
                             excess_over_107_C=lower-107))
    pd.DataFrame(evidence).to_csv(out/'infeasible.csv',index=False)
    assert len(bad)==3*len(evidence)
    summary=[]
    for tag,sub in [('all',z),('original22',z[z.original_changed])]:
        for hard,label in [(1,'on'),(0,'off')]:
            for a in ['Full','IR']:
                grp=pairs[(pairs.hard==hard)&(pairs.receiver==a)&pairs.cell.isin(sub.cell)]
                counts=grp.classification.value_counts()
                worse=grp[grp.classification=='worse'].lower_USD
                summary.append(dict(subset=tag,hard=hard,receiver=a,n=len(grp),
                                    changed=int(sub[label+'_changed'].sum()),
                                    **{c:counts.get(c,0) for c in ['worse','near','infeasible','unresolved']},
                                    worse_lower_min_USD=worse.min(),worse_lower_median_USD=worse.median(),
                                    worse_lower_max_USD=worse.max()))
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    dist={}
    for tag in ['lower_USD','upper_USD']:
        pivot=tests.pivot(index=['cell','hard','receiver'],columns='method',values=tag)
        dist[tag]=float((pivot['highs-ds']-pivot['highs-ipm']).abs().max())
    selected=z[z.original_changed]
    fields=['Full_active','on_Full_receives_IR','on_IR_receives_Full','off_Full_receives_IR','off_IR_receives_Full']
    selected.groupby(fields).size().rename('count').reset_index().to_csv(out/'transition22.csv',index=False)
    qa=dict(status='PASS',python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
            replay_max_absolute_errors=errors,solves=len(t),optimal=len(good),solver_code_2=len(bad),
            unique_infeasible_directions=len(evidence),max_fixed_power_error_kW=float(tracking),
            direct_residual_recheck_solves=2*len(repeated),diagnostics_max_abs=residuals,DS_vs_IPM_max_abs=dist,
            all_three_classifications_agree=True,directions=len(pairs),
            min_raw_upper_USD=float(tests.upper_USD.min()),min_raw_width_USD=float((tests.upper_USD-tests.lower_USD).min()),
            classifications_unchanged_with_1e_minus_9_USD_buffer=True,
            original22_tied_minima=int((selected.minimum_ties>1).sum()),
            all_tied_minima=int((z.minimum_ties>1).sum()),
            mean_contrast_max_abs=z.filter(regex='^MC_').abs().max().to_dict())
    (out/'QA.json').write_text(json.dumps(qa,indent=2,allow_nan=False),encoding='utf8')
    print('PASS')


if __name__=='__main__':
    audit()
