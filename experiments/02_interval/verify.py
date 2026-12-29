from run import HERE, C, np, pd, product, json
from scipy.linalg import expm

A = np.array([[-1/600,1/600],[1/360,-(1/6+1/40)/60]])
B = np.diag([1/100,1/2400])
seq = []
summary = {}
for design,source,steps in (("primary","decisions",[900,300,150]),("exploratory","bridge",[450]),("posthoc_boundary","boundary",[900,450,300,150])):
    d = pd.read_csv(HERE/(source+".csv"),float_precision="round_trip")
    key = ["dt_s","shift_K","seed","hard","mode"]
    assert sorted(d[key].itertuples(index=False,name=None)) == sorted(product(steps,[31] if source=="boundary" else range(20,31),(41,73),(True,False),("full","full_mean")))
    assert (d.dt_s*d.horizon_steps == 14400).all() and d.prefix_peak_Tj_C.max()<115
    assert d.groupby(key[:3])[["true_Tj_C","true_Ts_C","SOC","rhat"]].nunique().max().max()==1
    assert d.groupby(key[:3]+["mode"])[["estimate_Tj_C","estimate_Ts_C"]].nunique().max().max()==1
    assert (d.status=="optimal").all() and (d.solver_status==0).all()
    expected = d.groupby(key[:4]).power_kW.transform("sum")-d.power_kW
    assert abs(d.target_kW-expected).max()<1e-10
    assert abs(d.fixed_power_kW-d.target_kW).max()<1e-7
    ok = d.fixed_solver_status==0
    assert (d.loc[ok,"fixed_status"]=="optimal").all() and (d.loc[~ok,"fixed_solver_status"]==2).all()
    assert (d.loc[~ok,"decision"]=="infeasible").all()
    assert ((d.lower_USD>1e-6)==(d.decision=="worse")).all()
    assert ((d.upper_USD<=1e-6)==(d.decision=="within")).all()
    assert (d.lower_USD-d.upper_USD).max()<1e-8 and d.upper_USD.min()>-1e-8
    assert abs(d.lower_USD-(d.fixed_D_USD-d.U_USD)).max()<1e-10
    assert abs(d.upper_USD-(d.fixed_U_USD-d.D_USD)).max()<1e-10
    assert (d.active==(d.hard & (d[["tj_min_K","surface_min_K"]].min(axis=1)<=1e-5))).all()
    residuals = {}
    for field in ("primal","dual_stationarity","dual_sign","complementarity","primal_dual_USD","rainflow_gap_USD","terminal_kWh","nonanticipativity","simultaneous_kW"):
        residuals[field] = float(d[[field,"fixed_"+field]].abs().max().max())
        assert residuals[field]<1e-6
    for dt in steps:
        block = d[d.dt_s==dt].copy()
        M = expm(np.block([[A,B],[np.zeros((2,4))]])*dt)
        assert abs(block.Fjj-M[0,0]).max()<1e-12
        assert abs(block.retention-np.exp(np.linalg.eigvals(A).min()*dt)).max()<1e-12
        for label,field in (("own","power_kW"),("opposite","target_kW")):
            p = abs(block[field])
            q = np.maximum.reduce([.2+(.009+.00018*(1+block.rhat**2)*(2*l+25))*p-.00018*(1+block.rhat**2)*l*(l+25) for l in (0,25,50,75)])
            tj = 107-M[0,0]*block.estimate_Tj_C-M[0,1]*block.estimate_Ts_C-M[0,2]*q-M[0,3]*block.ambient_C
            ss = 107-block.estimate_Ts_C-6*q
            if label=="own":
                assert abs(tj-block.tj_first_K).max()<1e-7 and abs(ss-block.surface_first_K).max()<1e-7
            else:
                assert ((block.hard & ((tj < -1e-7)|(ss < -1e-7)))==(block.decision=="infeasible")).all()
                block["opposite_tj_max_margin_K"] = tj
                block["opposite_surface_max_margin_K"] = ss
        seq.append(block[["dt_s","shift_K","seed","mode","hard","estimate_Tj_C","estimate_Ts_C","tj_first_K","surface_first_K","power_kW","target_kW","opposite_tj_max_margin_K","opposite_surface_max_margin_K","decision","lower_USD","upper_USD"]].assign(design=design))
    summary[design]=dict(pairs=len(d)//4,solves=2*len(d),free_optimal=len(d),fixed_optimal=int(ok.sum()),
                         fixed_infeasible_by_solver_and_first_step=int((~ok).sum()),prefix_peak_Tj_C=d.prefix_peak_Tj_C.max(),
                         max_residuals=residuals,counts={})
    for (dt,hard),group in d.groupby(["dt_s","hard"]):
        a = group[group["mode"]=="full"]
        costs = group[group.decision=="worse"].lower_USD
        summary[design]["counts"][str((int(dt),bool(hard)))]=dict(pairs=len(a),both_active=int(group.groupby(["shift_K","seed"]).active.all().sum()),
            changed_pairs=int((a.delta_kW.abs()>1e-4).sum()),decisions=group.decision.value_counts().to_dict(),max_abs_delta_kW=a.delta_kW.abs().max(),
            nonzero_gap_range_USD=[costs.min(),costs.max()] if len(costs) else [])
    if design=="primary":
        errors=[]
        for seed in (41,73):
            r=d[(d.dt_s==900)&(d.shift_K==20)&(d.seed==seed)&d.hard&(d["mode"]=="full")].iloc[0]
            x=C[str(seed)]["target"]
            errors.append(np.abs(np.array([r.true_Tj_C,r.true_Ts_C,r.estimate_Tj_C,r.estimate_Ts_C,r.power_kW,min(r.tj_min_K,r.surface_min_K)])-
                [x[k] for k in ["Tj_start_C","Ts_start_C","Tj_estimate_C","Ts_estimate_C","action_kW","planned_thermal_margin_min_C"]]))
        assert np.max(errors)<1e-7
        summary[design]["baseline_max_abs_error_by_field"]=np.max(errors,axis=0).tolist()
t = pd.concat(seq)
t.to_csv(HERE/"first_step_check.csv",index=False)
summary["status"]="PASS"
(HERE/"qa.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))


