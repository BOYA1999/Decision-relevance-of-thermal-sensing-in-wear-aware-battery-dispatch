from run import HERE, np, pd, C, T, HOURS, DAY, RIPPLE, product
from plant import simulate_interval, power_loss
from scipy.linalg import expm

d = pd.read_csv(HERE/"first_step_check.csv",float_precision="round_trip")
d = d[d.hard]
A = np.array([[-1/600,1/600],[1/360,-(1/6+1/40)/60]])
decomposition,history = [],[]
for (dt,shift,seed),g in d.groupby(["dt_s","shift_K","seed"]):
    f = expm(A*dt)
    full,mean = g.set_index("mode").loc[["full","full_mean"]].to_dict("records")
    dj = f[0,0]*(full["estimate_Tj_C"]-mean["estimate_Tj_C"])
    ds = f[0,1]*(full["estimate_Ts_C"]-mean["estimate_Ts_C"])
    margin = mean["tj_first_K"]-full["opposite_tj_max_margin_K"]
    assert abs(margin-dj-ds)<1e-8
    decomposition.append(dict(design=full["design"],dt_s=dt,shift_K=shift,seed=seed,Fjj=f[0,0],Fjs=f[0,1],
        Tj_term_K=dj,Ts_term_K=ds,endpoint_Full_minus_IR_K=dj+ds,margin_Full_minus_IR_K=-dj-ds,
        at_IR_power_full_margin_K=full["opposite_tj_max_margin_K"],IR_margin_K=mean["tj_first_K"]))
for seed,shift in product((41,73),range(20,33)):
    ta = 22+8*np.sin(2*np.pi*(DAY-80)/365)+4*np.sin(2*np.pi*(HOURS-9)/24)+10+shift
    x = np.array([ta[0]+5.2,ta[0]+4])
    peak = x[0]
    checks={dt:-np.inf for dt in [900,450,300,150]}
    for i,p in enumerate(C[str(seed)]["power"]):
        ev = simulate_interval(x,p,ta[i],RIPPLE[i],cooling=2.,protection=True)
        assert not ev["tripped"]
        peak = max(peak,ev["peak_Tj"])
        for dt in checks:
            checks[dt] = max(checks[dt],np.max(ev["Ts"][:-1:dt])+6*power_loss(p,RIPPLE[i]))
        x = ev["state"]
    assert (peak<107)==(shift<=31)
    history.append(dict(seed=seed,shift_K=shift,used_for_MPC=shift<=31,prefix_peak_Tj_C=peak,trip=False,
                        **{f"prefix_max_Ts_plus_6q_{dt}s_C":v for dt,v in checks.items()}))
pd.DataFrame(decomposition).to_csv(HERE/"decomposition.csv",index=False)
pd.DataFrame(history).to_csv(HERE/"prefix_check.csv",index=False)
print(pd.DataFrame(history).query("shift_K>=29").to_string(index=False))
print(pd.DataFrame(decomposition).query("shift_K==31").to_string(index=False))
