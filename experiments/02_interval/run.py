import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from plant import set_junction_capacity, PARAMETERS, thermal_discretization, simulate_interval
from observer_followup import ThermalObserver
from mpc_interval import solve_mpc

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_text())
T = 55
MODES = ("full","full_mean")
set_junction_capacity(100.)
HOURS = np.arange(96)/4
DAY = pd.Timestamp(C["date"]).dayofyear
RIPPLE = .25 + .45*(.5 + .5*np.sin(2*np.pi*HOURS/6 + DAY/20))
BUY = np.where(HOURS < 6, .12, np.where((HOURS >= 17) & (HOURS < 21), .32, .20))
DR = (HOURS >= 17) & (HOURS < 18.5)


def net(which):
    source = C[which]
    return np.repeat(np.array(source["load_kWh"])*C["load_scale"]*1.25
                     - np.array(source["PV_kWh"])*C["pv_scale"], 4)


def history(seed, dt, ambient):
    archived = C[str(seed)]
    p = np.asarray(archived["power"])
    PARAMETERS["interval_seconds"] = dt
    state = np.array([ambient[0]+5.2, ambient[0]+4])
    observers = [ThermalObserver(m, state, process_scale=dt/900, model_cooling=2.) for m in MODES]
    rng = [np.random.default_rng(seed) for _ in MODES]
    extra = [np.random.default_rng([seed, 150]) for _ in MODES]
    peak, peak_short, top, energy, soc = state[0], -np.inf, state[0], 100., [.5]
    last = (0.,ambient[0],.4)
    for k in range(T):
        event = simulate_interval(state, p[k], ambient[k], RIPPLE[k], cooling=2., protection=True)
        assert not event["tripped"]
        peak = max(peak,event["peak_Tj"])
        peak_short = max(peak_short,state[1]+6*(.2+.009*abs(p[k])+.00018*p[k]**2*(1+RIPPLE[k]**2)))
        for second in range(0,900,150):
            noise = rng if second == 0 else extra
            if second % dt:
                for g in noise:
                    g.normal(size=18)
                continue
            x = np.array([event["Tj"][second],event["Ts"][second]])
            for obs,g in zip(observers,noise):
                obs.update(x,*last,g)
            last = p[k], ambient[k], RIPPLE[k]
            energy += (max(-p[k],0)*.98-max(p[k],0)/.98)*dt/3600
            soc.append(energy/200)
        state = event["state"]
        top = max(top,state[0])
        assert abs(soc[-1]-archived["soc"][k])<1e-10
    updates = [obs.update(state,*last,g) for obs,g in zip(observers,rng)]
    assert updates[0][1] == updates[1][1]
    assert min(soc) >= .1 - 1e-9 and max(soc) <= .9 + 1e-9
    return state, updates, soc, peak, peak_short, top


def plan_inputs(dt,ambient):
    n = 900//dt
    idx = np.repeat(np.arange(T,T+16),n)
    current, old = net("current")[T], net("persistence")
    corrected = old[idx] + (current - old[T])*np.exp(-np.arange(len(idx))*dt/7200)
    scenarios = corrected + np.repeat(C["centers"],n,axis=1)
    scenarios[:,0] = current
    caps = np.where(DR[idx],.6*np.maximum(corrected+.2,0),1e4)
    pars = dict(C["mpc"],rho=C["rho"],scenario_weights=C["weights"],rainflow_tolerance=1e-6,
                max_cuts=160,controller_cooling=2.,grid_limit=caps,seconds=dt,throughput_regularizer=1e-7*dt/900)
    return (scenarios,ambient[idx],BUY[idx],np.full(len(idx),.04)),pars


def metrics(result):
    info = dict(status=result["status"],solver_status=result["solver_status"],cuts=result["iterations"])
    if result["plan"] is None:
        return info
    p = result["plan"]
    dual = result["lp_diagnostics"]
    sj = 107-p["Tj"][:,1:]
    ss = 107-p["Ts"][:,:-1]-6*p["q"]
    return dict(info,power_kW=result["power"],D_USD=dual["dual_objective"],U_USD=result["objective_upper"],
                tj_first_K=sj[:,0].min(),surface_first_K=ss[:,0].min(),tj_min_K=sj.min(),surface_min_K=ss.min(),
                tj_step=np.unravel_index(sj.argmin(),sj.shape)[1]+1,
                surface_step=np.unravel_index(ss.argmin(),ss.shape)[1]+1,
                rainflow_gap_USD=result["rainflow_gap"],primal=dual["max_primal_violation"],
                dual_stationarity=dual["max_dual_stationarity_residual"],dual_sign=dual["max_dual_sign_violation"],
                primal_dual_USD=abs(dual["primal_minus_dual"]),complementarity=dual["max_complementarity_residual"],
                simultaneous_kW=result["simultaneous_charge_discharge_kW"],nonanticipativity=result["nonanticipativity_error"],
                terminal_kWh=np.max(abs(p["energy"][:,-1]-100)),regularizer_USD=result["regularization_value"])


def evaluate(job):
    threadpool_limits(1)
    dt,shift,seed = job
    ambient = 22+8*np.sin(2*np.pi*(DAY-80)/365)+4*np.sin(2*np.pi*(HOURS-9)/24)+10+shift
    state,updates,soc,peak,peak_short,top = history(seed,dt,ambient)
    inputs,pars = plan_inputs(dt,ambient)
    f,_ = thermal_discretization(2.,dt)
    fast,slow = sorted(-dt/np.log(np.linalg.eigvals(f)))
    base = dict(dt_s=dt,shift_K=shift,seed=seed,horizon_steps=14400//dt,fast_s=fast,slow_s=slow,
                retention=np.exp(-dt/fast),Fjj=f[0,0],ambient_C=ambient[T],net_kW=inputs[0][0,0],
                true_Tj_C=state[0],true_Ts_C=state[1],prefix_peak_Tj_C=peak,prefix_peak_short_C=peak_short,
                prefix_boundary_peak_Tj_C=top,SOC=soc[-1],rhat=updates[0][1])
    rows = []
    for hard in (True,False):
        def run(i,**kw):
            cfg = dict(pars,health_constraints=hard,**kw)
            ans = solve_mpc(*inputs,soc[-1]*200,*updates[i],soc,cfg,np.asarray(C["distance"]))
            return metrics(ans)
        free = [run(i) for i in range(2)]
        for i in range(2):
            r = free[i]
            row = dict(base,hard=hard,mode=MODES[i],estimate_Tj_C=updates[i][0][0],estimate_Ts_C=updates[i][0][1],**r)
            if all(v["status"]=="optimal" for v in free):
                other = free[1-i]["power_kW"]
                row.update(delta_kW=r["power_kW"]-other,target_kW=other,
                           active=hard and min(r["tj_min_K"],r["surface_min_K"])<=1e-5)
                fixed = run(i,fixed_first_power_kW=other)
                row.update({"fixed_"+k:v for k,v in fixed.items()})
                if fixed["solver_status"]==2:
                    row["decision"]="infeasible"
                elif fixed["status"]=="optimal":
                    lo,hi=fixed["D_USD"]-r["U_USD"],fixed["U_USD"]-r["D_USD"]
                    row.update(lower_USD=lo,upper_USD=hi,
                               decision="worse" if lo>1e-6 else "within" if hi<=1e-6 else "unresolved")
            rows.append(row)
    return rows


if __name__=="__main__":
    jobs = list(product((900,300,150),range(20,31),(41,73)))
    records = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for n,batch in enumerate(pool.map(evaluate,jobs),1):
            records.extend(batch)
            print(n,*jobs[n-1],*(r.get("decision",r["status"]) for r in batch),flush=True)
    pd.DataFrame(records).to_csv(HERE/"decisions.csv",index=False)
