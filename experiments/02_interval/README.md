# When does spatial thermal information change local battery dispatch?

## Result

The original 66 paired decisions showed 16 changes in the first power command. Both controllers had an active thermal limit in all 16. At shorter intervals, the surface-plus-loss limit bound first. A subsequent boundary check also found direct junction-limit activation at a 450 s interval. No first-action difference remained in any grid when both hard limits were removed and the soft temperature penalty was retained.

The test uses imposed histories at one deliberately selected time. It shows how a control decision can depend on observation information in the synthetic model. It provides no estimate of daily savings, prevalence, safety or achievable hardware performance.

| Analysis | Update (s) | Steps in 4 h | Fast-mode retention | Junction self-transfer | Pairs with changed actions | Binding first-step limit in changed pairs |
|---|---:|---:|---:|---:|---:|---|
| Primary | 900 | 16 | 0.01437 | 0.58920 | 8/22 | Junction at +27 to +30 K |
| Primary | 300 | 48 | 0.24314 | 0.71933 | 4/22 | Surface plus loss at +29 and +30 K |
| Primary | 150 | 96 | 0.49309 | 0.81676 | 4/22 | Surface plus loss at +29 and +30 K |
| Post hoc intermediate interval | 450 | 32 | 0.11989 | 0.66437 | 4/22 | Surface plus loss at +29 and +30 K |
| Post hoc +31 K boundary | 900 and 450 | 16 and 32 | See above | See above | 4/4 | Junction for both modes in both seeds |
| Post hoc +31 K boundary | 300 | 48 | 0.24314 | 0.71933 | 2/2 | Full junction, IR mean surface plus loss |
| Post hoc +31 K boundary | 150 | 96 | 0.49309 | 0.81676 | 2/2 | Seed 41 both surface plus loss. Seed 73 Full junction, IR mean surface plus loss |

These are designed contrasts, not independent samples. In each changed pair the opposite power was infeasible in one receiving problem and increased the other receiving objective by more than 1e-6 USD. For the primary 900 s pairs the infeasible transfer was from IR mean into Full spatial. For the primary 300 and 150 s pairs it was from Full spatial into IR mean. The primary feasible increases ranged from 0.000241 to 0.021412 USD per planning problem. These directions do not rank the two controllers by realized cost.

### Example transitions, seed 41

Columns give Full spatial followed by IR mean. Margins refer to the first step. A negative power denotes charging.

| Interval / additional shift | Estimated junction (°C) | Estimated surface (°C) | Junction margin (K) | Surface-plus-loss margin (K) | First action (kW) |
|---|---|---|---|---|---|
| 300 s / +28 K | 103.8495 / 103.4757 | 96.9012 / 96.9419 | 1.6718 / 1.9301 | 0.3070 / 0.2663 | −62.5434 / −62.5434 |
| 300 s / +29 K | 104.8495 / 104.4757 | 97.9012 / 97.9419 | 0.9597 / 1.2349 | 0 / 0 | −59.3085 / −59.1185 |
| 450 s / +30 K, post hoc | 105.6258 / 105.4658 | 98.9179 / 98.9440 | 0.0712 / 0.1851 | 0 / 0 | −54.5625 / −54.4410 |
| 450 s / +31 K, post hoc | 106.6258 / 106.4658 | 99.9179 / 99.9440 | 0 / 0 | 0.5801 / 0.3864 | −45.9857 / −47.1026 |

For the final row, holding IR mean power fixed changes the predicted endpoint junction temperature by +0.106320 K from the initial junction estimate and −0.007758 K from the initial surface estimate. The resulting Full spatial margin of −0.098562 K rules out the IR mean command. Fixing Full spatial power in the IR mean problem instead increases its objective by 0.010028 USD. Seed 73 gives −0.056314 K and 0.005758 USD for the corresponding comparisons. The additional +31 K raises local ambient temperature to 68.294°C. This boundary was explored after seeing the first two grids.

## Protocol and scope

The original design is in `design.md`. The contingency extension was unnecessary because the 300 and 150 s runs showed active limits. After examining the limiting components we tested a separate intermediate interval (`bridge_design.md`), then a final stress boundary (`boundary_design.md`). The latter was the last integer shift at which both imposed histories had a maximum sampled true junction temperature below 107°C. At +31 K the two maxima were 106.624692 and 106.617913°C. At +32 K they would be 107.624692 and 107.617913°C. No MPC solves were run at +32 K.

We use 13:45 UTC on 1 April 2017 with demand response, the +10 K heatwave, load factor 1.25 and surface-to-ambient resistance 40 K/kW. Added shifts are measured from the heatwave case. The synthetic junction capacitance is 100 kJ/K. At this resistance the fast and slow time constants are 212.144 and 6787.856 s. The 200 s value in the baseline sensitivity table applies to 20 K/kW. Fast-mode retention is exp(−Δt/τfast). The junction self-transfer coefficient Fjj is the corresponding matrix entry of exp(AΔt), which also includes slow-mode contributions.

For each seed we imposed the archived +20 K Full spatial powers up to 13:45. We propagated the true two-state model on a one-second grid and reran each observer at its assigned update interval. The same 18 Gaussian draws are used at each matched timestamp. The original seed stream supplies the 900 s grid, and a second stream initialized with [seed, 150] supplies intermediate draws on the 150 s grid. The per-observation noise standard deviations are unchanged. The observer process covariance is the original identity times Δt/900, a duration-scaling assumption. Shorter intervals change observation frequency, planning resolution and the action hold together.

The midnight state follows the original ambient plus 5.2 and 4 K convention. Every imposed history respects the energy bounds and avoids the simulated 115°C trip. A separate check of true surface temperature plus six times actual instantaneous loss at finer substeps can exceed 107°C for imposed commands. At +31 K the maxima for 450, 300 and 150 s are 107.545, 108.295 and 109.029°C. These quantities differ from true junction temperature and from the controller's estimated limits. The imposed history need not be generated by a feasible closed-loop short-interval controller. `prefix_check.csv` includes this diagnostic at each interval. The legacy prefix columns in the decision files refer to the 900 s imposed block boundaries, except for the one-second sampled junction peak.

We held the original electrical profiles, scenario centers, synthetic weather, ripple and tariff constant within each 900 s block. The forecast correction decays with a physical two-hour time constant. All scenarios share the first net-load value. Scenario distances, robust weights, battery wear function and hard 50% terminal SOC are unchanged. The observer and planner both use exact thermal discretization. Energy, response and temperature charges use Δt in hours. The per-kW throughput coefficient is 1e-7 × Δt/900. The soft preference above 80°C is 0.02 USD/(K h) in both hard-limit conditions.

## Files and numerical checks

- `decisions.csv`, `bridge.csv` and `boundary.csv` keep all 66, 22 and 8 pairs separately. Each pair has four rows for the two receivers and two hard-limit settings. Each row holds the free solve and one solve fixing the other mode's free net power under the same hard-limit setting. The 96 pairs therefore comprise 768 optimizations.
- `full` means Full spatial and `full_mean` means IR mean. The signed delta is receiver minus opposite power. A change exceeds 1e-4 kW in absolute value. The activation threshold is 1e-5 K. The two margins are 107 minus the predicted endpoint junction temperature and 107 minus the predicted surface-plus-loss target. A minimum spans all scenarios and steps. The step index starts at one.
- `D_USD` is the reconstructed floating-point dual objective. `U_USD` is the feasible-plan estimate. The lower gap is D_fixed − U_free, and the upper gap is U_fixed − D_free. A lower gap greater than 1e-6 USD indicates worsening. An upper gap at most 1e-6 USD indicates agreement to tolerance. Tiny negative gaps or reversed bounds at roundoff scale are retained. No outward-rounded arithmetic was used. Infeasible fixed solves have SciPy status 2 and blank objective fields.
- `first_step_check.csv` independently checks each proposed transfer using the four linear loss segments at the absolute net command. This is the smallest loss permitted by the epigraph. Both thermal predictors are increasing in loss, so a negative margin here precludes a feasible first step. All 28 infeasible transfers are explained by this calculation. The remaining 356 fixed solves and all 384 free solves were optimal.
- `decomposition.csv` separates Fjj ΔTj and Fjs ΔTs in the predicted endpoint difference, Full spatial minus IR mean at the same IR mean action. `qa.json` reports solver checks and the baseline replay errors ordered by true junction, true surface, estimated junction, estimated surface, power and minimum planned margin.

## Reproduction

Use Python 3.12.0 with the local dependencies in `requirements.txt`. Run these commands from this directory. No external data, network connection or archive is needed. Runs use two worker processes and one BLAS thread per process.

```text
python -B run.py
python -B bridge.py
python -B boundary.py
python -B verify.py
python -B mechanism.py
```

An optional `python -B repeat.py` compares all repeated solve tables exactly to the saved tables in the same environment. Different solver versions or platforms can change numerical details.

`inputs.json` contains the electrical inputs for 31 March and 1 April, the four-hour scenario subset, two power and SOC histories and baseline targets. Its source hashes identify the original files in the reconstruction and the 2026-09-20 evidence archive. The local solver adapts `numerical_audit/mpc_audit.py` only for duration-dependent terms. The plant and observer are from the archived robustness study. The rainflow gradient and bundled cycle counter are from the reconstruction. The cycle counter's MIT notice is retained in `vendor/LICENSE.txt`.

Electrical inputs were derived from [Open Power System Data, Household Data, 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), primary data CoSSMic, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original counters were differenced into hourly load and PV series, subset to two dates and rescaled for this hypothetical installation.
