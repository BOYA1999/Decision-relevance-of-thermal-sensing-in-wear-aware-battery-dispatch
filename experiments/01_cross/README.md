# Cross-fixing the first action on a shared dispatch history

Use Python 3.12.0 with NumPy 1.26.4, SciPy 1.17.1, pandas 2.3.3 and threadpoolctl 3.6.0. From this directory run

```sh
python -B run.py
```

The script uses two processes and limits BLAS to one thread per process. It writes the tables to `results/` and runs the audit. To rebuild summaries from the archived solves, use `python -B audit.py`. That audit also repeats any comparisons with a direct constraint residual above the requested tolerance, with presolve disabled. All inputs needed for both commands are local.

## Design

The 108 cells combine four dates, three load multipliers, three ambient shifts and three cooling multipliers at seed 41. Each index is the first occurrence of the smallest logged Full spatial planning margin that day. There were 78 ties among 108 cells and 15 among the original 22 with an absolute first-action difference above 0.0001 kW. These are selected opportunities, so their frequencies do not estimate event rates.

Full spatial (Full), IR mean (IR) and mean plus contrast (MC) observers each process the entire shared history through the selected interval, with the same plant trajectory, previous executed powers, ambient conditions, loss multipliers and noise draws. They may have different posterior states. The optimization uses the same executed SOC prefix and forecasts. The three original interfaces are replayed with hard bounds enabled. For Full and IR, we also remove both 107 °C bounds while retaining the 0.02 USD/(K h) penalty above 80 °C. Within each setting each receiver first chooses a free action. It then fixes net discharge minus charge to the other interface's free action and reoptimizes the remaining decisions. The no-bound condition supplies its own donor actions.

## Numerical decisions

The original SciPy HiGHS runs use 1e-7 feasibility and 1e-6 USD rainflow tolerances. Dual simplex and interior point re-evaluate both the free and fixed problems at 1e-9 and 1e-8 USD respectively, keeping each original donor action fixed. All runs allow 160 cuts. D is the reconstructed dual objective of the last cutting-plane LP. U evaluates the returned plan with explicit battery rainflow cost. Both include the throughput regularizer.

For each recipient, D(fixed) − U(free) above 1e-6 USD indicates a worse action. U(fixed) − D(free) at most 1e-6 USD indicates numerical near-equivalence. Solver status 2 indicates infeasibility. A threshold-straddling comparison, solver failure of another kind or disagreement between tight methods is unresolved. Raw floating-point differences are in `methods.csv`. Occasional endpoint reversals of at most 2.26e-12 USD are retained there. Summary endpoints span both tight methods and respect nonnegative loss. The classifications are solver-conditional, with no exact interval guarantee. These gaps concern one planning problem. They cannot be added to the daily ledger.

## Files

- `moments.csv` lists all 108 cases. `selected22.csv` restricts the same columns to the original changes. Intervals are zero-based. In the active sets and minima, each “scenario/step” uses one-based indices. The Tj test uses end-of-step junction temperature. The short test uses the step-start surface temperature plus six times the predicted loss. A margin at most 1e-5 °C counts as active when bounds are enabled. Off-setting margins in `solves.csv` are diagnostic only.
- `solves.csv` contains 2,700 local solves. `methods.csv` contains 1,296 paired comparisons. `directions.csv` contains 432 decisions. `summary.csv` and `transition22.csv` give counts. `infeasible.csv`, `presolve_check.csv` and `QA.json` contain the independent first-step check, additional numerical checks and replay errors.
- `inputs/` contains the original replay table, Full histories, fitted configuration, electrical profiles and source hashes. The optional `pack_inputs.py` takes the original reconstruction directory as its argument to regenerate these inputs. The ordinary replay needs no external archive. The electrical data derive from [Open Power System Data household data, 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), originally from CoSSMic, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [bundled MIT notice](inputs/OPSD_Household_Data_MIT.txt) covers the upstream processing software. Rainflow 3.2.0 and its MIT license are in `vendor/`.
- `builder.py` uses the original forecast and problem assembly with compact inputs. The original numerical audit solver has one additional option for the presolve check. The observer, plant and rainflow routines are unchanged.
