# Removing hard thermal limits at a fixed estimated state

This replay tests whether the action originally returned under hard thermal limits is costly to retain after both limits are removed. The observation mode, estimated state, past state of charge (SOC), forecasts and remaining decision time stay fixed. Forcing the first action sets net battery power (discharge minus charge) and leaves the rest of the plan free. The predicted temperature penalty above 80 °C remains 0.02 USD/(K h). [Action substitution](../01_cross/) addresses a different question by exchanging the actions of two observers.

## Inspect the records

- [Screening population](inputs/screening_population_31104.csv.gz) contains the archived CSV for 324 simulated days × 96 intervals. An action change means the absolute difference between the original constrained and unconstrained commands exceeds 0.0001 kW. A planned limit is active if its minimum margin is at most 0.00001 °C. Of 31,104 records, 4,312 changed and 1,812 had an active limit. The intersection contains 361 mode-specific records in 198 daily runs at 121 distinct combinations of date, load, ambient shift, cooling and interval. These records are dependent.
- [Replay inputs](inputs/states.csv) give the posterior junction and surface temperatures, estimated electrical loss multiplier and space-separated SOC prefix through the start of the decision interval. Each row matches the screening data by `run_relative_path` and `interval`. The relative path is a historical episode identifier. No original directory or one-second arrays are needed. The modes `full`, `full_mean` and `mean_contrast` use the full spatial image, the image mean and the mean plus one contrast, respectively. The seed is 41. Intervals are indexed from 0 at midnight UTC.
- [Original fixed-action results](results/fixed_action_certificates.csv) preserve the original 361 paired rows, including solver diagnostics and timings. Each pair uses two solves without hard thermal limits, free and then fixed to the logged constrained command. The original gap estimate uses the final fixed master LP objective minus the free plan's evaluated cost. The historical filename and fields containing `certified` refer to a numerical test conditional on the solver. Floating-point residuals and objective differences do not establish rigorous bounds.
- [Dual audit](results/dual_gaps.csv) contains selected columns of the archived numerical audit at the original throughput coefficient of 10⁻⁷ USD/kW. The audit recomputes the constrained action at tighter tolerance before the two solves without hard thermal limits. The column `dual_reconstructed_gap_lower_USD` is the fixed master dual objective reconstructed from HiGHS marginals minus the free plan's evaluated cost. The coefficient sweep, inactive controls and separate two-method boundary check lie outside this replay.

## Run the two checks

Keep the repository layout. Install [the experiment dependencies](../requirements.txt) in a Python 3.12 environment and run from this directory with assertions enabled.

```text
python -B run.py
```

The script screens the full archived population, then rebuilds and solves the selected planning problems. It uses [the original solver](mpc_fixed.py) for the 722 free/fixed solves and [the diagnostic solver](../01_cross/mpc_audit.py) for 1,083 constrained/free/fixed solves on the same 361 records. Both use the [shared forecast builder](../01_cross/builder.py), [configuration](../01_cross/inputs/config.json), [electrical profiles](../01_cross/inputs/profiles.csv) and plant and rainflow code from the adjacent directory. The simulation of the original 324 daily histories is outside this replay.

The original SciPy HiGHS solves use primal and dual feasibility tolerances of 10⁻⁷. The audit uses HiGHS dual simplex at 10⁻⁹. Both retain the 10⁻⁷ throughput coefficient, 10⁻⁶ USD rainflow tolerance and 160-cut cap. In the audit all 361 records again meet both screening conditions. The constrained command changes by more than 0.0001 kW in six cases relative to the original log. The largest absolute difference between the two gap estimates is 5.05 × 10⁻⁷ USD.

Both calculations give the same rounded minimum, median and maximum gap of 3.016 × 10⁻⁶, 0.001558 and 0.246291 USD per plan. Counts strictly above 10⁻⁶, 10⁻⁵, 10⁻⁴ and 10⁻³ USD are 361, 351, 307 and 216. These are local planning comparisons and cannot be summed into a daily saving.

The script writes `generated/replay.csv` and checks the selected actions, margins, objectives and gaps against the archived rows with absolute tolerance 10⁻⁹ in each field's own unit. It leaves the archived inputs and results unchanged. Solver versions and platforms can affect nearly tied solutions. The recorded software environment used 64-bit Python 3.12.0 on Windows with SciPy 1.17.1, NumPy 1.26.4 and pandas 2.3.3.

The electrical inputs derive from [Open Power System Data, Household Data 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), originally from CoSSMic, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [processing and scaling](../../DATA_PROVENANCE.md) and the [rainflow license](../01_cross/vendor/LICENSE.txt).
