# Junction estimates and predictions under cooling mismatch

The [summary](results/observer_mismatch_control_metrics_summary.csv) gives the four RMSE columns in Table 3 and the scalar reference in Fig. 2. Each [trajectory score](results/observer_mismatch_control_metrics_by_seed.csv) comes from [simulated states and estimates](results/observer_independent_eval_perstep.csv) recorded at 900 s intervals. The imposed power profiles test the observers independently of dispatch.

## Reproduce from the model

Use a complete checkout. Install the [experiment dependencies](../requirements.txt) in a Python 3.12 environment. From this directory run

```text
python -B run.py
```

The script combines the fitting and evaluation routines from `calibrate_observers.py` with the loss envelope and prediction scoring from `run_closure.py`. It reuses the archived [plant](../03_weight/model/plant.py), [observer](../03_weight/model/experiments/mandatory_20260918/observer_followup.py) and [design](../03_weight/model/experiments/mandatory_20260918/contract.json) in the sibling model directory. The two excitation profiles and all random seeds are specified locally. No previously fitted parameters or simulated observations enter the new calculations.

Generated files go to `generated/`. The script then compares them with the unchanged files in `results/`. The absolute tolerance for numerical entries in the grid, selected parameters, interval records and scores is 10⁻⁸. The separate [mean-plus-contrast check](results/mean_contrast_equivalence.json) requires covariance and state errors below 10⁻¹⁰. Keep Python assertions enabled. Floating-point differences can vary across numerical libraries.

## Read the results

| Mode in the CSV files | Observation |
| --- | --- |
| `scalar` | One surface temperature measurement |
| `full_mean` | IR mean |
| `mean_contrast` | Mean plus one centered contrast |
| `full` | All 16 pixels |

The three image modes use the same electrical summary. The [grid](results/observer_calibration_grid.csv) uses 25 process and measurement covariance scale pairs per mode. Each pair is scored on 768 fitting samples across cooling multipliers 1.0 and 1.4, image biases 0 and −2 °C, and seeds 131 and 197. The [chosen scales](results/observer_calibration_choices.json) minimize pooled junction RMSE. The fixed setting uses unit scales.

Evaluation uses a different excitation, cooling multipliers 1.2 and 1.8, both biases and seeds 41, 73 and 109. The observer always assumes nominal cooling. These settings differ from the [earlier benchmark](../../results/observer_benchmark_manifest.json), which used 1.0 and 1.2. Each mode and setting has 12 trajectories. The simulation records 96 interval-start states per trajectory, giving 9,216 rows across four modes and two settings.

The scoring routine reads the ten-decimal interval records. It uses all 96 states for junction and surface RMSE and 95 transitions for the one-step junction and short-time margin RMSE. The ripple estimate comes from the last completed interval. The reference margin uses the current simulated ripple. Both margins use the same piecewise linear loss envelope. The summary averages 12 trajectory-specific RMSEs per mode and setting. For example, at fixed covariance the current junction RMSE fell from 7.3013 to 4.5517 °C when the estimator used all pixels in place of the mean. The one-step RMSE rose from 8.3221 to 8.5224 °C.
