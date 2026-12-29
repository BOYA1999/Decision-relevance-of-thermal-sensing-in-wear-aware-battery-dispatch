# Thermal information and dispatch decisions

These experiments compare a controller using all 16 simulated pixels (Full spatial) with one using the image mean (IR mean). Both receive the same electrical summary. The scripts use `full` and `full_mean` for these observation modes. The temperature and wear values are simulated.

## Inspect the records

| Analysis | Sampling unit and scope | Main files |
| --- | --- | --- |
| [Action substitution](01_cross/README.md) | 108 selected moments, two receiving models and two hard-limit settings. Of the 22 originally changed actions, 17 cost more in both directions, two were infeasible in one direction and three were interchangeable within the numerical tolerance. | [Moments](01_cross/results/moments.csv), [changed pairs](01_cross/results/selected22.csv), [directions](01_cross/results/directions.csv), [audit](01_cross/results/QA.json) |
| [Update interval and stress](02_interval/README.md) | 66 primary comparisons on imposed histories with a four-hour horizon. Actions changed in 16 pairs with hard limits enabled and in none after removal. The 22 intermediate-interval and eight boundary pairs were added after the primary grid. | [Primary grid](02_interval/decisions.csv), [450 s](02_interval/bridge.csv), [additional +31 K](02_interval/boundary.csv), [first-step verification](02_interval/first_step_check.csv) |
| [Temperature penalty](03_weight/README.md) | 288 closed-loop daily simulations including 96 baseline reproductions. Average paired differences across the two seeds within each of 12 dates. All six regime-by-weight medians were zero. | [Costs by date](03_weight/results/date_differences.csv), [summary](03_weight/results/cost_summary.csv), [power scales](03_weight/results/action_scales.csv), [checks](03_weight/results/QA.json) |

The substitution tests measure the cost of enforcing another action in a single planning problem. Those differences cannot be added to infer daily savings. In the closed-loop tables, positive Full spatial minus IR mean cost favors IR mean. A zero median does not establish policy equivalence. The imposed histories are deliberately selected and provide no estimate of how often a constraint would bind in practice.

The [earlier active-region tables](reference_table5/) use comparator minus Full spatial. Reverse the sign and interchange the extremes to express the opposite direction. These 66 selected cells are separate from the interval grid.

## Run from a fresh clone

The recorded environment was 64-bit Python 3.12.0 on Windows. In an activated virtual environment, start in this `experiments/` directory. The repository's baseline environment already includes these dependencies. For a separate environment run

```text
python -m pip install -r requirements.txt
```

The scripts read local inputs. Keep Python assertions enabled. Use a disposable working copy because rerunning a script can replace recorded outputs. Before running anything, the optional command `sha256sum -c SHA256SUMS` checks the distributed files in Git Bash or Linux. The local Git attributes preserve their original bytes across platforms.

### Check existing results

The following commands reclassify saved comparisons, check first-step feasibility and recreate the interval plot. The cross-check can re-solve cases whose direct residual exceeds tolerance. The figure script creates local PNG and PDF files.

```text
cd 01_cross
python -B audit.py
cd ../02_interval
python -B verify.py
python -B mechanism.py
cd ..
python -B Figure6.py
```

The [daily records](03_weight/recorded_runs/) include per-interval actions, solver checks, penalty records and metrics. The [interval history](01_cross/inputs/history.npz) contains 96 intervals per case. The [reference ZIP](03_weight/reference/baseline.zip) contains 96 baseline episodes and is read directly by the analysis script. Leave both inputs in place.

### Regenerate all three analyses

Start in `experiments/` again. Each analysis has its own scripts and local input paths. To rerun a single analysis, enter its directory and execute just that block.

```text
cd 01_cross
python -B run.py
cd ../02_interval
python -B run.py
python -B bridge.py
python -B boundary.py
python -B verify.py
python -B mechanism.py
cd ..
python -B Figure6.py
cd 03_weight
python -B run.py
python -B analyze.py
```

The last two commands regenerate the one-second arrays in `03_weight/runs/` and verify daily cost accounting and terminal service. Allow 250 MB of free space for this step. The simulator refuses to replace an existing episode. Use a new working copy for another complete simulation. `03_weight/analyze.py` needs the regenerated arrays. The [precomputed tables](03_weight/results/) can be read immediately.

Solver versions and platforms can affect near-tied solutions and exact reproduction checks. The archived numbers describe the recorded environment.

## Data and software

The electrical profiles derive from [Open Power System Data, Household Data, version 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), originally from CoSSMic, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [baseline data provenance](../DATA_PROVENANCE.md) and experiment-specific guides for the processing and scaling. The included rainflow implementation retains its MIT license in each vendor directory.
