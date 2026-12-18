# Equity-Oriented Rail Inflow Control

This repository accompanies *Equity-Oriented Inflow Control in Congested Urban Rail Systems*.
The simulator follows individual passengers through train arrivals, transfers and departures.
The proposed controller changes boarding limits at fixed departures to minimize the largest
number of eligible trains a passenger misses at any platform.

This revision contains source code and setup instructions. Keep input files in
`data/`, experiment logs in `output/` and figures in `img/`. Git ignores these directories.

## Setup

Run the commands below from the repository root in Bash. Use Python 3.12.
The repeated-search driver uses the SciPy version pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python D03_capacity_protection_test.py --self-test-only
```

The self-test checks that a passenger at an intermediate stop cannot take the
space reserved for a downstream passenger. It requires no files under `data/`.
Only the passenger-level integer program requires Gurobi. Install it separately
and configure a license that supports the full model.

```bash
python -m pip install gurobipy==13.0.2
```

## Prepare inputs

A fresh clone needs three small network specifications. To use the specifications
from the previous public version, run the following command in a full clone
with an empty `data/manual_input_data/` directory. It writes only to the working tree.
Skip this step if you have supplied your own specifications.

```bash
git restore --source=c183742196abf2c8cf497d3799695671f76c9612 --worktree -- data/manual_input_data/
```

The generators read `testSubwayStation.csv`, `headway.csv` and `train_capacity.csv`.
Run them in sequence. The last command also prepares the smaller networks and
the demand sensitivity cases. Omit both flags for the reference case alone.

```bash
python A01_generate_basic_data.py
python A02_generate_paths.py
python A03_generate_events.py
python A04_generate_demand_data.py
python A05_generate_train_capacity.py
python A06_prepare_benchmark_cases.py --networks --sensitivity
```

## Reference experiment

Run the proposed controller first. BO and DE use the unrestricted run to
identify the train and platform pairs to control. Each method starts with
unrestricted boarding at evaluation 0 and has a budget of 100 simulator calls.
The scripts save detailed iteration logs, so allow several GB of disk space.

```bash
python B03_control_strategies.py
python B06_rule_based_using_current_max_LB.py
python B04_black_box_optimization_BYO.py
python B05_black_box_optimization_DE.py
python C01_plot_convergence_comparison.py --collect-only
python C01_plot_convergence_comparison.py
python E01_equity_efficiency_tradeoff.py
```

`B01_simulation.py` supplies the shared event simulator. The four log directories
are `reference`, `equity_efficiency_MLR`, `BYO` (BO) and `DE` under `output/`.
E01 selects the lowest maximum left-behind count, then the fewest boarding records
at that maximum, then the earliest evaluation. The reference BO seed is 42.
The original reference DE seed was not recorded. Use D05 for seeded comparisons.

## Fixed-timetable benchmarks

F01 runs the squared missed-departure penalty model (SMP), model predictive
control (MPC) and online control. F02 minimizes the maximum left-behind count
with a passenger-level integer program. It checks the assignment by replaying
its boarding caps and records the incumbent, bound and solver gap.
Both scripts construct the unrestricted baseline from the generated inputs.

```bash
python F01_fixed_timetable_benchmarks.py --case reference --methods SMP MPC Online
python F02_passenger_minmax_ip.py --case reference --time-limit 60
```

The 60-second run is a quick solver check. For the time-matched experiment,
run D03 first, as shown below. F02 reads the elapsed times from
`output/capacity_protection_test/comparison.csv`. New timings depend on the machine.
Use `--case` to select one or more prepared cases. Each invocation updates the
corresponding case summaries and writes a combined summary for that invocation.

## Network size, demand and optimality checks

```bash
python D01_network_size_experiment.py
for method in mlr byo de summary
do
  python D02_network_size_existing_benchmarks.py --method "$method"
done

python D03_capacity_protection_test.py
for case in reference network_size_{2,3,4}_lines reference_{90,110}_percent_demand
do
  python D04_one_step_audit.py "$case"
done
python F01_fixed_timetable_benchmarks.py
python F02_passenger_minmax_ip.py --match-proposed-budget
```

D03 compares the original and protected updates on identical inputs. D04 uses
each selected protected control to enumerate distinct one-step adjustments,
including targets still waiting at the cutoff. It checks local optimality in
this neighborhood after the search. F02 uses the reference time budget for the
additional 85% and 125% demand cases.

**Additional IP stress test.** The archived input historically labeled 125%
has a constant demand profile across time intervals. A06 generates
`reference_125_percent_demand` by scaling the time-varying reference profile.
To replay the archived case separately, supply its original passenger input.

```bash
python A06_prepare_benchmark_cases.py --legacy-demand /path/to/individual_demands.csv
python F02_passenger_minmax_ip.py --case legacy_constant_demand --match-proposed-budget
```

## Repeated searches and sensitivity checks

D05 saves a history, the selected train log and a summary per run under
`output/repeated_search/<case>/`. BO and DE need the baseline log from B03 or D03.
For a short first check, use a single seed. The full set of runs can take many hours.

```bash
for method in BO DE DE10 DE20
do
  python D05_repeated_search.py "$method" --seeds {0..29}
done
for step in 2 5 10
do
  python D05_repeated_search.py MLR --step "$step"
done
for case in reference_{90,110}_percent_demand
do
  python D05_repeated_search.py MLR --case "$case"
  python D05_repeated_search.py BO --case "$case" --seeds 42
  python D05_repeated_search.py DE --case "$case" --seeds 0
done
python C02_summarize_max_LB_different_scenario.py
```

DE uses a population multiplier of 10. DE10 and DE20 use fixed populations
of 10 and 20 members so that evolutionary updates fit within the same budget.
MLR steps are percentages of the previous boarding count.

After the reference experiment, E02 tests one round of route changes under
unrestricted and proposed boarding. The 50% switching runs use paired draws
across policies. E03 counts passengers waiting, onboard and finished at the
cutoff. Run F01 and F02 for the reference case before requesting all methods.

```bash
python E02_route_sensitivity.py --runs 30
python E03_terminal_states.py
```

Use `--iteration` with E02 to replay a specific proposed control, or
`--methods Proposed MLR BO DE` with E03 to skip the solver-based comparisons.
C00–C04 provide additional plotting and summary scripts.
