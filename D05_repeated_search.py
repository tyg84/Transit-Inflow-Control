"""Run the reference search experiments with a shared simulation-call budget."""

import argparse
import contextlib
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

import B01_simulation as simulator
import B03_control_strategies as control
import B06_rule_based_using_current_max_LB as mlr
import E01_equity_efficiency_tradeoff as equity
from D02_network_size_existing_benchmarks import select_platform_train_id

PROPOSED = ("Proposed", "NoTrace", "CountCap")
METHODS = (*PROPOSED, "MLR", "BO", "DE", "DE10", "DE20")
BUDGET = 100


def control_pairs(case):
    events = pd.read_csv(Path("data") / case / "events.csv")
    events = events.loc[
        (events.event_timestamp > equity.SIMULATION_START_TIMESTAMP)
        & (events.event_timestamp < equity.SIMULATION_END_TIMESTAMP)
    ]
    baseline = Path("output") / case / "left_behind_log_iteration_0.csv"
    if not baseline.exists():
        baseline = Path("output/capacity_protection_test") / case / "protected" / baseline.name
    if not baseline.exists():
        raise FileNotFoundError("Run B03 or D03 (protected) for this case first.")
    selected = select_platform_train_id(case, events, baseline)
    return sorted(set(zip(selected.train_id, selected.platform_id)))


class BudgetReached(Exception):
    """Stop SciPy before evaluating another candidate."""


def search(method, seed, dim, evaluate):
    if method == "BO":
        from skopt import gp_minimize
        from skopt.space import Real

        gp_minimize(
            evaluate,
            [Real(0.0, 1.0, name=f"x{i}") for i in range(dim)],
            n_calls=BUDGET,
            random_state=seed,
            x0=[1.0] * dim,
            n_initial_points=10,
        )
    elif method == "DE" and 10 * dim >= BUDGET:
        try:
            differential_evolution(
                evaluate,
                [(0.0, 1.0)] * dim,
                maxiter=50,
                popsize=10,
                workers=1,
                x0=np.ones(dim),
                seed=seed,
                polish=False,
            )
        except BudgetReached:
            pass
    elif method in ("DE", "DE10", "DE20"):
        # An explicit population size differs from SciPy's dimension multiplier.
        from scipy.optimize._differentialevolution import DifferentialEvolutionSolver

        rng = np.random.RandomState(seed)
        size = 10 * dim if method == "DE" else int(method[2:])
        generations = (BUDGET + size - 1) // size - 1
        sample = (1.0 / size) * rng.uniform(size=(size, dim)) + np.linspace(
            0.0, 1.0, size, endpoint=False
        )[:, None]
        init = np.empty_like(sample)
        for j in range(dim):
            init[:, j] = sample[rng.permutation(size), j]
        # Step through full generations even on a plateau of the integer objective.
        with DifferentialEvolutionSolver(
            evaluate,
            [(0.0, 1.0)] * dim,
            init=init,
            rng=rng,
            workers=1,
            x0=np.ones(dim),
            strategy="best1bin",
            mutation=(0.5, 1.0),
            recombination=0.7,
            updating="immediate",
            maxiter=generations,
            polish=False,
        ) as solver:
            try:
                for _ in range(generations):
                    next(solver)
            except BudgetReached:
                pass
    else:
        for _ in range(BUDGET):
            if evaluate(None) is None:
                break


def run(method, seed, step, case, output, fast=False):
    data = equity.ReplayData(case)
    pairs = [] if method in ("MLR", *PROPOSED) else control_pairs(case)
    name = f"MLR{step}" if method == "MLR" else method
    folder = output / case / f"{name}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    caps = {}
    best = {"best_iteration": 0, "best_max_LB": np.inf}
    rows = []
    selected = None
    selected_log = None
    start = time.perf_counter()

    def evaluate(x):
        nonlocal caps, best, selected, selected_log
        k = len(rows)
        if k >= BUDGET:
            raise BudgetReached
        if k == 0 and x is not None and not np.all(np.asarray(x) == 1):
            raise ValueError("The first evaluation must use unrestricted boarding.")
        factors = None if x is None else dict(zip(pairs, np.clip(x, 0.0, 1.0), strict=True))
        if fast:
            gc.disable()
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            caps, _, passengers, platforms, trains, logs, index = control.simulation_with_control(
                data.event_list,
                {},
                {},
                {},
                equity.empty_logs(),
                k,
                caps,
                factors,
                {p: q.copy() for p, q in data.grouped_template.items()},
                BOARD_NUM_CONTROL=x is None,
            )
            queued = (
                p.left_behind_times[pid]
                for pid, platform in platforms.items()
                for p in platform.passenger_list
            )
            w = max(equity.objective_value(logs), max(queued, default=0))
            tied = equity.records_at_objective(logs, w)
            rows.append(
                dict(
                    iteration=k,
                    W_Max=w,
                    records_at_W_Max=tied,
                    elapsed_s=time.perf_counter() - start,
                    completed=len(logs["completed_passenger_objects"]),
                )
            )
            if selected is None or (w, tied, k) < selected:
                selected = (w, tied, k)
                selected_log = logs["train_load_log"]
            if fast and method == "BO":
                gc.enable()
            if x is None and k + 1 < BUDGET:
                if w <= 1:
                    return None
                if method in PROPOSED:
                    caps, stop, best = control.update_control_strategy(
                        logs, trains, platforms, passengers, caps, index, best, k, ablation=method
                    )
                    if stop:
                        return None
                else:
                    caps = mlr.update_control_strategy(
                        logs, trains, platforms, passengers, caps, marginal_reduction=step / 100
                    )
            return int(w)

    original_copy = simulator.COPY_PASSENGER_HISTORY
    was_enabled = gc.isenabled()
    try:
        simulator.COPY_PASSENGER_HISTORY = not fast
        search(method, seed, len(pairs), evaluate)
    finally:
        simulator.COPY_PASSENGER_HISTORY = original_copy
        if was_enabled:
            gc.enable()
        else:
            gc.disable()
    if pairs and len(rows) != BUDGET:
        raise RuntimeError(f"Expected {BUDGET} evaluations, got {len(rows)}")
    elapsed = time.perf_counter() - start
    selected_path = folder / "selected_train_log.csv"
    pd.DataFrame(selected_log).to_csv(selected_path, index=False)
    pd.DataFrame(rows).to_csv(folder / "history.csv", index=False)
    summary = dict(
        fast=fast,
        first_best=next(r["iteration"] for r in rows if r["W_Max"] == selected[0]),
        method=name,
        seed=seed,
        evaluations=len(rows),
        runtime_seconds=elapsed,
        W_Max=selected[0],
        records_at_W_Max=selected[1],
        iteration=selected[2],
    )
    pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--case", default="reference")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--step", type=int, choices=(2, 5, 10), default=5)
    parser.add_argument("--fast", action="store_true",
                        help="Pass passenger records by reference and pause cyclic GC during simulation.")
    parser.add_argument("--output", type=Path, default=Path("output/repeated_search"))
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.method, seed, args.step, args.case, args.output, args.fast)
