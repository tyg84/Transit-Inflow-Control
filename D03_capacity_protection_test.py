"""Compare the original update with intermediate-event boarding protection.

Run from the project directory. Results go to a separate output tree, leaving
the original experiment logs unchanged. Only the intermediate boarding caps differ.
"""

import argparse
import contextlib
import copy
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import B03_control_strategies as control
import E01_equity_efficiency_tradeoff as equity
from B01_simulation import get_num_board_passengers

CASES = [
    "reference",
    "reference_90_percent_demand",
    "reference_110_percent_demand",
    "network_size_2_lines",
    "network_size_3_lines",
    "network_size_4_lines",
]
BASE_UPDATE = control.update_control_dict
HAS_PROTECTION_OPTION = "protect_capacity" in inspect.signature(BASE_UPDATE).parameters
ORIGINAL_UPDATE = (
    partial(BASE_UPDATE, protect_capacity=False) if HAS_PROTECTION_OPTION else BASE_UPDATE
)


def protect_intermediate_events(removals, train_id, target, controls, platforms):
    """Keep intermediate boarding at or below its previous realized count."""
    changed = [p for p, passengers in removals.items() if passengers]
    if not changed:
        return 0
    first = min(platforms[p].platform_seq for p in changed)
    last = platforms[target].platform_seq
    protected = 0
    for (train, platform_id), values in controls.items():
        if train != train_id or not first < platforms[platform_id].platform_seq < last:
            continue
        old_count = int(values["Onboard"])
        cap = values["Control"]
        if cap is None or cap > old_count:
            values["Control"] = old_count
            protected += 1
    return protected


def protected_update(removals, keep, train, controls, target, removed, platforms, extra):
    if HAS_PROTECTION_OPTION:
        return BASE_UPDATE(
            removals,
            keep,
            train,
            controls,
            target,
            removed,
            platforms,
            extra,
            protect_capacity=True,
        )
    result = ORIGINAL_UPDATE(removals, keep, train, controls, target, removed, platforms, extra)
    protect_intermediate_events(removals, train, target, result, platforms)
    return result


def self_test():
    platforms = {p: SimpleNamespace(platform_seq=i) for i, p in enumerate("ABC", 1)}
    passenger = SimpleNamespace(boarding_seq_records={"A": 1})
    initial = {
        ("train", "A"): {"Control": None, "Onboard": 2},
        ("train", "B"): {"Control": None, "Onboard": 0},
        ("train", "C"): {"Control": None, "Onboard": 0},
    }
    results = {}
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        for name, update in [("original", ORIGINAL_UPDATE), ("protected", protected_update)]:
            controls = update(
                {"A": [passenger]}, [], "train", copy.deepcopy(initial), "C", 1, platforms, 0
            )
            load = 0
            counts = {}
            for p, queue in [("A", 2), ("B", 1), ("C", 1)]:
                counts[p] = get_num_board_passengers(
                    2 - load,
                    SimpleNamespace(passenger_list=list(range(queue))),
                    controls[("train", p)]["Control"],
                )
                load += counts[p]
            results[name] = counts
    assert results["original"] == {"A": 1, "B": 1, "C": 0}, results
    assert results["protected"] == {"A": 1, "B": 0, "C": 1}, results
    # Existing stricter caps must not be relaxed, and other trains stay unchanged.
    controls = copy.deepcopy(initial)
    controls[("train", "B")]["Control"] = 0
    controls[("other", "B")] = {"Control": None, "Onboard": 1}
    protect_intermediate_events({"A": [passenger]}, "train", "C", controls, platforms)
    assert controls[("train", "B")]["Control"] == 0
    assert controls[("other", "B")]["Control"] is None
    return results


def simulate(data, board_controls):
    logs = equity.empty_logs()
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        result = control.simulation_with_control(
            data.event_list,
            {},
            {},
            {},
            logs,
            0,
            copy.deepcopy(board_controls),
            None,
            copy.deepcopy(data.grouped_template),
            BOARD_NUM_CONTROL=True,
        )
    return result


def history_row(iteration, logs):
    frame = pd.DataFrame(logs["left_behind_log"])
    w_max = equity.objective_value(logs)
    signature = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    return {
        "iteration": iteration,
        "W_Max": w_max,
        "records_at_W_Max": equity.records_at_objective(logs, w_max),
        "mean_left_behind": float(frame["left_behind_times"].mean()),
        "positive_records": int(frame["left_behind_times"].gt(0).sum()),
        "boarding_signature": signature,
    }


def run_case(case, variant, iterations, output):
    destination = Path(output) / case / variant
    destination.mkdir(parents=True, exist_ok=True)
    data = equity.ReplayData(case)
    control.update_control_dict = protected_update if variant == "protected" else ORIGINAL_UPDATE
    controls = {}
    best = {"best_iteration": 0, "best_max_LB": np.inf}
    selected_key = None
    selected_controls = None
    rows = []
    started = time.monotonic()
    for iteration in range(iterations):
        result = simulate(data, controls)
        controls, _, passengers, platforms, trains, logs, platform_index = result
        row = history_row(iteration, logs)
        rows.append(row)
        key = (row["W_Max"], row["records_at_W_Max"], iteration)
        if selected_key is None or key < selected_key:
            selected_key = key
            selected_controls = copy.deepcopy(controls)
        if iteration == 0:
            pd.DataFrame(logs["left_behind_log"]).to_csv(
                destination / "left_behind_log_iteration_0.csv", index=False
            )
            states = equity.latest_passenger_states(passengers, platforms, trains, logs)
            baseline_waiting = equity.passenger_waiting_table(
                data, states, set(logs["completed_passenger_objects"])
            )
            baseline_counts = equity.boarding_counts(logs)
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            controls, stop, best = control.update_control_strategy(
                logs, trains, platforms, passengers, controls, platform_index, best, iteration
            )
        if iteration % 10 == 0 or iteration == iterations - 1:
            print(
                f"{case} {variant} iteration={iteration} W_Max={row['W_Max']} "
                f"best={selected_key[0]} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(destination / "history.csv", index=False)
        if stop:
            break
    history = pd.DataFrame(rows)
    history.to_csv(destination / "history.csv", index=False)
    first_best = int(history.loc[history.W_Max.eq(selected_key[0]), "iteration"].min())
    # This replay measures the selected incumbent, outside the optimization budget.
    controls, _, passengers, platforms, trains, logs, _ = simulate(data, selected_controls)
    states = equity.latest_passenger_states(passengers, platforms, trains, logs)
    waiting = equity.passenger_waiting_table(data, states, set(logs["completed_passenger_objects"]))
    restricted = equity.restricted_events(
        controls, None, baseline_counts, equity.boarding_counts(logs)
    )
    affected = equity.affected_passengers(states, restricted)
    summary = equity.summarize_method(
        variant, selected_key[2], waiting, selected_key[0], baseline_waiting, affected
    )
    summary.update(
        {
            "case": case,
            "first_best_iteration": first_best,
            "initial_W_Max": int(history.W_Max.iloc[0]),
            "records_at_W_Max": selected_key[1],
            "evaluations": len(history),
            "runtime_seconds": time.monotonic() - started,
        }
    )
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(
        [
            {"train_id": k[0], "platform_id": k[1], "Control": v["Control"]}
            for k, v in selected_controls.items()
        ]
    ).to_csv(destination / "selected_controls.csv", index=False)
    control.save_all_logs_with_iteration(
        logs, selected_key[2], str(destination.relative_to("output"))
    )
    waiting.to_csv(destination / "passenger_waiting.csv", index=False)
    print(f"FINISHED {case} {variant}: {summary}", flush=True)
    return summary


def summarize_existing(args):
    destination = Path(args.output)
    summaries = [
        json.loads((destination / c / v / "summary.json").read_text())
        for c in args.cases
        for v in args.variants
    ]
    pd.DataFrame(summaries).to_csv(destination / "comparison.csv", index=False)
    comparison = []
    for case in args.cases:
        original = destination / case / "original/history.csv"
        protected = destination / case / "protected/history.csv"
        if original.exists() and protected.exists():
            a, b = pd.read_csv(original), pd.read_csv(protected)
            joined = a.merge(b, on="iteration", suffixes=("_original", "_protected"))
            different = joined.boarding_signature_original.ne(joined.boarding_signature_protected)
            comparison.append(
                {
                    "case": case,
                    "compared_iterations": len(joined),
                    "identical_boarding_histories": len(a) == len(b) and not different.any(),
                    "first_different_iteration": int(joined.loc[different, "iteration"].min())
                    if different.any()
                    else None,
                }
            )
    pd.DataFrame(comparison).to_csv(destination / "trajectory_comparison.csv", index=False)
    return summaries, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=[c for c in CASES if c != "network_size_4_lines"])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["original", "protected"],
        default=["original", "protected"],
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", default="output/capacity_protection_test")
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    toy = self_test()
    print("Intermediate boarding test:", toy, flush=True)
    if args.self_test_only:
        return
    if args.summarize_only:
        summaries, comparison = summarize_existing(args)
        print(json.dumps(comparison, indent=2))
        return
    if args.iterations < 1 or args.workers < 1:
        parser.error("iterations and workers must be positive")
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "toy_test": toy,
        "arguments": vars(args),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ["B01_simulation.py", "B03_control_strategies.py", Path(__file__).name]
        },
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2))
    jobs = [(c, v, args.iterations, args.output) for c in args.cases for v in args.variants]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, *job) for job in jobs]
        for future in futures:
            future.result()
    summarize_existing(args)


if __name__ == "__main__":
    main()
