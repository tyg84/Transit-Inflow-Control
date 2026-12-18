"""Compare upstream boarding rules and replay selected controls with full histories."""

import argparse
from pathlib import Path

import pandas as pd

import D05_repeated_search as search
import E01_equity_efficiency_tradeoff as equity

CASES = (
    "network_size_2_lines",
    "network_size_3_lines",
    "reference",
    "reference_90_percent_demand",
    "reference_110_percent_demand",
)


def check(case, method, root):
    folder = root / case / f"{method}-0"
    history = pd.read_csv(folder / "history.csv")
    if list(history.iteration) != list(range(search.BUDGET)):
        raise ValueError(f"Incomplete search in {folder}")
    best = history.sort_values(["W_Max", "records_at_W_Max", "iteration"]).iloc[0]
    data = equity.ReplayData(case)
    passengers, platforms, trains, logs, _, _ = data.replay(folder / "selected_train_log.csv", "board")
    states = equity.latest_passenger_states(passengers, platforms, trains, logs)
    waiting = equity.passenger_waiting_table(data, states, set(logs["completed_passenger_objects"]))
    w = int(waiting.max_left_behind.max())
    count = equity.records_at_objective(logs, w)
    if (w, count, int(waiting.completed_trip.sum())) != (
        best.W_Max, best.records_at_W_Max, best.completed
    ):
        raise ValueError(f"Full replay disagrees with the search in {folder}")
    return {
        "case": case,
        "method": method,
        "W_Max": w,
        "records_at_W_Max": count,
        "first_best": int(history.loc[history.W_Max == w, "iteration"].min()),
        "selected": int(best.iteration),
        "wait_hours": float(waiting.total_wait_seconds.sum() / 3600),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default=CASES, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("output/ablation"))
    parser.add_argument("--replay-only", action="store_true", help="Read existing D05 histories.")
    args = parser.parse_args()
    rows = []
    for case in args.case:
        for method in search.PROPOSED:
            if not args.replay_only:
                search.run(method, 0, 5, case, args.output, fast=True)
            row = check(case, method, args.output)
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(args.output / "ablation.csv", index=False)
