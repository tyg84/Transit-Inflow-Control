"""Replay the selected controls and account for every passenger at the cutoff."""

import argparse
import contextlib
import os
from pathlib import Path

import pandas as pd

import B03_control_strategies as ctrl
import E01_equity_efficiency_tradeoff as eq

CASES = {"Proposed": "reference", "MLR": "equity_efficiency_MLR", "BO": "BYO", "DE": "DE"}
OUTPUT = Path("output/terminal_states")


def departure_file(method):
    folder = "passenger_minmax_ip" if method == "IP" else "fixed_timetable_benchmarks"
    return Path("output") / folder / "reference" / f"{method}_departures.csv"


def inputs(m):
    if m == "Uncontrolled":
        return {}, None
    if m in CASES:
        case = CASES[m]
        k = eq.find_best_iteration(case, 100)
        return eq.parse_control_log(
            Path("output") / case / f"train_log_iteration_{k}.csv",
            "factor" if m in ("BO", "DE") else "board",
        )
    a = pd.read_csv(departure_file(m))
    assert not a.duplicated(["train_id", "platform_id"]).any()
    return {
        (r.train_id, r.platform_id): {"Control": int(r.control_cap), "Onboard": None}
        for r in a.itertuples()
        if pd.notna(r.control_cap)
    }, None


def replay(m, data):
    caps, factors = inputs(m)
    groups = {p: q.copy() for p, q in data.grouped_template.items()}
    with open(os.devnull, "w") as q, contextlib.redirect_stdout(q):
        _, _, ps, plats, trains, logs, _ = ctrl.simulation_with_control(
            data.event_list,
            {},
            {},
            {},
            eq.empty_logs(),
            0,
            caps,
            factors,
            groups,
            BOARD_NUM_CONTROL=factors is None,
        )
    allids = set(data.demand.passenger_id)
    complete = set(logs["completed_passenger_objects"])
    onboard = [p.passenger_id for t in trains.values() for p in t.passenger_list]
    queued = [p.passenger_id for s in plats.values() for p in s.passenger_list]
    last = {
        e.platform_id: e.event_timestamp for e in data.event_list if e.event_type == "Departure"
    }
    pending = data.passenger_paths[~data.passenger_paths.passenger_id.isin(ps)]
    assert all(
        last.get(r.origin_platform_id, 21600) <= r.tap_in_timestamp < 32400
        for r in pending.itertuples()
    )
    notyet = set(pending.passenger_id)
    assert len(queued) + len(onboard) + len(complete) + len(notyet) == len(allids)
    assert set(queued) | set(onboard) | complete | notyet == allids
    waiting = set(queued) | notyet
    states = eq.latest_passenger_states(ps, plats, trains, logs)
    wtab = eq.passenger_waiting_table(data, states, complete)
    assert {
        i for i, p in states.items() if p.trajectory["trajectory_type"][-1] == "Boarding"
    } == set(onboard)
    rows = []
    for r in pending.itertuples():
        rows.append(
            (r.passenger_id, r.origin_platform_id, "pending", 0, 32400 - r.tap_in_timestamp)
        )
    for pid, pl in plats.items():
        for p in pl.passenger_list:
            typ = p.trajectory["trajectory_type"][-1]
            start = p.tap_in_timestamp if typ == "Arrival" else p.trajectory["trajectory_time"][-1]
            rows.append((p.passenger_id, pid, typ, p.left_behind_times[pid], 32400 - start))
    z = pd.DataFrame(rows, columns=["passenger", "platform", "type", "missed", "age_s"])
    pp = pd.DataFrame(index=sorted(plats))
    pp.index.name = "platform"
    pp["waiting"] = z.groupby("platform").size()
    pp["in_queue"] = z[z.type != "pending"].groupby("platform").size()
    pp["pending_origin"] = z[z.type == "pending"].groupby("platform").size()
    pp["missed_any"] = z[z.missed > 0].groupby("platform").size()
    pp["open_wait_s"] = z.assign(age_s=z.age_s.clip(lower=0)).groupby("platform").age_s.sum()
    pp = pp.fillna(0).astype(int)
    assert pp.waiting.sum() == len(waiting)
    counts = eq.boarding_counts(logs)
    errors = 0
    if m in ["IP", "MPC", "Online", "SMP"]:
        a = pd.read_csv(departure_file(m))
        errors = sum(
            counts.get((r.train_id, r.platform_id), 0) != r.boarded for r in a.itertuples()
        )
    v = eq.objective_value(logs)
    result = dict(
        method=m,
        W=max(v, int(z.missed.max()) if not z.empty else 0),
        n_at_max=eq.records_at_objective(logs, v),
        wait_h=wtab.total_wait_seconds.sum() / 3600,
        waiting=len(waiting),
        onboard=len(onboard),
        completed=len(complete),
        max_queue=pp.waiting.max(),
        where="/".join(pp.index[pp.waiting == pp.waiting.max()]),
        pending=len(notyet),
        in_queue=len(queued),
        missed=int((z.missed > 0).sum()),
        open_wait_h=pp.open_wait_s.sum() / 3600,
        post_transfer=int((z.age_s < 0).sum()),
        max_internal=pp.in_queue.max(),
        boarding_mismatches=errors,
    )
    return result, pp, z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [*CASES, "IP", "MPC", "Online", "SMP"]
    parser.add_argument("--methods", nargs="+", choices=choices, default=choices)
    args = parser.parse_args()
    data = eq.ReplayData("reference")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in ["Uncontrolled", *args.methods]:
        r, pp, z = replay(m, data)
        if m == "Uncontrolled":
            base = pp
            orig = z
        r["changed_platforms"] = int((base.waiting != pp.waiting).sum())
        r["different_waiting_ids"] = len(set(orig.passenger) ^ set(z.passenger))
        rows.append(r)
        pp.to_csv(OUTPUT / f"platform_{m}.csv")
        z.to_csv(OUTPUT / f"wait_{m}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "terminal.csv", index=False)


if __name__ == "__main__":
    main()
