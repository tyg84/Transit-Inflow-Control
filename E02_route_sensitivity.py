"""Reference case. One pre-trip reassignment after a baseline experience."""

import argparse
import contextlib
import copy
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import B03_control_strategies as ctrl
import E01_equity_efficiency_tradeoff as eq

OUTPUT = Path("output/route_sensitivity")
data_dir = Path("data/reference")


def station(s):
    return int(s.split("_")[0])


graph = defaultdict(dict)
nodes = defaultdict(set)
travel = {}


def load_graph():
    for r in pd.read_csv(data_dir / "platform_travel_times.csv").itertuples():
        a, b = r.from_platform_id[:-2], r.to_platform_id[:-2]
        assert a != b and r.from_platform_id[-1] == r.to_platform_id[-1]
        graph[a][b] = int(r.travel_time * 60)
        travel[a, b] = (r.from_platform_id, r.to_platform_id)
        nodes[station(a)].add(a)
        nodes[station(b)].add(b)
    for r in pd.read_csv(data_dir / "station_line_travel_times.csv").itertuples():
        assert graph[r.from_station_line_id][r.to_station_line_id] == r.travel_time * 60
    for r in pd.read_csv(data_dir / "station_line_transfer_times.csv").itertuples():
        a, b = r.from_station_line_id, r.to_station_line_id
        graph[a][b] = graph[b][a] = int(r.travel_time * 60)


@lru_cache(None)
def routes(o, d):
    """All simple physical station paths without origin or destination transfers."""
    ans = []

    def visit(path, seen, cost):
        a = path[-1]
        if station(a) == d:
            legs = []
            for x, y in zip(path, path[1:]):
                if station(x) == station(y):
                    continue
                f, t = travel[x, y]
                if legs and legs[-1][1] == f:
                    legs[-1] = (legs[-1][0], t)
                else:
                    legs.append((f, t))
            ans.append((cost, tuple(legs)))
            return
        for b, dt in graph[a].items():
            if station(b) == station(a):
                if len(path) == 1 or b in path:
                    continue
            elif station(b) in seen:
                continue
            visit(path + (b,), seen | {station(b)}, cost + dt)

    for a in sorted(nodes[o]):
        visit((a,), {o}, 0)
    return sorted(set(ans))


def setup(iteration):
    global data, original, dep, base, inputs
    load_graph()
    data = eq.ReplayData("reference")
    dep = {
        (e.train_id, e.platform_id): e.event_timestamp
        for e in data.event_list
        if e.event_type == "Departure"
    }
    original = {}
    base = ctrl.pax_path_dict
    for r in data.passenger_paths.itertuples():
        original[r.passenger_id] = (
            r.origin_station_id,
            r.destination_station_id,
            int(r.total_travel_time * 60),
            tuple(
                [r.origin_platform_id]
                + (r.to_transfer_platforms.split(",") if r.to_transfer_platforms else [])
            ),
        )
    inputs = {
        m: eq.parse_control_log(f"output/reference/train_log_iteration_{i}.csv", "board")[0]
        for m, i in [("Uncontrolled", 0), ("Proposed", iteration)]
    }


def run(m, changes=None, report=False):
    changes = changes or {}
    ctrl.pax_path_dict = base.copy()
    groups = data.grouped_template
    if changes:
        repl = {}
        for i, (cost, legs) in changes.items():
            start, end = legs[0][0], legs[-1][1]
            o, d, _, _ = original[i]
            assert (
                station(start) == o
                and station(end) == d
                and all(station(a[1]) == station(b[0]) for a, b in zip(legs, legs[1:]))
            )
            ctrl.pax_path_dict[i] = dict(
                origin=start[:-2],
                destination=end[:-2],
                path_id=2,
                from_transfer_platforms=",".join(l[1] for l in legs[:-1]),
                to_transfer_platforms=",".join(l[0] for l in legs[1:]),
            )
            repl[i] = start
        frame = data.passenger_paths.copy()
        frame["origin_platform_id"] = [
            repl.get(i, p) for i, p in zip(frame.passenger_id, frame.origin_platform_id)
        ]
        groups = eq.process_passenger_group_by_origin(frame)
    with open(os.devnull, "w") as q, contextlib.redirect_stdout(q):
        _, _, ps, plats, trains, logs, _ = ctrl.simulation_with_control(
            data.event_list,
            {},
            {},
            {},
            eq.empty_logs(),
            0,
            copy.deepcopy(inputs[m]),
            None,
            {p: g.copy() for p, g in groups.items()},
            True,
        )
    trips = logs["left_behind_log"]
    completed = logs["completed_passenger_objects"]
    queues = [(p, pid) for pid, pl in plats.items() for p in pl.passenger_list]
    counts = Counter(int(r["left_behind_times"]) for r in trips)
    counts.update(int(p.left_behind_times[pid]) for p, pid in queues)
    assert len(completed) + sum(len(t.passenger_list) for t in trains.values()) + len(
        queues
    ) == len(ps)
    states = eq.latest_passenger_states(ps, plats, trains, logs)
    for pid, p in completed.items():
        if pid in changes:
            assert len(p.boarding_seq_records) == len(changes[pid][1])
    total = 0
    blocked = 0
    for pid, ts in zip(data.demand.passenger_id, data.demand.tap_in_timestamp):
        p = states.get(pid)
        st = ts
        if p:
            blocked += int(max(p.left_behind_times.values()) > 0)
            for typ, t in zip(p.trajectory["trajectory_type"], p.trajectory["trajectory_time"]):
                if typ == "Transfer":
                    st = t
                elif typ == "Boarding":
                    total += max(0, t - st)
                    st = None
        if st is not None:
            total += max(0, 32400 - st)
    out = dict(
        method=m,
        changed=len(changes),
        Wmax=max(counts),
        at_max=counts[max(counts)],
        missed_3plus=sum(v for k, v in counts.items() if k >= 3),
        passengers_missing=blocked,
        wait_h=total / 3600,
        completed=len(completed),
    )
    if report:
        eligible = {}
        info = []
        for p in states.values():
            i = p.passenger_id
            if max(p.left_behind_times.values()) == 0:
                continue
            o, d, c, b = original[i]
            boarding = {
                pid: t
                for typ, pid, t in zip(
                    p.trajectory["trajectory_type"],
                    p.trajectory["trajectory_platform"],
                    p.trajectory["trajectory_time"],
                )
                if typ == "Boarding"
            }
            missed = [pid for pid in b if p.passed_train_id[pid]]
            pid = missed[0]
            delay = boarding.get(pid, 32400) - dep[p.passed_train_id[pid][0], pid]
            opts = [(cost, legs) for cost, legs in routes(o, d) if all(l[0] != pid for l in legs)]
            assert delay >= 0
            if opts and opts[0][0] - c < delay:
                eligible[i] = opts[0]
            info.append(
                dict(
                    passenger=i,
                    platform=pid,
                    delay_s=delay,
                    extra_s=opts[0][0] - c if opts else None,
                    eligible=i in eligible,
                )
            )
        pd.DataFrame(info).to_csv(OUTPUT / (m + "_eligibility.csv"), index=False)
        print(
            out,
            "eligible",
            len(eligible),
            "multiple",
            sum(sum(v > 0 for v in p.left_behind_times.values()) > 1 for p in states.values()),
        )
        return eligible
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iteration",
        type=int,
        help="Proposed control to replay (default: best evaluated control).",
    )
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    iteration = (
        args.iteration if args.iteration is not None else eq.find_best_iteration("reference", 100)
    )
    setup(iteration)
    ids = sorted(original)
    eligible = {m: run(m, report=True) for m in inputs}
    rows = []
    for rate in (0.0, 0.5, 1.0):
        for seed in range(args.runs) if rate == 0.5 else [-1]:
            draws = np.random.default_rng(seed).random(len(ids)) if rate == 0.5 else None
            for method, options in eligible.items():
                changes = options if rate else {}
                if draws is not None:
                    changes = {
                        i: options[i] for i, u in zip(ids, draws) if i in options and u < rate
                    }
                row = run(method, changes)
                row.update(
                    rate=rate,
                    seed=seed,
                    iteration=iteration if method == "Proposed" else 0,
                    extra_travel_h=sum(v[0] - original[i][2] for i, v in changes.items()) / 3600,
                )
                rows.append(row)
                print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "rerouting.csv", index=False)


if __name__ == "__main__":
    main()
