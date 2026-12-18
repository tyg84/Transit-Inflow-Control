"""Post-search one-step audit. No changes to optimization or saved controls.

Run from the simulator directory with D03's archived controls and inputs.
Each move starts at the same saved incumbent.  The compact event replay uses
immutable ride legs to avoid copying histories and is checked against B01/B03.
"""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import D03_capacity_protection_test as d03
import E01_equity_efficiency_tradeoff as equity


def compact_inputs(data):
    # Origin batches are exogenous. Use exactly the simulator's sorted tap-ins.
    starts = defaultdict(int)
    events = []
    for ev in data.event_list:
        tr, p = ev.train_id, ev.platform_id
        if ev.event_type == "Arrival":
            events.append((tr, p, None, 0, "_".join(p.split("_")[:2])))
            continue
        assert ev.event_type == "Departure"
        entrants = []
        group = data.grouped_template.get(p)
        if group:
            t = group["tap_in_timestamp"]
            i = starts[p]
            while i < len(t) and t[i] < ev.event_timestamp:
                pid = int(group["passenger_id"][i])
                path = d03.control.pax_path_dict[pid]
                leg = (pid, "", path["destination"], "", None)
                off, on = path["from_transfer_platforms"], path["to_transfer_platforms"]
                if off:
                    for a, b in reversed(list(zip(off.split(","), on.split(","), strict=True))):
                        leg = (pid, a, path["destination"], b, leg)
                entrants.append(leg)
                i += 1
            starts[p] = i
        capacity = int(d03.control.train_capacity_dict[ev.line_id, ev.direction_id])
        events.append((tr, p, entrants, capacity, None))
    return events


def replay(events, caps, trace=False, threshold=None):
    """Return the maximum over all legs, including queues at the cutoff.

    An item in a platform queue stores its first eligible departure index.
    FIFO implies that the oldest remaining passenger has the most misses.
    """
    queues, loads = defaultdict(list), defaultdict(list)
    index = defaultdict(int)
    worst = 0
    reached = set()
    if trace:
        boarded, upstream, on_train, last_miss = [], {}, {}, {}
    for tr, p, entrants, capacity, station in events:
        if entrants is None:
            stay = []
            for leg in loads[tr]:
                if leg[1] == p:
                    dest = leg[3]
                    queues[dest].append((leg[4], index[dest]))
                elif leg[2] != station:
                    stay.append(leg)
            loads[tr] = stay
            continue
        k = index[p]
        q = queues[p]
        q.extend((leg, k) for leg in entrants)
        key = tr, p
        free = capacity - len(loads[tr])
        num = min(len(q), free, caps.get(key, free))
        assert num >= 0
        if trace:
            # The saved order contains all through passengers in boarding order.
            on_train[key] = [upstream[tr, x[0]] for x in loads[tr]]
            for rank, (leg, first) in enumerate(q[:num]):
                boarded.append((leg[0], tr, p, rank, k - first))
                upstream[tr, leg[0]] = (key, rank)
            for deficit, (leg, first) in enumerate(q[num:], 1):
                last_miss[leg[0], p] = (k - first + 1, key, deficit)
        loads[tr].extend(leg for leg, _ in q[:num])
        del q[:num]
        index[p] += 1
        if q:
            worst = max(worst, k + 1 - q[0][1])
            if threshold is not None:
                for leg, first in q:
                    if k + 1 - first < threshold:
                        break  # later arrivals have missed no more trains
                    reached.add((leg[0], p))
    if trace:
        return worst, boarded, on_train, last_miss
    return worst, reached


def full_replay(data, caps, threshold):
    """Independent check using the full original simulator and its boarding log."""
    controls = {key: {"Control": val, "Onboard": None} for key, val in caps.items()}
    controls, _, _, platforms, _, logs, _ = d03.simulate(data, controls)
    rows = logs["left_behind_log"]
    boarded = [
        (
            r["passenger_id"],
            r["boarded_train_id"],
            r["boarding_platform"],
            r["seq_at_queue_when_board"],
            r["left_behind_times"],
        )
        for r in rows
    ]
    worst = max(
        [equity.objective_value(logs)]
        + [x.left_behind_times[p] for p, v in platforms.items() for x in v.passenger_list]
    )
    signature = d03.history_row(0, logs)["boarding_signature"]
    reached = {(pid, p) for pid, tr, p, rank, miss in boarded if miss >= threshold}
    reached.update(
        (x.passenger_id, p)
        for p, v in platforms.items()
        for x in v.passenger_list
        if x.left_behind_times[p] >= threshold
    )
    return worst, boarded, signature, reached


def moves(events, caps, incumbent):
    w, boarded, on_train, missed = incumbent
    stops = defaultdict(list)
    for tr, p, new, _, _ in events:
        if new is not None:
            stops[tr].append((tr, p))
    counts = Counter((tr, p) for _, tr, p, _, _ in boarded)
    for (pid, p), (loss, target, need) in missed.items():
        if loss != w:
            continue
        # need = original 1-based queue position minus boardings at last miss.
        tr = target[0]
        if len(on_train[target]) < need:
            yield pid, target, need, None
            continue
        cut = {}
        for key, zero_based_rank in on_train[target][-need:]:
            cut[key] = min(cut.get(key, counts[key]), zero_based_rank)
        train = stops[tr]
        first = min(train.index(key) for key in cut)
        changes = {key: cut.get(key, counts[key]) for key in train[first : train.index(target)]}
        if target in caps:
            changes[target] = caps[target] + need
        delta = tuple(sorted((key, val) for key, val in changes.items() if caps.get(key) != val))
        assert delta
        yield pid, target, need, delta


def audit(case, root, out):
    start = time.monotonic()
    source = root / case / "protected"
    summary = json.loads((source / "summary.json").read_text())
    with (source / "history.csv").open() as fh:
        hist = list(csv.DictReader(fh))
    chosen = min(
        hist, key=lambda x: tuple(int(x[k]) for k in ("W_Max", "records_at_W_Max", "iteration"))
    )
    assert len(hist) == 100 and int(chosen["iteration"]) == summary["iteration"]
    with (source / "selected_controls.csv").open() as fh:
        caps = {
            (r["train_id"], r["platform_id"]): int(float(r["Control"]))
            for r in csv.DictReader(fh)
            if r["Control"]
        }
    data = equity.ReplayData(case)
    events = compact_inputs(data)
    base = replay(events, caps, True)
    assert base[0] == summary["W_Max"], (case, base[0], summary["W_Max"])
    w, boarded, signature, tied = full_replay(data, caps, base[0])
    assert signature == chosen["boarding_signature"], (signature, chosen["boarding_signature"])
    assert w == base[0] and boarded == base[1], case
    recorded = sum(x[-1] == w for x in boarded)
    assert recorded == summary["records_at_W_Max"]
    cases = list(moves(events, caps, base))
    assert {(pid, target[1]) for pid, target, _, _ in cases} == tied
    opts = list(dict.fromkeys(delta for *_, delta in cases if delta is not None))
    print(
        case,
        "verified baseline",
        w,
        "critical pairs",
        len(cases),
        "boarded",
        recorded,
        "distinct controls",
        len(opts),
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    ids = {move: i for i, move in enumerate(opts)}
    with (out / (case + "_targets.csv")).open("w") as fh:
        writer = csv.writer(fh)
        writer.writerow(["passenger", "train", "platform", "deficit", "move"])
        for pid, (tr, p), need, delta in cases:
            writer.writerow([pid, tr, p, need, ids.get(delta, "infeasible")])
    if not opts:
        raise ValueError("Empty neighborhood")
    t0 = time.monotonic()
    persistent = []
    results = []
    with (out / (case + "_moves.csv")).open("w") as fh:
        writer = csv.writer(fh)
        writer.writerow(["move", "W_Max", "original_pairs_at_or_above_threshold", "cap_changes"])
        for i, delta in enumerate(opts):
            val, reached = replay(events, caps | dict(delta), threshold=w)
            persistent.append(len(tied & reached))
            results.append(val)
            writer.writerow([i, val, persistent[-1], json.dumps(delta, separators=(",", ":"))])
            if i % 100 == 0:
                print(case, i, val, round(time.monotonic() - t0, 1), flush=True)
    elapsed = time.monotonic() - t0
    checks = sorted(
        {
            0,
            len(opts) - 1,
            persistent.index(min(persistent)),
            results.index(min(results)),
            results.index(max(results)),
        }
    )
    for i in checks:
        trial = caps | dict(opts[i])
        w2, boarded, _, reached = full_replay(data, trial, w)
        assert len(tied & reached) == persistent[i]
        alt = replay(events, trial, True)
        assert w2 == alt[0] == results[i] and boarded == alt[1], (case, i)
    stats = dict(
        case=case,
        iteration=summary["iteration"],
        W_Max=w,
        tied=len(cases),
        boarded_ties=recorded,
        feasible=sum(x[-1] is not None for x in cases),
        neighbors=len(opts),
        best_neighbor=min(results),
        worst_neighbor=max(results),
        min_original_pairs_at_or_above=min(persistent),
        improving=sum(x < w for x in results),
        outcomes=dict(Counter(results)),
        replay_seconds=elapsed,
        full_simulator_checks=checks,
        boarding_signature=signature,
        controls_sha256=hashlib.sha256((source / "selected_controls.csv").read_bytes()).hexdigest(),
        total_seconds=time.monotonic() - start,
    )
    (out / (case + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=d03.CASES)
    parser.add_argument("--root", type=Path, default=Path("output/capacity_protection_test"))
    parser.add_argument("--out", type=Path, default=Path("output/one_step_audit"))
    args = parser.parse_args()
    audit(args.case, args.root, args.out)
