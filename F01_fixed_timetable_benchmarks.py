"""Fixed-timetable SMP, MPC and Online benchmarks.

Run from Transit-Inflow-Control with Python 3.12, NumPy, pandas, SciPy and
Matplotlib (the latter is imported by the existing evaluation module).
All outputs are written to output/fixed_timetable_benchmarks.
"""

import argparse
import copy
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import B03_control_strategies as control
from _constant import DEFAULT_EXIT_WALKING_TIME
from B01_simulation import (
    add_new_passengers_to_platform,
    assign_passenger_path,
    initialize_platforms,
    initialize_trains,
    offload_passengers,
    onboard_passengers,
)
from E01_equity_efficiency_tradeoff import SIMULATION_END_TIMESTAMP as END
from E01_equity_efficiency_tradeoff import SIMULATION_START_TIMESTAMP as START
from E01_equity_efficiency_tradeoff import (
    ReplayData,
    affected_passengers,
    boarding_counts,
    empty_logs,
    latest_passenger_states,
    passenger_waiting_table,
    restricted_events,
    summarize_method,
)

REPLAN = 5 * 60
LOOKAHEAD = 30 * 60
RATE_LOOKBACK = 15 * 60
FILL_TARGET = 0.90
METHODS = ("SMP", "MPC", "Online")
QUEUE_SMP = "SMP-queue"
CASES = (
    "reference",
    "network_size_2_lines",
    "network_size_3_lines",
    "reference_85_percent_demand",
    "reference_90_percent_demand",
    "reference_110_percent_demand",
    "reference_125_percent_demand",
)


class Network:
    def __init__(self, replay, case):
        self.replay = replay
        self.departures = [e for e in replay.event_list if e.event_type == "Departure"]
        self.times = np.array([e.event_timestamp for e in self.departures])
        self.departures_by_platform = defaultdict(list)
        self.departures_by_train = defaultdict(list)
        self.event_positions = {}
        self.arrivals = {}
        self.arrival_times = {}
        for position, event in enumerate(replay.event_list):
            self.event_positions[event.event_id] = position
            if event.event_type == "Arrival":
                self.arrivals[event.train_id, event.platform_id] = position
                self.arrival_times[event.train_id, event.platform_id] = event.event_timestamp
        self.positions = np.array([self.event_positions[e.event_id] for e in self.departures])
        self.previous = np.full(len(self.departures), -1, dtype=int)
        self.following = np.full(len(self.departures), -1, dtype=int)
        self.capacity = np.array(
            [control.train_capacity_dict[e.line_id, e.direction_id] for e in self.departures]
        )
        for i, event in enumerate(self.departures):
            platform_events = self.departures_by_platform[event.platform_id]
            if platform_events:
                self.previous[i] = platform_events[-1]
                self.following[platform_events[-1]] = i
            platform_events.append(i)
            self.departures_by_train[event.train_id].append(i)
        self.platform_positions = {
            platform: self.positions[indices]
            for platform, indices in self.departures_by_platform.items()
        }
        self.segment = {
            platform: (int(platform.split("_")[1]), int(platform.split("_")[2]))
            for platform in self.departures_by_platform
        }

        data_path = Path("data") / case
        platform_data = pd.read_csv(data_path / "platforms.csv")
        terminal_sequences = platform_data.groupby(["line_id", "direction_id"])["stop_seq"].max()
        self.has_outgoing_segment = np.array(
            [
                event.platform_seq_no < terminal_sequences.loc[event.line_id, event.direction_id]
                for event in self.departures
            ]
        )
        raw = pd.read_csv(data_path / "individual_demands.csv")
        route_path = pd.read_csv(data_path / "paths.csv")
        _, prior = assign_passenger_path(raw[raw.tap_in_timestamp < START], route_path)
        offline_paths = replay.passenger_paths
        self.historical_taps = self.tap_times(pd.concat([prior, offline_paths]))
        self.offline_taps = self.tap_times(offline_paths)
        self.offline_profiles, self.load_targets = self.route_profiles(offline_paths)
        self.prior_profiles, _ = self.route_profiles(prior)
        # A static route may have no passengers in the pre-period. A zero
        # predicted tap rate then produces no new demand on that route.

    @staticmethod
    def tap_times(paths):
        return {
            platform: np.sort(demand.tap_in_timestamp.to_numpy())
            for platform, demand in paths.groupby("origin_platform_id")
        }

    def route_profiles(self, paths):
        columns = [
            "origin_platform_id",
            "from_transfer_platforms",
            "to_transfer_platforms",
            "destination",
        ]
        leg_counts = defaultdict(Counter)
        segment_counts = Counter()
        platform_sequences = {}
        for event in self.departures:
            platform_sequences[event.platform_id] = event.platform_seq_no
        for (origin, out, into, destination), count in paths.groupby(columns).size().items():
            boards = [origin] + (into.split(",") if into else [])
            alights = (out.split(",") if out else []) + [destination + "_" + boards[-1][-1]]
            for k, (board, alight) in enumerate(zip(boards, alights)):
                next_platform = boards[k + 1] if k + 1 < len(boards) else None
                leg_counts[board][alight, next_platform] += count
                start = platform_sequences[board]
                stop = platform_sequences[alight]
                for segment_platform, seq in platform_sequences.items():
                    if (
                        self.segment[segment_platform] == self.segment[board]
                        and start <= seq < stop
                    ):
                        segment_counts[segment_platform] += count
        profiles = {}
        for board, legs in leg_counts.items():
            total = sum(legs.values())
            profiles[board] = [
                (alight, transfer, count / total) for (alight, transfer), count in legs.items()
            ]
        targets = np.array(
            [
                segment_counts[e.platform_id]
                / (len(self.departures_by_platform[e.platform_id]) * self.capacity[i])
                for i, e in enumerate(self.departures)
            ]
        )
        return profiles, targets

    def alight_platform(self, passenger, direction):
        if passenger.transfer_from_platform_list:
            return passenger.transfer_from_platform_list[0]
        return f"{passenger.destination}_{direction}"

    def next_transfer_departure(self, platform, arrival_position):
        positions = self.platform_positions.get(platform)
        if positions is None:
            return None
        offset = positions.searchsorted(arrival_position, side="right")
        departures = self.departures_by_platform[platform]
        return departures[offset] if offset < len(departures) else None

    def flows(self, profiles):
        """Expected onboard and transfer incidences of each planned boarding."""
        load, transfer = [], []
        transfer_wait = np.zeros(len(self.departures))
        for i, event in enumerate(self.departures):
            stops = self.departures_by_train[event.train_id]
            for alight, next_platform, weight in profiles.get(event.platform_id, ()):
                arrival = self.arrivals.get((event.train_id, alight), len(self.event_positions))
                for j in stops:
                    if i <= j and self.positions[j] < arrival:
                        load.append((j, i, weight))
                if next_platform and arrival < len(self.event_positions):
                    j = self.next_transfer_departure(next_platform, arrival)
                    ready = self.arrival_times[event.train_id, alight] + DEFAULT_EXIT_WALKING_TIME
                    next_time = self.times[j] if j is not None else END
                    transfer_wait[i] += weight * max(0, next_time - ready) / 60
                    if j is not None:
                        transfer.append((j, i, weight))
        shape = (len(self.departures),) * 2
        matrices = []
        for entries in (load, transfer):
            row, col, weights = zip(*entries) if entries else ([], [], [])
            matrices.append(coo_matrix((weights, (row, col)), shape=shape).tocsr())
        if not np.allclose(
            matrices[0].diagonal()[np.array([e.platform_id in profiles for e in self.departures])],
            1,
        ):
            raise ValueError("A passenger leg alights before its boarding event.")
        return matrices[0], matrices[1], transfer_wait

    def demand(self, first, last, start_time=None, platforms=None, trains=None):
        new = np.zeros(last - first)
        existing_load = np.zeros(last - first)
        seen = set()
        for i in range(first, last):
            platform = self.departures[i].platform_id
            prev = self.previous[i]
            left = self.times[prev] if prev >= 0 else START
            right = self.times[i]
            if start_time is None:
                taps = self.offline_taps.get(platform, np.empty(0))
                new[i - first] = taps.searchsorted(right) - taps.searchsorted(left)
            else:
                taps = self.historical_taps.get(platform, np.empty(0))
                past, now = taps.searchsorted([start_time - RATE_LOOKBACK, start_time])
                rate = (now - past) / RATE_LOOKBACK
                new[i - first] = rate * (right - max(left, start_time))
                if platform not in seen:
                    new[i - first] += len(platforms[platform].passenger_list)
                    new[i - first] += now - taps.searchsorted(left)
            seen.add(platform)

        if trains is not None:
            for train_id, train in trains.items():
                stops = [i for i in self.departures_by_train[train_id] if first <= i < last]
                if not stops and not train.passenger_list:
                    continue
                # The currently onboard passengers may still transfer within
                # the prediction window even when this train has no departure.
                for passenger in train.passenger_list:
                    alight = self.alight_platform(passenger, train_id.split("_")[1])
                    arrival = self.arrivals.get((train_id, alight), len(self.event_positions))
                    for i in stops:
                        if self.positions[i] < arrival:
                            existing_load[i - first] += 1
                    if passenger.transfer_to_platform_list and arrival < len(self.event_positions):
                        j = self.next_transfer_departure(
                            passenger.transfer_to_platform_list[0], arrival
                        )
                        if j is not None and first <= j < last:
                            new[j - first] += 1
        return new, existing_load


def plan(
    network,
    flows,
    first,
    last,
    method,
    start_time=None,
    platforms=None,
    trains=None,
    smp_baseline=None,
):
    """Queue balance and expected segment capacity at fixed departures."""
    size = last - first
    b = np.arange(size)
    q = size + b
    objective = [0.0] * (2 * size)
    eq_data, eq_rows, eq_columns = [], [], []
    ub_data, ub_rows, ub_columns, ub_rhs = [], [], [], []
    for local, idx in enumerate(range(first, last)):
        eq_rows.extend([local, local])
        eq_columns.extend([local, q[local]])
        eq_data.extend([1, 1])
        prev = network.previous[idx]
        if prev >= first:
            eq_rows.append(local)
            eq_columns.append(q[prev - first])
            eq_data.append(-1)
        following = network.following[idx]
        if following >= 0:
            next_time = network.times[following]
        else:
            next_time = END
        objective[q[local]] = (min(next_time, END) - network.times[idx]) / 60
        if method == "MPC" and (following < 0 or following >= last):
            # Penalize residual queues one scheduled headway beyond the window.
            objective[q[local]] += 5

    demand, current_load = network.demand(first, last, start_time, platforms, trains)
    onboard, transfers, transfer_wait = flows
    load = onboard[first:last, first:last].tocoo()
    transfer = transfers[first:last, first:last].tocoo()
    # Some platforms had no passengers in the profile sample. Their first
    # segment still uses one unit of capacity for each passenger boarding.
    diag = load.tocsr().diagonal()
    diag_missing = np.flatnonzero(diag == 0)
    eq_data.extend(-transfer.data)
    eq_rows.extend(transfer.row)
    eq_columns.extend(transfer.col)
    ub_data.extend(load.data)
    ub_rows.extend(load.row)
    ub_columns.extend(load.col)
    ub_data.extend(np.ones(len(diag_missing)))
    ub_rows.extend(diag_missing)
    ub_columns.extend(diag_missing)
    ub_rhs.extend(network.capacity[first:last] - current_load)
    if min(ub_rhs) < 0:
        raise ValueError("Observed onboard load exceeds train capacity.")

    def inequality(coefficients, rhs):
        row = len(ub_rhs)
        for column, value in coefficients:
            ub_rows.append(row)
            ub_columns.append(column)
            ub_data.append(value)
        ub_rhs.append(rhs)

    if method == "SMP":
        baseline_penalty, baseline_imbalance = smp_baseline
        load_weight = baseline_penalty / baseline_imbalance if baseline_imbalance else 0.0
        population = len(network.replay.demand)
        objective[size : 2 * size] = [1 / population] * size
        age = dict(enumerate(q))
        # Extend the FIFO layers to the longest platform sequence so the
        # marginal cost is 2*k - 1 for every possible number of misses k.
        while age:
            next_age = {}
            for local, idx in enumerate(range(first, last)):
                prev = network.previous[idx] - first
                if prev in age:
                    column = len(objective)
                    next_age[local] = column
                    objective.append(2 / population)
                    inequality([(age[prev], 1), (local, -1), (column, -1)], 0)
            age = next_age
        by_row = defaultdict(list)
        for row, col, weight in zip(load.row, load.col, load.data):
            by_row[row].append((col, weight / network.capacity[first + row]))
        for local in diag_missing:
            by_row[local].append((local, 1 / network.capacity[first + local]))
        for local in np.flatnonzero(network.has_outgoing_segment[first:last]):
            coefficients = by_row[local]
            column = len(objective)
            objective.append(load_weight)
            target = network.load_targets[first + local]
            inequality(coefficients + [(column, -1)], target)
            inequality([(col, -weight) for col, weight in coefficients] + [(column, -1)], -target)

    # A departure that creates a transfer leg also creates its initial wait
    # up to the next departure. Add that delay to the waiting-time objective.
    if method == "MPC":
        objective[:size] = transfer_wait[first:last]

    n = len(objective)
    equalities = coo_matrix((eq_data, (eq_rows, eq_columns)), shape=(size, n)).tocsc()
    inequalities = coo_matrix((ub_data, (ub_rows, ub_columns)), shape=(len(ub_rhs), n)).tocsc()
    solve_start = perf_counter()
    result = linprog(
        objective,
        A_ub=inequalities,
        b_ub=ub_rhs,
        A_eq=equalities,
        b_eq=demand,
        bounds=(0, None),
        method="highs",
    )
    if result.x is None or result.status not in (0, 1):
        raise RuntimeError(f"{method} at {first}: {result.message}")
    diagnostics = {
        "time": start_time,
        "status": int(result.status),
        "message": result.message,
        "objective": float(result.fun),
        "solve_seconds": perf_counter() - solve_start,
    }
    if method == "SMP":
        diagnostics.update(
            {
                "baseline_squared_penalty": baseline_penalty,
                "baseline_load_imbalance": baseline_imbalance,
                "load_weight": load_weight,
            }
        )
    print(f"{method} plan at {network.times[first]}: {result.message}", flush=True)
    return result.x[:size], result.x[q], diagnostics


class OnlinePolicy:
    """Debt-weighted seat allocation with a forecast of subsequent stops."""

    def __init__(self, network):
        self.network = network
        self.arrival_rates = {}
        self.debt = defaultdict(float)
        self.observations = Counter()
        self.solves = 0
        self.solve_seconds = 0.0

    def weight(self, leg):
        return 1 + max(0, self.debt[leg]) / max(1, self.observations[leg[0]])

    def request(self, index, queue, train):
        network = self.network
        event = network.departures[index]
        alights = [network.alight_platform(p, event.direction_id) for p in queue]
        missed = [p.left_behind_times[event.platform_id] for p in queue]
        newest = Counter(alight for alight, count in zip(alights, missed) if count == 0)
        headway = self.headway(index)
        self.arrival_rates[event.platform_id] = {
            alight: count / headway for alight, count in newest.items()
        }
        limit = min(len(queue), train.capacity - len(train.passenger_list))
        waiting_prefix = max((i for i, count in enumerate(missed[:limit], 1) if count), default=0)
        # Preserve boarding for previously delayed passengers who fit. Use
        # the fill target as a local floor on service for the remaining prefix.
        service_floor = waiting_prefix + int(np.ceil(FILL_TARGET * (limit - waiting_prefix)))
        if service_floor == limit:
            return None, alights, newest, service_floor

        stops = [j for j in network.departures_by_train[event.train_id] if j >= index]
        positions = network.positions[stops]
        segment_capacity = np.full(len(stops), train.capacity, dtype=float)
        for p in train.passenger_list:
            alight = network.alight_platform(p, event.direction_id)
            end = network.arrivals.get((event.train_id, alight), np.inf)
            segment_capacity[positions < end] -= 1

        columns, bounds, rewards = [], [], []
        for stop_index, departure_index in enumerate(stops):
            stop = network.departures[departure_index]
            if stop_index == 0:
                groups = [(alight, 1) for alight in alights[:limit]]
            else:
                # The last arrivals are a flow sample. The previous full
                # queue can include riders who have already boarded a train.
                rates = self.arrival_rates.get(stop.platform_id, {})
                predicted_headway = self.headway(departure_index)
                groups = [(alight, rate * predicted_headway) for alight, rate in rates.items()]
            for alight, count in groups:
                end = network.arrivals.get((event.train_id, alight), np.inf)
                columns.append(
                    [
                        int(j >= stop_index and position < end)
                        for j, position in enumerate(positions)
                    ]
                )
                bounds.append(count)
                rewards.append(self.weight((stop.platform_id, alight)))
        loads = np.asarray(columns).T
        if np.all(loads @ bounds <= segment_capacity):
            return None, alights, newest, service_floor

        # Convex relaxation of a FIFO prefix for the current stop. The future
        # requests are forecasts grouped by ride-leg destination.
        rows = np.arange(limit - 1)
        prefix = coo_matrix(
            (
                np.r_[np.ones(limit - 1), -np.ones(limit - 1)],
                (np.r_[rows, rows], np.r_[rows + 1, rows]),
            ),
            shape=(limit - 1, len(bounds)),
        ).toarray()
        started = perf_counter()
        result = linprog(
            -np.array(rewards),
            A_ub=np.vstack([loads, prefix]),
            b_ub=np.r_[segment_capacity, np.zeros(limit - 1)],
            bounds=[(int(i < service_floor), n) for i, n in enumerate(bounds)],
            method="highs",
        )
        self.solve_seconds += perf_counter() - started
        self.solves += 1
        if not result.success:
            raise RuntimeError(f"Online allocation at {event.event_id}: {result.message}")
        cap = min(limit, max(service_floor, int(np.rint(result.x[:limit].sum()))))
        return (cap if cap < limit else None), alights, newest, service_floor

    def headway(self, index):
        previous = self.network.previous[index]
        start = self.network.times[previous] if previous >= 0 else START
        return max(1, self.network.times[index] - start)

    def observe(self, platform, newly_served, new_demand):
        self.observations[platform] += 1
        for alight, demand in new_demand.items():
            self.debt[platform, alight] += FILL_TARGET * demand - newly_served[alight]


def simulate(network, method, fixed_flows, offline_caps=None, smp_baseline=None, smp_plan=None):
    replay = network.replay
    logs = empty_logs()
    platforms, _ = initialize_platforms(replay.event_list, {}, START)
    trains, passengers = {}, {}
    groups = copy.deepcopy(replay.grouped_template)
    actions, diagnostics = [], []
    index = 0
    next_update = START
    online = OnlinePolicy(network) if method == "Online" else None
    if method in ("SMP", QUEUE_SMP):
        if smp_plan is None:
            smp_plan = plan(network, fixed_flows, 0, len(network.departures), "SMP",
                            smp_baseline=smp_baseline)
        planned_board, planned_hold, details = smp_plan
        diagnostics.append(details)
        plan_start = 0

    for event in replay.event_list:
        if (
            method == "MPC"
            and event.event_timestamp >= next_update
            and index < len(network.departures)
        ):
            plan_start = index
            # The prediction inputs use the queue and onboard state just before
            # the current event, plus tap-ins strictly before this timestamp.
            cutoff = event.event_timestamp
            end = network.times.searchsorted(cutoff + LOOKAHEAD)
            planned_board, planned_hold, details = plan(
                network, fixed_flows, index, end, method, cutoff, platforms, trains
            )
            diagnostics.append(details)
            next_update = START + ((cutoff - START) // REPLAN + 1) * REPLAN

        initialize_trains(event, trains, control.train_capacity_dict)
        if event.event_type == "Arrival":
            offload_passengers(event, logs, trains, platforms)
            continue
        add_new_passengers_to_platform(event, platforms, groups, control.pax_path_dict, passengers)
        queue = platforms[event.platform_id].passenger_list
        train = trains[event.train_id]
        available = train.capacity - len(train.passenger_list)
        before = len(queue)
        expected, hold, service_floor = None, None, None
        if online:
            cap, alights, newest, service_floor = online.request(index, queue, train)
            possible = min(before, available, cap if cap is not None else before)
            newly_served = Counter(
                alight
                for p, alight in zip(queue[:possible], alights[:possible])
                if p.left_behind_times[event.platform_id] == 0
            )
        elif offline_caps is not None:
            cap = offline_caps.get((event.train_id, event.platform_id), {}).get("Control")
        else:
            expected = float(planned_board[index - plan_start])
            hold = float(planned_hold[index - plan_start])
            if method == "SMP":
                # The planned releases in Gong's model are the intended
                # boardings for the arriving train at each station.
                cap = max(0, int(np.rint(expected)))
            elif method == QUEUE_SMP:
                cap = max(0, before - int(np.rint(hold)))
            else:
                # MPC applies its modeled holdback to the actual queue.
                hold_count = int(np.rint(hold))
                cap = max(0, before - hold_count) if hold_count and before else None

        n_boarded, _, _, _ = onboard_passengers(
            event, logs, trains, platforms, control_board_numbers=cap
        )
        if online:
            if n_boarded < service_floor:
                raise ValueError(
                    f"Online boarding fell below its service floor at {event.event_id}."
                )
            online.observe(event.platform_id, newly_served, newest)
        key = event.train_id, event.platform_id
        if not 0 <= n_boarded <= min(before, available):
            raise ValueError(f"Capacity or queue violation at {key}.")
        action = {
            "train_id": event.train_id,
            "platform_id": event.platform_id,
            "timestamp": event.event_timestamp,
            "queue": before,
            "available_seats": available,
            "control_cap": cap,
            "planned_boarding": expected,
            "planned_holdback": hold,
            "boarded": n_boarded,
        }
        if online:
            action["service_floor"] = service_floor
        actions.append(action)
        index += 1

    if online:
        diagnostics.append({"lp_solves": online.solves, "solve_seconds": online.solve_seconds})
    states = latest_passenger_states(passengers, platforms, trains, logs)
    waiting = passenger_waiting_table(replay, states, set(logs["completed_passenger_objects"]))
    counts = boarding_counts(logs)
    cutoff_waiting = sum(len(platform.passenger_list) for platform in platforms.values())
    cutoff_waiting += len(replay.demand) - len(states)
    return {
        "waiting": waiting,
        "W_Max": int(waiting.max_left_behind.max()),
        "counts": counts,
        "states": states,
        "actions": actions,
        "diagnostics": diagnostics,
        "cutoff_waiting": cutoff_waiting,
    }


def smp_baseline_indicators(network, baseline):
    """Evaluate Gong's two indicators under unrestricted FIFO boarding."""
    total_penalty = sum(
        misses**2
        for passenger in baseline["states"].values()
        for misses in passenger.left_behind_times.values()
    )
    available = np.array([row["available_seats"] for row in baseline["actions"]])
    boarded = np.array([row["boarded"] for row in baseline["actions"]])
    load_factor = (network.capacity - available + boarded) / network.capacity
    deviations = np.abs(load_factor - network.load_targets)
    return (
        total_penalty / len(network.replay.demand),
        float(deviations[network.has_outgoing_segment].sum()),
    )


def run_case(case, methods, output_root):
    output = output_root / case
    output.mkdir(parents=True, exist_ok=True)
    network = Network(ReplayData(case), case)
    print(
        f"{case}: {len(network.replay.demand)} passengers, {len(network.departures)} departures",
        flush=True,
    )
    offline_flows = network.flows(network.offline_profiles) if {"SMP", QUEUE_SMP}.intersection(methods) else None
    prior_flows = network.flows(network.prior_profiles) if "MPC" in methods else None
    baseline = simulate(network, "Uncontrolled", None, offline_caps={})
    summary_path = output / "summary.csv"
    summaries = {"Uncontrolled": summarize_result(case, "Uncontrolled", 0, baseline, baseline, 0.0)}

    smp_baseline = smp_baseline_indicators(network, baseline) if {"SMP", QUEUE_SMP}.intersection(methods) else None
    smp_plan = None
    for method in methods:
        print(f"{case}: running {method}", flush=True)
        t0 = perf_counter()
        flows = prior_flows if method == "MPC" else offline_flows
        reuse = method in ("SMP", QUEUE_SMP) and smp_plan is not None
        if method in ("SMP", QUEUE_SMP) and smp_plan is None:
            smp_plan = plan(network, flows, 0, len(network.departures), "SMP",
                            smp_baseline=smp_baseline)
        result = simulate(network, method, flows, smp_plan=smp_plan)
        elapsed = perf_counter() - t0
        if reuse:
            result["diagnostics"] = [{"reused_plan": True, "solve_seconds": 0.0}]
        summaries[method] = summarize_result(case, method, 0, result, baseline, elapsed)
        pd.DataFrame(result["actions"]).to_csv(output / f"{method}_departures.csv", index=False)
        (output / f"{method}_solver.json").write_text(
            json.dumps(result["diagnostics"], indent=2) + "\n"
        )
        order = ("Uncontrolled", *METHODS, QUEUE_SMP)
        pd.DataFrame(summaries[name] for name in order if name in summaries).to_csv(
            summary_path, index=False
        )
        print(summaries[method], flush=True)


def summarize_result(case, method, iteration, result, baseline, elapsed):
    # Match the integer-cap replay used in the reference table. The policy can
    # change realized boardings indirectly at later departures as well.
    restricted = restricted_events(baseline["counts"], None, baseline["counts"], result["counts"])
    affected = affected_passengers(result["states"], restricted)
    return {
        "case": case,
        **summarize_method(
            method, iteration, result["waiting"], result["W_Max"], baseline["waiting"], affected
        ),
        "max_left_behind_including_cutoff_queues": int(result["waiting"].max_left_behind.max()),
        "passengers_waiting_at_cutoff": result["cutoff_waiting"],
        "boarding_records": int(sum(result["counts"].values())),
        "restricted_departures": len(restricted),
        "solve_seconds": sum(row["solve_seconds"] for row in result["diagnostics"]),
        "replay_and_solve_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=(*CASES, "network_size_4_lines"), default=CASES)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, QUEUE_SMP), default=METHODS)
    parser.add_argument("--output", type=Path, default=Path("output/fixed_timetable_benchmarks"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs > 1 and len(args.case) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [
                executor.submit(run_case, case, args.methods, args.output) for case in args.case
            ]
            for future in futures:
                future.result()
    else:
        for case in args.case:
            run_case(case, args.methods, args.output)
    combined = pd.concat([pd.read_csv(args.output / case / "summary.csv") for case in args.case])
    combined.to_csv(args.output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
