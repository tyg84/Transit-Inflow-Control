"""Passenger-level integer benchmark for the min-max missed-departure objective.

Run from Transit-Inflow-Control with the case-study Python dependencies.
A time-limited solve reports a verified feasible policy and the solver lower bound.
"""

import argparse
import json
import math
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from F01_fixed_timetable_benchmarks import (
    CASES,
    Network,
    ReplayData,
    simulate,
    summarize_result,
)

DEFAULT_TIME_LIMIT = 60
PROPOSED_TIMINGS = Path("output/capacity_protection_test/comparison.csv")


@dataclass
class Leg:
    passenger_id: int
    platform: str
    alight: str
    previous: int | None
    origin_rank: int
    first_eligible: int
    options: list
    start: int


class PassengerAssignment:
    def __init__(self, network, maximum):
        self.network = network
        self.maximum = maximum
        self.legs = []
        self.origin_legs = defaultdict(list)
        self.platform_legs = defaultdict(list)
        self.departure_ordinals = {
            departure: ordinal
            for departures in network.departures_by_platform.values()
            for ordinal, departure in enumerate(departures)
        }
        self.departure_by_event = {event.event_id: i for i, event in enumerate(network.departures)}
        self.after_horizon = len(network.replay.event_list)
        self.num_assignments = 0
        paths = network.replay.passenger_paths.set_index("passenger_id")[
            ["from_transfer_platforms", "to_transfer_platforms", "destination"]
        ].to_dict("index")
        for platform, group in network.replay.grouped_template.items():
            departures = network.departures_by_platform[platform]
            times = network.times[departures]
            for rank, (pid, tap) in enumerate(
                zip(group["passenger_id"], group["tap_in_timestamp"])
            ):
                path = paths[pid]
                transfers_from = path["from_transfer_platforms"]
                transfers_to = path["to_transfer_platforms"]
                boards = [platform] + (transfers_to.split(",") if transfers_to else [])
                alights = transfers_from.split(",") if transfers_from else []
                alights.append(path["destination"] + "_" + boards[-1][-1])
                previous = None
                origin_ordinal = int(times.searchsorted(tap, side="right"))
                for board, alight in zip(boards, alights, strict=True):
                    end = len(network.departures_by_platform[board])
                    if previous is None:
                        eligible_ordinals = [origin_ordinal]
                    else:
                        predecessor = self.legs[previous]
                        eligible_ordinals = sorted(
                            {
                                self.transfer_eligibility(predecessor, choice, board)[0]
                                for choice in predecessor.options
                            }
                        )
                    options = sorted(
                        {
                            k
                            for first in eligible_ordinals
                            for k in range(first, min(first + maximum, end) + 1)
                        }
                    )
                    if previous is None:
                        self.origin_legs[platform].append(len(self.legs))
                    self.platform_legs[board].append(len(self.legs))
                    self.legs.append(
                        Leg(
                            int(pid),
                            board,
                            alight,
                            previous,
                            rank,
                            origin_ordinal,
                            options,
                            self.num_assignments,
                        )
                    )
                    self.num_assignments += len(options)
                    previous = len(self.legs) - 1

    def transfer_eligibility(self, previous, choice, platform):
        """Return the first eligible local train index and the queue-entry event."""
        departures = self.network.departures_by_platform[previous.platform]
        if choice == len(departures):
            return len(self.network.departures_by_platform[platform]), self.after_horizon
        event = self.network.departures[departures[choice]]
        position = self.network.arrivals.get((event.train_id, previous.alight), self.after_horizon)
        first = self.network.next_transfer_departure(platform, position)
        return (
            self.departure_ordinals[first]
            if first is not None
            else len(self.network.departures_by_platform[platform])
        ), position

    def boarded_departure(self, leg, choice):
        departures = self.network.departures_by_platform[leg.platform]
        return departures[choice] if choice < len(departures) else None

    def recovered_assignment(self, replay):
        """Recover the exact boardings from a simulator trajectory."""
        boardings = {}
        for pid, passenger in replay["states"].items():
            trajectory = passenger.trajectory
            boardings[pid] = {
                platform: self.departure_ordinals[self.departure_by_event[event_id]]
                for kind, platform, event_id in zip(
                    trajectory["trajectory_type"],
                    trajectory["trajectory_platform"],
                    trajectory["trajectory_event_id"],
                )
                if kind == "Boarding"
            }
        return np.array(
            [
                boardings.get(leg.passenger_id, {}).get(
                    leg.platform, len(self.network.departures_by_platform[leg.platform])
                )
                for leg in self.legs
            ]
        )

    def actual_maximum(self, chosen):
        return max(
            int(ordinal)
            - (
                leg.first_eligible
                if leg.previous is None
                else self.transfer_eligibility(
                    self.legs[leg.previous], chosen[leg.previous], leg.platform
                )[0]
            )
            for ordinal, leg in zip(chosen, self.legs, strict=True)
        )

    def queue_order_violations(self, chosen):
        """Check FIFO using event order and the entering train's boarding order."""
        keys = []
        for leg in self.legs:
            if leg.previous is None:
                event = self.boarded_departure(leg, leg.first_eligible)
                position = (
                    self.network.positions[event] if event is not None else self.after_horizon
                )
                keys.append((position, leg.origin_rank))
                continue
            previous = self.legs[leg.previous]
            departure = self.boarded_departure(previous, chosen[leg.previous])
            _, position = self.transfer_eligibility(previous, chosen[leg.previous], leg.platform)
            if departure is None or position == self.after_horizon:
                keys.append((self.after_horizon, leg.origin_rank))
            else:
                keys.append((position, self.network.positions[departure], keys[leg.previous]))
        for indices in self.platform_legs.values():
            ordered = sorted(indices, key=keys.__getitem__)
            for i, j in zip(ordered, ordered[1:]):
                if chosen[i] > chosen[j]:
                    yield i, j

    def prerequisites(self, leg_index, chosen):
        """Previous boardings that determine this leg's queue priority."""
        previous = self.legs[leg_index].previous
        while previous is not None:
            leg = self.legs[previous]
            yield leg.start + leg.options.index(chosen[previous])
            previous = leg.previous

    @staticmethod
    def boarding_terms(leg):
        return [(leg.start + j, ordinal) for j, ordinal in enumerate(leg.options) if ordinal]

    def model_matrices(self):
        n_departures = len(self.network.departures)
        capacity_rows = [[] for _ in range(n_departures)]
        num_columns = self.num_assignments + 1
        rows, columns, values, rhs = array("i"), array("i"), array("d"), array("d")
        sense = []

        def extend(terms, bound, direction="<"):
            for column, coefficient in terms:
                if coefficient:
                    rows.append(len(rhs))
                    columns.append(column)
                    values.append(coefficient)
            rhs.append(bound)
            sense.append(direction)

        for leg in self.legs:
            extend([(leg.start + j, 1) for j in range(len(leg.options))], 1, "=")
            boarding = self.boarding_terms(leg)
            bound = [(self.num_assignments, -1)]
            if leg.previous is None:
                if leg.options[-1] > leg.first_eligible:
                    extend(boarding + bound, leg.first_eligible)
            else:
                prev = self.legs[leg.previous]
                eligibility = [
                    (prev.start + j, -self.transfer_eligibility(prev, ordinal, leg.platform)[0])
                    for j, ordinal in enumerate(prev.options)
                ]
                delay = boarding + eligibility
                extend([(j, -v) for j, v in delay], 0)
                extend(delay + bound, 0)
            for j, ordinal in enumerate(leg.options):
                dep = self.boarded_departure(leg, ordinal)
                if dep is None:
                    continue
                event = self.network.departures[dep]
                arrival = self.network.arrivals.get(
                    (event.train_id, leg.alight), self.after_horizon
                )
                for subsequent in self.network.departures_by_train[event.train_id]:
                    if subsequent >= dep and self.network.positions[subsequent] < arrival:
                        capacity_rows[subsequent].append((leg.start + j, 1))
        for t, row in enumerate(capacity_rows):
            if row:
                extend(row, self.network.capacity[t])
        for indices in self.origin_legs.values():
            for p, q in zip(indices, indices[1:]):
                earlier, later = self.legs[p], self.legs[q]
                if earlier.options[-1] <= later.options[0]:
                    continue
                # Cumulative inequalities strengthen the LP relaxation of the
                # known ordering among origin passengers at this platform.
                for k in range(later.options[0], earlier.options[-1]):
                    early_prefix = [
                        (earlier.start + j, -1) for j, v in enumerate(earlier.options) if v <= k
                    ]
                    late_prefix = [
                        (later.start + j, 1) for j, v in enumerate(later.options) if v <= k
                    ]
                    extend(early_prefix + late_prefix, 0)

        matrix = coo_matrix(
            (np.asarray(values), (np.asarray(rows), np.asarray(columns))),
            shape=(len(rhs), num_columns),
        ).tocsr()
        return matrix, np.array(sense), np.asarray(rhs)

    def start_vector(self, chosen):
        start = np.zeros(self.num_assignments + 1)
        for leg, index in zip(self.legs, chosen, strict=True):
            start[leg.start + leg.options.index(index)] = 1
        start[-1] = self.actual_maximum(chosen)
        return start

    def solve(self, baseline, time_limit):
        start = perf_counter()
        matrix, senses, rhs = self.model_matrices()
        known = self.start_vector(baseline)
        activity = matrix @ known
        if (
            np.any(activity[senses == "<"] > rhs[senses == "<"] + 1e-8)
            or not np.allclose(activity[senses == "="], rhs[senses == "="], rtol=0, atol=1e-8)
            or any(self.queue_order_violations(baseline))
        ):
            raise ValueError("Uncontrolled simulator assignment fails the IP constraints.")
        dimensions = {
            "passenger_legs": len(self.legs),
            "variables": matrix.shape[1],
            "base_rows": matrix.shape[0],
        }
        print(dimensions, flush=True)

        import gurobipy as gp
        from gurobipy import GRB

        selected_columns = np.concatenate([leg.options for leg in self.legs])
        upper = np.ones(matrix.shape[1])
        upper[-1] = known[-1]
        fifo_cuts = 0
        callback_error = None

        with gp.Model("passenger_minmax") as model:
            model.Params.Threads = 2
            model.Params.TimeLimit = time_limit
            model.Params.MIPGap = 0
            model.Params.LazyConstraints = 1
            vtypes = np.full(matrix.shape[1], GRB.BINARY)
            vtypes[-1] = GRB.INTEGER
            variables = model.addMVar(matrix.shape[1], ub=upper, vtype=vtypes)
            model.setObjective(variables[-1])
            eq = senses == "="
            model.addMConstr(matrix[eq], variables, GRB.EQUAL, rhs[eq])
            model.addMConstr(matrix[~eq], variables, GRB.LESS_EQUAL, rhs[~eq])
            variables.Start = known
            columns = variables.tolist()

            def separate_fifo(model, where):
                nonlocal fifo_cuts, callback_error
                if where != GRB.Callback.MIPSOL:
                    return
                try:
                    solution = model.cbGetSolution(variables)
                    candidate = selected_columns[np.flatnonzero(solution[:-1] > 0.5)]
                    if len(candidate) != len(self.legs):
                        raise ValueError("Expected one assignment for each leg.")
                    for left, right in self.queue_order_violations(candidate):
                        i, j = self.legs[left], self.legs[right]
                        required = list(
                            dict.fromkeys(
                                [
                                    *self.prerequisites(left, candidate),
                                    *self.prerequisites(right, candidate),
                                ]
                            )
                        )
                        big_m = max(i.options[-1] - j.options[0], 0)
                        terms = self.boarding_terms(i) + [
                            (idx, -value) for idx, value in self.boarding_terms(j)
                        ]
                        terms.extend((idx, big_m) for idx in required)
                        bound = big_m * len(required)
                        if sum(known[idx] * value for idx, value in terms) > bound + 1e-8:
                            raise ValueError(
                                "A FIFO cut rejected the uncontrolled feasible assignment."
                            )
                        expression = gp.LinExpr(
                            [value for idx, value in terms], [columns[idx] for idx, value in terms]
                        )
                        model.cbLazy(expression <= bound)
                        fifo_cuts += 1
                except Exception as exc:
                    callback_error = exc
                    model.terminate()

            model.update()
            build_seconds = perf_counter() - start
            model.optimize(separate_fifo)
            if callback_error is not None:
                raise callback_error
            if model.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                raise RuntimeError(f"Gurobi status {model.Status}")
            best = baseline
            if model.SolCount:
                best = selected_columns[np.flatnonzero(variables.X[:-1] > 0.5)]
                if len(best) != len(self.legs) or any(self.queue_order_violations(best)):
                    raise ValueError("The solver incumbent is not a complete FIFO assignment.")
            best_value = self.actual_maximum(best)
            if model.SolCount and abs(best_value - model.ObjVal) > 1e-6:
                raise ValueError(
                    "The solver objective differs from the assignment's missed departures."
                )
            integer_bound = model.ObjBound if math.isfinite(model.ObjBound) else 0
            raw_bound = model.ObjBoundC if math.isfinite(model.ObjBoundC) else 0
            verified_solver_assignment = bool(model.SolCount and not np.array_equal(best, baseline))
            diagnostics = {
                **dimensions,
                "status": "optimal" if model.Status == GRB.OPTIMAL else "time_limit",
                "solver": "Gurobi " + ".".join(map(str, gp.gurobi.version())),
                "time_limit_seconds": time_limit,
                "build_seconds": build_seconds,
                "solve_seconds": model.Runtime,
                "incumbent": best_value,
                "solver_incumbent": model.ObjVal if model.SolCount else None,
                "verified_solver_assignment": verified_solver_assignment,
                "policy_source": (
                    "solver assignment"
                    if verified_solver_assignment
                    else "accepted uncontrolled start"
                    if model.SolCount
                    else "external uncontrolled bound"
                ),
                "lower_bound": raw_bound,
                "integer_lower_bound": int(round(integer_bound)),
                "relative_gap_percent": 100 * model.MIPGap
                if model.SolCount and math.isfinite(model.MIPGap)
                else None,
                "fifo_cuts": fifo_cuts,
                "nodes": int(model.NodeCount),
            }
        return best, diagnostics

    def boarding_caps(self, assignment):
        counts = np.zeros(len(self.network.departures), dtype=int)
        for leg, ordinal in zip(self.legs, assignment, strict=True):
            dep = self.boarded_departure(leg, ordinal)
            if dep is not None:
                counts[dep] += 1
        return {
            (e.train_id, e.platform_id): {"Control": int(count)}
            for e, count in zip(self.network.departures, counts, strict=True)
        }


def origin_capacity_lower_bound(problem):
    """Certify a lower bound using necessary seat assignments on single segments."""
    network = problem.network
    platforms_by_line = defaultdict(set)
    stop_sequence = {}
    departures_by_train_platform = {}
    for departure, event in enumerate(network.departures):
        key = event.line_id, event.direction_id
        platforms_by_line[key].add(event.platform_id)
        stop_sequence[event.platform_id] = event.platform_seq_no
        departures_by_train_platform[event.train_id, event.platform_id] = departure

    origins = Counter(
        (leg.platform, leg.alight, leg.first_eligible)
        for leg in problem.legs
        if leg.previous is None
    )
    witnesses = []
    for maximum_misses in range(problem.maximum):
        demands_by_segment = defaultdict(Counter)
        for (origin, alight, first), count in origins.items():
            departures = network.departures_by_platform[origin]
            last = first + maximum_misses
            if last >= len(departures) or alight not in stop_sequence:
                continue  # This group can remain unboarded or lacks a modeled alighting stop.
            options = [(j, network.departures[j].train_id) for j in departures[first : last + 1]]
            for segment in platforms_by_line[network.segment[origin]]:
                if not stop_sequence[origin] <= stop_sequence[segment] < stop_sequence[alight]:
                    continue
                available = []
                for boarding, train in options:
                    crossing = departures_by_train_platform.get((train, segment))
                    exit_position = network.arrivals.get((train, alight), problem.after_horizon)
                    if (
                        crossing is None
                        or not network.positions[boarding]
                        <= network.positions[crossing]
                        < exit_position
                    ):
                        break  # A boarding option outside the modeled segment provides an outside option.
                    available.append(crossing)
                if len(available) == len(options):
                    demands_by_segment[segment][tuple(sorted(set(available)))] += count

        for segment, cohorts in sorted(demands_by_segment.items()):
            departures = network.departures_by_platform[segment]
            train_index = {d: i + len(cohorts) + 1 for i, d in enumerate(departures)}
            sink = 1 + len(cohorts) + len(departures)
            demand_total = sum(cohorts.values())
            rows, columns, capacities = [], [], []
            for i, (choices, size) in enumerate(cohorts.items(), 1):
                rows.extend([0] + [i] * len(choices))
                columns.extend([i] + [train_index[j] for j in choices])
                capacities.extend([size] + [demand_total + 1] * len(choices))
            rows.extend(train_index.values())
            columns.extend([sink] * len(departures))
            capacities.extend(int(network.capacity[j]) for j in departures)
            graph = coo_matrix(
                (capacities, (rows, columns)), shape=(sink + 1, sink + 1), dtype=np.int64
            ).tocsr()
            result = maximum_flow(graph, 0, sink)
            if result.flow_value == demand_total:
                continue
            residual = graph - result.flow
            residual.eliminate_zeros()
            reachable = set(breadth_first_order(residual, 0, return_predecessors=False))
            required = sum(size for i, size in enumerate(cohorts.values(), 1) if i in reachable)
            seats = sum(
                int(network.capacity[j]) for j, index in train_index.items() if index in reachable
            )
            if required - seats != demand_total - result.flow_value:
                raise ValueError("Segment cut does not match the maximum-flow deficit.")
            witnesses.append(
                {
                    "target": maximum_misses,
                    "segment": segment,
                    "required_passengers": required,
                    "available_seats": seats,
                }
            )
            break
        else:
            return maximum_misses, witnesses
    return problem.maximum, witnesses


def run_case(case, output_root, time_limit, budget_source="fixed time limit"):
    output = output_root / case
    output.mkdir(parents=True, exist_ok=True)
    network = Network(ReplayData(case), case)
    baseline = simulate(network, "Uncontrolled", None, offline_caps={})
    maximum = int(baseline["waiting"].max_left_behind.max())
    started = perf_counter()
    problem = PassengerAssignment(network, maximum)
    uncontrolled = problem.recovered_assignment(baseline)
    if problem.actual_maximum(uncontrolled) != maximum:
        raise ValueError(
            f"{case}: the uncontrolled assignment's objective did not reproduce the simulation."
        )
    print(
        f"{case}: {len(network.replay.demand)} passengers, uncontrolled maximum {maximum}",
        flush=True,
    )
    best, details = problem.solve(uncontrolled, time_limit)
    details["budget_source"] = budget_source
    replay = simulate(network, "Passenger IP", None, offline_caps=problem.boarding_caps(best))
    if not np.array_equal(best, problem.recovered_assignment(replay)):
        raise ValueError(f"{case}: optimized assignment did not replay exactly.")
    realized = int(replay["waiting"].max_left_behind.max())
    if realized != details["incumbent"]:
        raise ValueError(f"{case}: realized maximum {realized} differs from the integer solution.")
    replay["diagnostics"] = [details]
    archive_row = summarize_result(case, "IP", 0, replay, baseline, perf_counter() - started)
    archive_row["verified_solver_assignment"] = details["verified_solver_assignment"]
    archive_row["policy_source"] = details["policy_source"]
    for key in (
        "time_limit_seconds",
        "integer_lower_bound",
        "relative_gap_percent",
        "budget_source",
    ):
        archive_row[key] = details[key]
    pd.DataFrame([archive_row]).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(replay["actions"]).to_csv(output / "IP_departures.csv", index=False)
    (output / "IP_solver.json").write_text(json.dumps([details], indent=2) + "\n")
    print(case, details, flush=True)
    return archive_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs="+", choices=(*CASES, "network_size_4_lines", "legacy_constant_demand"), default=CASES
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--time-limit", type=float)
    budget.add_argument("--match-proposed-budget", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("output/passenger_minmax_ip"))
    args = parser.parse_args()
    if (args.time_limit is not None and args.time_limit <= 0) or args.jobs < 1:
        parser.error("the time limit and number of jobs must be positive")
    budgets = {
        case: (args.time_limit or DEFAULT_TIME_LIMIT, "fixed time limit") for case in args.case
    }
    if args.match_proposed_budget:
        timings = pd.read_csv(PROPOSED_TIMINGS)
        protected = timings.loc[timings.method.eq("protected") & timings.evaluations.eq(100)]
        seconds = protected.set_index("case").runtime_seconds.to_dict()
        for case in args.case:
            source = (
                "reference"
                if case
                in {
                    "reference_85_percent_demand",
                    "reference_125_percent_demand",
                    "legacy_constant_demand",
                }
                else case
            )
            if source not in seconds:
                parser.error(f"Run D03 with 100 protected evaluations for {source} first.")
            budgets[case] = (seconds[source], source)
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            pending = [
                pool.submit(run_case, case, args.output, *budgets[case]) for case in args.case
            ]
            results = [job.result() for job in pending]
    else:
        results = [run_case(case, args.output, *budgets[case]) for case in args.case]
    pd.DataFrame(results).to_csv(args.output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
