"""Prepare the reference benchmarks and optional sensitivity cases."""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from A04_generate_demand_data import (
    generate_demand_data,
    generate_individual_tap_in_time,
)

SOURCE_CASE = Path("data/reference")
BENCHMARK_CASES = ("equity_efficiency_MLR", "BYO", "DE")


def prepare_benchmark_cases():
    if not SOURCE_CASE.is_dir():
        raise FileNotFoundError(
            "data/reference is missing; run A01 through A05 before this script."
        )

    for case_name in BENCHMARK_CASES:
        target = Path("data") / case_name
        target.mkdir(parents=True, exist_ok=True)
        for source_file in SOURCE_CASE.glob("*.csv"):
            shutil.copy2(source_file, target / source_file.name)
        print(f"Prepared {target} from {SOURCE_CASE}.")


def prepare_demand_case(case, individual_file=None, factor=None):
    """Use the reference supply and either regenerated or externally supplied demand."""
    target = SOURCE_CASE.parent / case
    target.mkdir(parents=True, exist_ok=True)
    for file in SOURCE_CASE.glob("*.csv"):
        if file.name not in {"demands.csv", "individual_demands.csv"}:
            shutil.copy2(file, target / file.name)
    if individual_file is not None:
        shutil.copyfile(individual_file, target / "individual_demands.csv")
    else:
        generate_demand_data(pd.read_csv(target / "platforms.csv"), case, factor, random_seed=141)
        generate_individual_tap_in_time(pd.read_csv(target / "demands.csv"), case, random_seed=142)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sensitivity", action="store_true", help="Also generate demand sensitivity cases."
    )
    parser.add_argument(
        "--networks", action="store_true", help="Also prepare two-, three- and four-line inputs."
    )
    parser.add_argument(
        "--legacy-demand",
        type=Path,
        help="Archived individual_demands.csv for the separate constant-profile IP case.",
    )
    args = parser.parse_args()
    if args.legacy_demand:
        prepare_demand_case("legacy_constant_demand", individual_file=args.legacy_demand)
    prepare_benchmark_cases()
    if args.sensitivity:
        for percent in (85, 90, 110, 125):
            prepare_demand_case(f"reference_{percent}_percent_demand", factor=percent / 100)
    if args.networks:
        from D01_network_size_experiment import NETWORK_CASES, prepare_case

        for case, lines in NETWORK_CASES.items():
            prepare_case(case, lines)
