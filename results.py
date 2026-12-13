"""Recompute the reported statistics from the archived trials."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
from decimal import Decimal, localcontext

from benchmark import PI


def main():
    groups = defaultdict(list)
    with Path(__file__).with_name("data").joinpath("trials.csv").open() as fp:
        for row in csv.DictReader(fp):
            key = row["series"], row["mode"], int(row["n"]), int(row["k"])
            groups[key].append(row)
    assert len(groups) == 18
    print("series mode intervals ranks median_max_s median_sum_s worst_abs_error")
    for (series, mode, n, ranks), trials in groups.items():
        count = 5 if series == "extension" else 3
        assert sorted(int(t["trial"]) for t in trials) == list(range(1, count + 1))
        assert all(0 < float(t["max_seconds"]) <= float(t["sum_seconds"]) for t in trials)
        with localcontext() as ctx:
            ctx.prec = 90
            worst = max(abs(Decimal.from_float(float(t["pi"])) - PI) for t in trials)
        wall = median(float(t["max_seconds"]) for t in trials)
        total = median(float(t["sum_seconds"]) for t in trials)
        print(series, mode, n, ranks, f"{wall:.9g} {total:.9g} {worst:.5e}")


if __name__ == "__main__":
    main()
