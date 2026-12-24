"""Exact conditional tests for a fixed set of unordered ship pairs.

Run python owner_fixed.py. Inputs: owners.csv and validation_panel.csv.
Output: owner_fixed.csv. A pair always shares a target year, builder and
printed owner. Conditioning on capacity keeps pairs across capacities.
Each outcome label is reassigned at vessel level, preserving all overlaps.
The reported quantiles describe the randomization distribution, not a
confidence interval for a population parameter.
"""
from collections import Counter
from itertools import product
from math import comb, prod
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PAIR_KEY = ["target", "builder", "owner"]
EVENTS = ("mixed", "neither", "both")
DESIGNS = {
    "year": (["target"], False),
    "year_capacity": (["target"], True),
    "builder_year": (["target", "builder"], False),
    "builder_year_capacity": (["target", "builder"], True),
    "builder_year_size": (["target", "builder", "size"], False),
}


def sample():
    panel = pd.read_csv(ROOT / "validation_panel.csv", dtype={"imo": str})
    labels = pd.read_csv(ROOT / "owners.csv", dtype={"imo": str})
    panel = panel[~panel.status.isin(["no_id", "repeat", "ambiguous"])]
    data = panel.merge(labels, on=["imo", "edition"], validate="one_to_one")
    assert len(data) == 331 and data.imo.is_unique and data.y.count() == 323
    unknown = ["", "0", "unknown", "european owner"]
    data = data[data.y.notna() & ~data.owner.fillna("").isin(unknown)].copy()
    assert len(data) == 314 and data.y.isin([0, 1]).all()
    assert data[PAIR_KEY + ["m3"]].notna().all().all()
    data["y"] = data.y.astype(int)
    return data


def counts(n, misses):
    """Numbers of pairs with one, zero and two successes."""
    return misses * (n - misses), comb(misses, 2), comb(n - misses, 2)


def distributions(block, capacity):
    # For one year or one builder within a year, each column is a
    # permutation stratum. Each row is a complete owner group. Singletons
    # absorb labels but contribute no pairs. Capacity may split a row.
    bucket = block.m3 if capacity else 0
    block = block.assign(bucket=bucket)
    margins = block.groupby("bucket").y.agg(["size", "sum"])
    n = tuple(map(int, margins["size"]))
    k = tuple(map(int, margins["size"] - margins["sum"]))
    table = block.groupby(PAIR_KEY + ["bucket"]).size().unstack(fill_value=0)
    rows = [tuple(map(int, row)) for row in table[margins.index].values]
    rows.sort(key=lambda t: (-sum(x > 0 for x in t), -max(t), t.index(max(t))))

    # Compute three marginal laws. The state records misses used in
    # each column and the accumulated count for the event of interest.
    left = n
    laws = [Counter({((0,) * len(n), 0): 1}) for _ in EVENTS]
    for row in rows:
        left = tuple(a - b for a, b in zip(left, row))
        choices = [range(max(0, s - (a - b)), min(s, b) + 1)
                   for s, a, b in zip(row, n, k)]
        updated = [Counter() for _ in EVENTS]
        for r in product(*choices):
            # There are C(s, j) ways to place j misses in s positions.
            weight = prod(comb(s, j) for s, j in zip(row, r))
            delta = counts(sum(row), sum(r))
            for law, out, change in zip(laws, updated, delta):
                for (used, score), ways in law.items():
                    new = tuple(a + b for a, b in zip(used, r))
                    if all(a <= b <= a + c for a, b, c in zip(new, k, left)):
                        out[new, score + change] += weight * ways
        laws = updated
    expected_mass = prod(comb(a, b) for a, b in zip(n, k))
    for law in laws:
        assert all(used == k for used, score in law)
        assert sum(law.values()) == expected_mass
    return [{score: w for (_, score), w in law.items()} for law in laws]


def convolve(a, b):
    out = Counter()
    for x, u in a.items():
        for y, v in b.items():
            out[x + y] += u * v
    return out


def statistics(law, observed, pairs):
    mass = sum(law.values())
    first = sum(x * w for x, w in law.items())
    distance = abs(observed * mass - first)

    def quantile(per_thousand):
        cumulative = 0
        for x in sorted(law):
            cumulative += law[x]
            if 1000 * cumulative >= per_thousand * mass:
                return x

    return dict(observed=observed, expected=first / mass, rate=observed / pairs,
                rate_ref=first / (mass * pairs),
                gap=(observed * mass - first) / (mass * pairs),
                lo=quantile(25), hi=quantile(975),
                lower=sum(w for x, w in law.items() if x <= observed) / mass,
                upper=sum(w for x, w in law.items() if x >= observed) / mass,
                two=sum(w for x, w in law.items()
                        if abs(x * mass - first) >= distance) / mass)


def compare(data, tag):
    data = data.assign(size=data.groupby(PAIR_KEY).y.transform("size"))
    observed = [0, 0, 0]
    pairs = cross = 0
    for _, group in data.groupby(PAIR_KEY):
        n = len(group)
        delta = counts(n, n - int(group.y.sum()))
        observed = [a + b for a, b in zip(observed, delta)]
        pairs += comb(n, 2)
        cross += comb(n, 2) - sum(comb(int(s), 2) for s in group.m3.value_counts())
    assert sum(observed) == pairs
    for design, (keys, capacity) in DESIGNS.items():
        laws = [{0: 1} for _ in EVENTS]
        for _, block in data.groupby(keys):
            parts = distributions(block, capacity)
            laws = [convolve(a, b) for a, b in zip(laws, parts)]
        assert len({sum(law.values()) for law in laws}) == 1
        assert sum(sum(x * w for x, w in law.items()) for law in laws) == (
            pairs * sum(laws[0].values()))
        for event, law, value in zip(EVENTS, laws, observed):
            assert value in law
            yield dict(sample=tag, design=design, event=event, ships=len(data),
                       pairs=pairs, cross_capacity=cross, **statistics(law, value, pairs))


def run():
    data = sample()
    samples = {"main": data, "early": data[data.target <= 2022],
               "late": data[data.target >= 2023], "no172600": data[data.m3 != 172600],
               "common": data[data.common == 1]}
    results = pd.DataFrame([row for tag, d in samples.items() for row in compare(d, tag)])
    results.to_csv(ROOT / "owner_fixed.csv", index=False, float_format="%.12g",
                   lineterminator="\n")
    print(results[results["sample"] == "main"].round(6).to_string(index=False))


if __name__ == "__main__":
    run()

