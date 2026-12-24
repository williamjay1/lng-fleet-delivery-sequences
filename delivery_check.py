"""Reproduce aggregate delivery counts from four GIIGNL annual reports."""

import argparse
import csv
import hashlib
import io
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import pymupdf

# Each edition reports the previous delivery year. Page numbers count from one.
# Each page tuple gives PDF page, top and bottom in points, then horizontal shift.
PAGES = {
    2023: [(30, 650, 785, 0), (31, 130, 410, 0)],
    2024: [(26, 395, 790, 0), (27, 130, 220, 0)],
    2025: [(39, 148, 780, 0), (40, 110, 395, 0)],
    2026: [(20, 138, 780, 595), (21, 110, 485, 0)],
}
# Column positions for IMO, type, capacity limits and builder limits.
COLUMNS = {
    2023: (159, 196, 244, 281, 396, 472),
    2024: (159, 196, 244, 281, 396, 472),
    2025: (185, 218, 254, 286, 428, 486),
    2026: (174, 207, 250, 300, 411, 477),
}
DIGEST = {
    2023: "33422a74ec62e6bee37c307e509c5de6200787315939568e990af3264b7e9b81",
    2024: "abd8ddfc518f86134762e9568ad46ee79ed254f22ad45c7e6c6d1e3899420810",
    2025: "688ee7579dd32e3b0981b32190451ec8f679f998e78747456334e472479a1f6c",
    2026: "e7848dd697e7b8bc237da82e4b2147c0369fe49235b7802dcd4bb1cd13e2f577",
}
# Row counts and rounded means displayed above the annual delivery tables.
CHECKS = {2022: (35, 169199), 2023: (41, 170255), 2024: (67, 173718), 2025: (79, 175586)}
BUILDERS = ("Jiangnan SY Group", "Dalian Shipbuilding", "Hudong Zhonghua")
CARRIER = "LNG Carrier"


@dataclass(frozen=True)
class Record:
    year: int
    imo: str
    builder: str
    kind: str
    capacity: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_imo(imo):
    weighted_sum = sum(int(digit) * weight for digit, weight in zip(imo[:6], range(7, 1, -1)))
    return weighted_sum % 10 == int(imo[-1])


def extract(page, edition, top, bottom, shift):
    """Read each row at the position of its seven digit IMO number."""
    ix, tx, cx, ce, bx, be = COLUMNS[edition]
    data = [(x0 - shift, (y0 + y1) / 2, word)
            for x0, y0, _, y1, word, *_ in page.get_text("words")]
    anchors = sorted((y, w) for x, y, w in data
                     if top <= y <= bottom and abs(x - ix) < 2 and re.fullmatch(r"[0-9]{7}", w))
    for height, imo in anchors:
        def field(left, right, tolerance=4.2):
            tokens = [(round((y - height) / 5), x, w) for x, y, w in data
                      if left <= x < right and abs(y - height) < tolerance]
            return " ".join(w for _, _, w in sorted(tokens))

        require(field(40, 64) == str(edition - 1), f"Unexpected year for IMO {imo}")
        require(valid_imo(imo), f"Invalid check digit for IMO {imo}")
        kind = field(tx, cx)
        require(kind in {CARRIER, "LNGBV", "FSRU"}, f"Unexpected vessel type for IMO {imo}")
        raw = field(cx, ce)
        require(re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})*,?", raw), f"Invalid capacity for IMO {imo}")
        builder = field(bx, be, 5.2)
        require(builder, f"Missing builder for IMO {imo}")
        if builder == "Hudong-Zhonghua":
            builder = "Hudong Zhonghua"
        if re.search("Jiangnan|Dalian|Hudong", builder, re.I):
            require(builder in BUILDERS, f"Unexpected builder label {builder}")
        yield Record(edition - 1, imo, builder, kind, int(raw.replace(",", "")))


def load(raw):
    records = []
    for edition, pages in PAGES.items():
        path = raw / f"GIIGNL_{edition}.pdf"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST[edition],
                f"File digest mismatch for {path.name}. Use the edition specified in README.md.")
        with pymupdf.open(path) as report:
            year_rows = [r for number, top, bottom, shift in pages
                         for r in extract(report[number - 1], edition, top, bottom, shift)]
        n, average = CHECKS[edition - 1]
        require(len(year_rows) == n, f"Delivery total differs in the {edition} edition")
        require(len({r.imo for r in year_rows}) == n, f"Repeated IMO within the {edition} edition")
        sizes = [r.capacity for r in year_rows if r.kind == CARRIER and r.capacity > 30000]
        require(round(mean(sizes)) == average, f"Capacity mean differs in the {edition} edition")
        records.extend(year_rows)

    years = defaultdict(list)
    for r in records:
        years[r.imo].append(r.year)
    duplicates = {imo: yy for imo, yy in years.items() if len(yy) > 1}
    require(duplicates == {"9956616": [2024, 2025]}, "Unexpected pattern of repeated IMO numbers")
    require(all((r.builder, r.kind, r.capacity) == ("Samsung HI", CARRIER, 174000)
                for r in records if r.imo in duplicates), "Inconsistent duplicate attributes")
    print("All annual totals, capacity means and IMO check digits verified.", file=sys.stderr)
    print(f"{len(records)} reported rows and {len(years)} distinct IMO numbers.", file=sys.stderr)
    for imo, yy in duplicates.items():
        print(f"Repeated IMO {imo} in {yy[0]} and {yy[1]}. Both assignments are shown.", file=sys.stderr)
    return records, years


