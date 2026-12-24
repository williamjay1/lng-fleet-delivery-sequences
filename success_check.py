"""Verify the historical year-end successes against publicly reported deliveries.

python success_check.py
    Check the supplied table against the annual panel and supplier dates.
python success_check.py --raw PATH
    Also parse locally saved TRENZ Ship Details HTML named <IMO>.html.
    PATH can be the directory of these pages or its parent. Pages are not
    redistributed. Download links are recorded in othersuccess.csv.
python success_check.py --raw PATH --export FILE
    Rebuild the table from the local pages into a new CSV. The extract uses
    the labelled actual delivery field only for records marked delivered.

Sampling: link the public New Vessels order lists by shipyard to the original
panel IMO. Lists include both Daewoo and Hanwha and both Hyundai sites.
Use the resulting public Ship Details URL for each exact IMO match.
Dates are documentary checks on the same ships, not a second sample.
"""

import argparse
import csv
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
FIELDS = ["imo", "date", "url", "locator"]


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows):
    by_imo = {}
    for row in rows:
        key = row["imo"]
        require(key not in by_imo, f"Duplicate IMO {key}")
        by_imo[key] = row
    return by_imo


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.chunks = []
        self.ship_id = None
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip = True
        if tag == "input" and dict(attrs).get("id") == "cph_mainpage_hidden_cid":
            self.ship_id = dict(attrs).get("value")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.chunks.append(data)


def extract(path):
    parser = Page()
    parser.feed(path.read_text(encoding="utf-8-sig"))
    parser.close()
    body = " ".join(" ".join(parser.chunks).split())

    def value(pattern):
        found = re.findall(pattern, body)
        require(len(found) == 1, f"{path.name}: field unavailable or ambiguous {pattern}")
        return found[0]

    imo = value(r"\bIMO No\.:\s*(\d{7})\b")
    name = value(r"\bShipname (.+?) Shipname Now\b")
    hull = value(r"\bHull No\. (.+?) Orderbook-Status\b")
    delivery = value(r"\bOrderbook-Status delivered Delivery Date (\d{2}\.\d{2}\.\d{4})\b")
    require(path.stem == imo, f"Wrong IMO in {path.name}")
    require((parser.ship_id or "").isdigit(), f"Missing page identifier for {imo}")
    return {
        "imo": imo,
        "date": datetime.strptime(delivery, "%d.%m.%Y").date().isoformat(),
        "url": f"https://system.new-vessels.com/Ship-{parser.ship_id}-.html",
        "locator": (f"TRENZ Ship Details. {name}, IMO {imo}, hull {hull}. "
                    "Orderbook status delivered. Actual Delivery Date field."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="directory of saved Ship Details pages")
    parser.add_argument("--export", type=Path, help="new file for rebuilt rows")
    args = parser.parse_args()
    require(not args.export or args.raw, "--export requires --raw")
    sample = unique(row for row in read("gtt.csv")
                    if row["cohort"] == "panel" and row["owner_sample"] == "1"
                    and row["y"] == "1")
    panel = unique(r for r in read("validation_panel.csv") if r["imo"] in sample
                   and r["target"] == sample[r["imo"]]["target"] and r["status"] != "repeat")
    table = unique(read("othersuccess.csv"))
    require(len(sample) == 243 and set(sample) == set(panel) == set(table),
            "Expected the same 243 IMO numbers in the three files")
    if args.raw:
        root = args.raw / "success" if (args.raw / "success").is_dir() else args.raw
        rebuilt = [extract(root / f"{imo}.html") for imo in sorted(sample)]
        if args.export:
            with args.export.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rebuilt)
        for row in rebuilt:
            require(row == table[row["imo"]], f"Source mismatch for {row['imo']}")
        print(f"Verified {len(rebuilt)} public vessel detail pages")
    early = late = different_year = comparable = 0
    disagreements = []
    for imo, record in table.items():
        require(re.fullmatch(r"\d{7}", imo) is not None, f"Bad IMO {imo}")
        require(sum(int(x) * (7 - i) for i, x in enumerate(imo[:6])) % 10 == int(imo[-1]),
                f"Bad IMO checksum {imo}")
        require(re.fullmatch(r"https://system\.new-vessels\.com/Ship-\d+-\.html",
                             record["url"]), f"Unexpected URL for {imo}")
        require(f"IMO {imo}," in record["locator"], f"Wrong locator for {imo}")
        actual = date.fromisoformat(record["date"])
        annual = panel[imo]
        require(annual["target"] == sample[imo]["target"] and annual["y"] == "1",
                f"Panel classification mismatch: {imo}")
        target = int(annual["target"])
        early += actual.year < target
        late += actual.year > target
        different_year += any(annual[k] and int(annual[k]) != actual.year
                              for k in ("delivery", "active"))
        month = sample[imo]["gtt_month"]
        if month:
            comparable += 1
            if month != record["date"][:7]:
                disagreements.append((imo, record["date"], month))
    print(f"Checked {len(table)} successes. Earlier year {early}, after cutoff {late}.")
    print(f"Year conflicts with available annual delivery or active records {different_year}.")
    print(f"Matching supplier months {comparable - len(disagreements)}/{comparable}.")
    for imo, observed, month in sorted(disagreements):
        print(f"IMO {imo}  TRENZ {observed}  GTT {month}")


if __name__ == "__main__":
    main()

