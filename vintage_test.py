"""Recompute paired annual schedule comparisons from vintage.csv, offline.

Run python vintage_test.py in the distributed package (standard library).
For optional PDF checks, install PyMuPDF and add --check KEY=FILE [KEY=FILE ...]
with any of G01, ig17, ig18, ig20, g20, ig23, ig24 and ig25. Source keys
resolve in sources.csv, except G01 in clauses.csv. Other URLs are direct
references to G01 or ship particulars in archive_links.csv. Locators use
one-based PDF pages except where a printed page is specified.

Each row represents one vessel. Annual scoring uses the year of a published
window. Quarter and half-year checks separately use the exact window. A
delivery known only to a year is not assigned a month. No result here
identifies a legal default, a contractual change or a right of substitution.
The three groups are selected illustrations from disclosed schedules. Reuse
of vessels is reported. The comparisons are not independent replications.
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import re

ROOT = Path(__file__).resolve().parent


def read(stem):
    with (ROOT / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sources():
    records = {r["key"]: r for r in read("sources")}
    gas, = [r for r in read("clauses") if r["source_id"] == "G01"]
    records["G01"] = dict(url=gas["source_url"], original_sha256=gas["original_sha256"])
    return records


def issuer_score(row):
    """Report year, end of announced window, and inclusion in that window."""
    yr, kind, n = re.fullmatch(r"(\d{4})(Q|H)([1-4])", row["issuer_window"]).groups()
    width = {"Q": 3, "H": 6}[kind]
    end = int(yr) * 12 + int(n) * width
    assert int(n) * width <= 12
    actual = row["delivery"]
    datetime.strptime(actual, {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}[len(actual)])
    assert row["issuer_notice"][:4] < yr and row["contract_month"] <= row["issuer_notice"][:7]
    dy = int(actual[:4])
    if len(actual) == 4:
        assert dy != int(yr), "Insufficient precision for window check"
        return int(dy <= int(yr)), int(dy < int(yr)), 0
    month = 12 * dy + int(actual[5:7])
    return int(dy <= int(yr)), int(month <= end), int(end - width < month <= end)


def book_score(row, j):
    return int(int(row["delivery"][:4]) <= int(row["target" + str(j)]))


def validate(rows, refs):
    cards = {r["imo"]: r for r in read("archive_links") if r["imo"]}
    old = {r["imo"]: r for r in read("owner_archive") if r["imo"]}
    panel = {r["imo"]: r for r in read("validation_panel") if r["y"] in ("0", "1")}
    assert len(rows) == len(set(r["imo"] for r in rows)) == 11
    assert len(set((r["builder"], r["hull"]) for r in rows)) == 11
    assert len(set(cards) & set(panel)) == 0
    for r in rows:
        i = r["imo"]
        assert len(i) == 7 and sum(int(i[k]) * (7-k) for k in range(6)) % 10 == int(i[-1])
        assert r["issuer_locator"] and r["delivery_locator"] and r["corroboration_locator"]
        assert refs[r["corroboration"]]["url"].startswith("http")
        keys = []
        for j in "123":
            key = r["book" + j]
            assert bool(key) == bool(r["target" + j]) == bool(r["book" + j + "_locator"])
            if key:
                assert refs[key]["url"].startswith("http")
                keys.append(key)
        if r["series"].startswith("GasLog"):
            assert r["issuer_source"] == refs["G01"]["url"] and r["planned_m3"] == "174000"
        else:
            assert r["issuer_source"] in ("march", "cmopt") and r["planned_m3"] == "175000"
            assert refs[r["issuer_source"]]["url"].startswith("http")
        if r["series"] == "GasLog 2016":
            card = cards[i]
            assert keys == ["arcplan"] and r["delivery_source"] == card["url"]
            assert (r["hull"], r["target1"], r["builder"]) == (card["hull"], card["target"], card["builder"])
            assert r["delivery"] == datetime.strptime(card["card_date"], "%d.%m.%y").date().isoformat()
            assert old[i]["owner"] == "GasLog" and old[i]["charterer"] == "BG Group"
        elif r["series"] == "GasLog 2017":
            assert keys == ["ig17", "ig18"] and r["delivery_source"] == "ig20"
        else:
            assert r["series"] == "CMES 2022" and r["delivery_source"] == "cmrec"
            assert keys == ["ig23", "ig24", "ig25"]
        if i in panel:
            p = panel[i]
            j, = [j for j in "123" if r["book" + j] == "ig" + p["edition"][-2:]]
            assert p["target"] == r["target" + j]
            assert p["builder"] == r["builder"] and int(p["y"]) == book_score(r, j)
    for group, expected in {
        "GasLog 2016": (4, 4, 4, 4, 4, 0),
        "GasLog 2017": (0, 0, 0, 3, 4, 0, 3),
        "CMES 2022": (3, 3, 2, 3, 1, 1, 0, 3),
    }.items():
        sample = [r for r in rows if r["series"] == group]
        print(group, "vessels", len(sample))
        counts = [sum(x) for x in zip(*(issuer_score(r) for r in sample))]
        print("  Issuer by year, by window end, inside window:", *counts)
        for j in "123":
            if sample[0]["book" + j]:
                count = sum(book_score(r, j) for r in sample)
                print(" ", sample[0]["book" + j], "by target year:", count)
                counts.append(count)
        overlaps = [sum(r["imo"] in frame for r in sample) for frame in (cards, panel)]
        print("  Reused from historical page and main panel:", *overlaps)
        assert tuple(counts + overlaps) == expected
        for r in sample:
            print(" ", r["hull"], r["imo"], r["issuer_window"],
                  *(r["target" + j] for j in "123" if r["book" + j]), "observed", r["delivery"])


def check_pdf(path, key, refs, rows):
    """Verify selected table cells against an original PDF with a registered digest."""
    import pymupdf
    assert key in ("G01", "ig17", "ig18", "ig20", "g20", "ig23", "ig24", "ig25")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == refs[key]["original_sha256"]
    with pymupdf.open(path) as doc:
        def text(page):
            return " ".join(doc[page-1].get_text().lower().split())
        n = 0
        for r in rows:
            i, h, group = r["imo"], r["hull"], r["series"]
            if key == "G01" and group.startswith("GasLog"):
                yr, q = r["issuer_window"].split("Q")
                assert re.search(r"hull no\. " + h + r"[. ]+q" + q + " " + yr + " 174,000 ", text(39))
                assert "march 25, 2015" in text(124)
            elif key == "ig20" and group.startswith("GasLog"):
                t = text(55).split(i + " ", 1)[1]
                assert t.replace(" ", "").startswith(r["vessel"].lower().replace(" ", ""))
                assert re.match(r".{0,55}174000 membrane conventional \S+ " + r["delivery"][:4], t)
            elif key == "g20" and group == "GasLog 2017":
                page = int(r["corroboration_locator"].split()[2])
                assert re.search(re.escape(r["vessel"].lower()) + r" 174,000 .{0,55}" + r["delivery"], text(page))
            elif key in [r["book" + j] for j in "123"]:
                j, = [j for j in "123" if r["book" + j] == key]
                page = int(r["book" + j + "_locator"].split()[2])
                t = text(page)
                yr = r["target" + j]
                if key == "ig17":
                    assert re.search(r"\b"+h+" gaslog .{0,24}conventional "+yr+r" 174,000 \S+ "+i, t)
                elif key == "ig18":
                    assert re.search(r"gaslog .{0,35}conventional "+yr+r" 174,000 \S+ "+i, t)
                else:
                    identifier = "unknown" if key == "ig23" and h == "G175K-3" else i
                    assert re.search(identifier+r" .{0,15}"+h.lower()+r" .{0,80}175000 x-df "+yr, t)
            else:
                continue
            n += 1
        assert n > 0
        print("PDF table checks:", key, n, "vessels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs="+", metavar="KEY=FILE")
    args = parser.parse_args()
    rows = read("vintage")
    refs = sources()
    validate(rows, refs)
    for arg in args.check or []:
        key, file = arg.split("=", 1)
        check_pdf(Path(file), key, refs, rows)
