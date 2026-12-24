"""Trace reported shipowners and charterers on the original 2014 order page.

Offline: python owner_archive.py
Source check: python owner_archive.py --source PATH/TO/LWS2014_33.html
Rebuild: add --output NEW_FILE.csv to the source check. A new copy requires
a new filename. No download occurs. Only Python's standard library is needed.

This is an exploratory regrouping after inspection of the original results.
A shared printed name does not establish a common building contract, beneficial
owner, service obligation, substitution right or group of exercised options.
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import html
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SITES = ("Ulsan", "Samho", "Samsung", "STX")
SIZES = (22, 12, 36, 4)
FIELDS = "site line hull imo target builder owner charterer y owner_status charter_status source printed_page".split()
PAGE_SHA = "ec6dbd541619373d64d75c3ac870c88c14ba50c92b421bdb2bf5dc895c356b6b"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def page_register():
    row, = [r for r in read(ROOT / "sources.csv") if r["key"] == "arcplan"]
    assert row["source_file"] == "LWS2014_33.html" and "p. 29" in row["locator"]
    assert row["original_sha256"] == PAGE_SHA
    return row


def decode(raw):
    """Recover columns in page order, retaining the non-eligible row positions."""
    assert hashlib.sha256(raw).hexdigest() == PAGE_SHA
    text = raw.decode("utf-8-sig")
    body = text.split("<!-- start of text -->", 1)[1].split("<!-- end of text -->")[0]
    flat = " ".join(html.unescape(html.unescape(re.sub(r"<[^>]+>", " ", body))).split())
    assert "LNG CARRIERS ON ORDER (AS AT 1 MARCH 2014)" in flat and flat.endswith(" 29")
    text = flat.split("delivery charterer ", 1)[1].split(" containment ", 1)[0]
    first, rest = text.split("Hyundai Samho Heavy Industries (HSHI), Samho-Myun, Korea ")
    second, rest = rest.split("Samsung Heavy Industries (SHI), Geoje, Korea ")
    third, rest = rest.split("STX Offshore & Shipbuilding, Jinhae, Korea ")
    fourth, names = rest.split("Colbun/AES ")
    # Owner and capacity columns for the first two sites are adjacent. Keep
    # Polaris at the position of its unnumbered row with no stated capacity.
    tokens = first.split("(continued) ", 1)[1].split()
    hulls = [tokens[:22], second.split()[:12], None, fourth.split()[:4]]
    years = [tokens[-22:], second.split()[-12:], fourth.split()[-40:-4], fourth.split()[-4:]]

    def owner_cells(seq):
        matches = list(re.finditer(r"(.+?) (\d{3},\d{3}m3|–)(?: |$)", " ".join(seq)))
        assert matches and matches[-1].end() == len(" ".join(seq))
        rows = [(m[1], m[2].replace("m3", "").replace(",", "")) for m in matches]
        assert all(not re.search(r"\d", label) for label, _ in rows)
        return rows

    top = owner_cells(tokens[22:-22])
    assert len(top) == 34 and top[21] == ("Polaris", "–")
    left, right = third.split(" 2076 ")
    hulls[2] = left.split()[:26] + ["2076"] + right.split()[:9]
    samsung = owner_cells(left.split()[26:]) + owner_cells(right.split()[9:])
    # The last unnumbered 2018 Samsung entry and four STX records are interleaved
    # in the accessible text. Do not assign owners or transcribe capacities there.
    assert len(samsung) == 35 and hulls[2][-1] == "–" and years[2][-1] == "2018"
    owners = [top[:22], top[22:], samsung + [("", "")], [("", "")] * 4]
    # The charterer column is a separate run of 74 cells in page order.
    labels = r"Colbun/AES|_|–|Oman LNG|Brunei LNG|Nigeria LNG|Petronas|Stream|Petronet|Korea Electric|BG Group|Shell Prelude|Shell|Chevron|GNL del Este|Total|Gazprom"
    names = "Colbun/AES " + names
    charterers = re.findall(labels, names)
    assert " ".join(charterers) == names and len(charterers) == sum(SIZES)
    out = {}
    offset = 0
    for s, n, hs, ys, oo in zip(SITES, SIZES, hulls, years, owners):
        assert len(hs) == len(ys) == len(oo) == n
        for line, (hull, target, (owner, size)) in enumerate(zip(hs, ys, oo), 1):
            charterer = charterers[offset + line - 1]
            if target not in ("2015", "2016") or hull == "–":
                continue
            assert s == "STX" or int(size) >= 145000
            out[(s, str(line))] = (hull, target, size, owner, "" if charterer in ("–", "_") else charterer)
        offset += n
    assert len(out) == 39
    return out


def reconstruct(cols, links):
    out = []
    assert set(cols) == {(l["site"], l["line"]) for l in links}
    for l in links:
        h, t, size, o, c = cols[l["site"], l["line"]]
        assert h == l["hull"] and t == l["target"]
        assert l["site"] == "STX" or size == l["m3"]
        row = {k: l[k] for k in ("site", "line", "hull", "imo", "target", "builder")}
        row.update(owner=o, charterer=c, y=l["y"].split(".")[0],
                   owner_status="printed" if o else "uncertain_alignment",
                   charter_status="printed" if c else "not_named", source="arcplan", printed_page="29")
        out.append(row)
    return out


def validate(rows, links):
    assert len(rows) == len(links) == 39 and list(rows[0]) == FIELDS
    assert len({(r["site"], r["hull"]) for r in rows}) == 39
    assert len({r["imo"] for r in rows if r["imo"]}) == 38
    assert Counter(r["y"] for r in rows) == Counter(l["y"].split(".")[0] for l in links)
    assert {(r["site"], r["hull"]) for r in rows if not r["owner"]} == {("STX", "1913"), ("STX", "1670")}
    for r, l in zip(rows, links):
        assert all(l[k] == r[k] for k in ("site", "line", "hull", "imo", "target", "builder"))
        assert r["source"] == "arcplan" and r["printed_page"] == "29"
        assert r["owner_status"] == ("printed" if r["owner"] else "uncertain_alignment")
        assert r["charter_status"] == ("printed" if r["charterer"] else "not_named")
        if not r["imo"]:
            assert r["hull"] == "2724" and r["site"] == "Ulsan" and r["y"] == l["y"] == ""
            continue
        assert r["imo"] == l["card_imo"]
        day = l["card_date"]
        if day.startswith("."):
            assert r["hull"] == "2044"
            day = "01" + day  # Only the year is used.
        yr = datetime.strptime(day, "%d.%m.%y").year
        assert yr == float(l["delivery_year"])
        assert int(r["y"]) == int(yr <= int(r["target"])) == float(l["y"])
    use = [r for r in rows if r["owner"] and r["imo"]]
    assert len(use) == 36
    groups = defaultdict(list)
    for r in use:
        groups[(r["site"], r["target"], r["owner"])].append(r)
    four = {k: "".join(r["y"] for r in a) for k, a in groups.items() if len(a) >= 4}
    assert four == {("Samho", "2016", "Maran Gas"): "1110",
                    ("Samsung", "2016", "GasLog"): "1111",
                    ("Samsung", "2015", "Bonny Gas Transport"): "1100"}
    print("Page 29: 39 plans, 38 linked outcomes, 36 linked to unambiguous owner labels.")
    print("Owner, site and year:", len(groups), "groups;", sum(len(v) >= 2 for v in groups.values()), "repeated.")
    for key, outcomes in four.items():
        print(key, outcomes, "charterers", [r["charterer"] or "(unnamed)" for r in groups[key]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the archived order page.")
    parser.add_argument("--output", type=Path, help="New CSV path, only with --source.")
    args = parser.parse_args()
    if args.output and not args.source:
        parser.error("--output requires --source")
    page_register()
    links = read(ROOT / "archive_links.csv")
    published = ROOT / "owner_archive.csv"
    if args.source:
        records = reconstruct(decode(args.source.read_bytes()), links)
        if published.exists():
            assert records == read(published), "Source extraction and distributed data differ"
    else:
        records = read(published)
    validate(records, links)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

