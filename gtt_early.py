"""Audit annual classifications against the GTT delivery month, 2018 to 2024 targets.

python gtt_early.py reruns the linkage checks and counts from gtt_early.csv.
To re-extract from the registered versions, add --gtt FILE --igu DIR --giignl DIR.
The two directories contain IGU editions 2022, 2024, 2026 and GIIGNL editions
2023 to 2026 respectively, using the source register names. An optional
--output FILE writes a fresh copy. The script does not use a network.

Data row 1 is AL HRAITHI, the first record below the GTT header. A row is
identified independently of its annual success label. A published name
from an IMO linked fleet or delivery table must identify a single GTT row.
The three builder groups must agree. Group membership does not identify a
physical yard. Dates earlier than the order book edition are left unlinked.
The strict capacity flag requires equality with the nominal order book capacity,
not the subsequent active fleet capacity. Unlinked observations have no assigned GTT outcome.
Also report each comparison restricted to the two explicit GTT labels
LNGC and LNG Carrier. The broader type set includes FSRUs and ice class
vessels. This audit allows earlier published names tied by IMO to an
active fleet or delivery entry. It does not modify the study sample.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
from pathlib import Path
import re
import unicodedata
from owner_tests import sample

ROOT = Path(__file__).resolve().parent
URL = "https://www.gtt.fr/fr/references-partenaires/navires-construits"
SHA = "67770eb91c5d2db151d017f5822f10d8d4f1cb12f4a8d06ad53e27bc63d61671"
# PDF pages, left edge of vessel name, owner, builder and capacity.
FLEETS = {"ig26": (65, 77, 83, 153, 241, 311),
          "ig24": (62, 71, 83, 160, 243, 313),
          "ig22": (53, 62, 98, 177, 242, 308)}
IDENTITY = "name_source pdf_page page_half reported_name fleet_builder fleet_m3".split()
LINK = "data_row gtt_name gtt_builder gtt_type gtt_m3 gtt_month gtt_y strict".split()
FIELDS = "imo edition target builder plan_m3 y status".split() + IDENTITY + LINK


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cohort():
    eligible = sample().dropna(subset=["y"])
    cohort = eligible[eligible.target.between(2018, 2024)]
    assert len(cohort) == cohort.imo.nunique() == 239
    return cohort


def name_key(text):
    # IGU sometimes appends hull numbers and former names in parentheses.
    return re.sub("[^A-Z0-9]", "", unicodedata.normalize("NFKD", text.partition("(")[0].upper()))


def builder(text):
    k = name_key(text)
    if k in {"HHI", "HDHHI", "HSHI", "HDHSHI", "HDHYUNDAI", "HYUNDAI", "HYUNDAIHI",
             "HYUNDAISAMHOHI", "HDHYUNDAIHI", "HDHYUNDAISAMHO",
             "HYUNDAIHEAVYINDUSTRIES", "HYUNDAISAMHOHEAVYINDUSTRIES"}:
        return "Hyundai"
    if k in {"SHI", "SAMSUNG", "SAMSUNGHI", "SAMSUNGHEAVYINDUSTRIES"}:
        return "Samsung"
    if k in {"HANWHAOCEAN", "DAEWOO", "DSME", "DSMEHANWHAOCEAN"}:
        return "Hanwha"
    if k in {"HZ", "HUDONGZHONGHUA"}:
        return "Hudong"
    if k in {"MHI", "MITSUBISHI"}:
        return "Mitsubishi"
    return k


def gtt_rows(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    body = raw.decode("utf-8-sig")
    assert URL in body
    def clean(cell):
        return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cell)).split())
    rows = [[clean(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S)]
    rows = [r for r in rows if r]
    assert len(rows) == 842 and rows[0][0] == "DELIVERY" and rows[1][1] == "AL HRAITHI"
    assert all(len(r) == 6 for r in rows)
    for n, (date, vessel, kind, size, yard, tech) in enumerate(rows[1:], 1):
        m, y = date.split("/")
        assert 1 <= int(m) <= 12
        if name_key(vessel):
            yield n, vessel, yard, kind, size.replace(" ", ""), y + "-" + m


def identifiers(igu, giignl, refs):
    import pymupdf
    import delivery_check as dc

    def checked(folder, key):
        path = folder / refs[key]["source_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == refs[key]["original_sha256"]
        return pymupdf.open(path)

    # Read the active fleet first. Ignore the adjacent appendices.
    for key, (start, end, nm, own, yard, cap) in FLEETS.items():
        with checked(igu, key) as doc:
            for p in range(start, end+1):
                words = doc[p-1].get_text("words")
                for half in (0, 1):
                    if (p, half) in {"ig26": [(65, 0)], "ig24": [(71, 1)], "ig22": [(53, 0)]}[key]:
                        continue
                    w = [(x-half*595.275, y, s) for x, y, _, _, s, *_ in words
                         if half*595.275 <= x < (half+1)*595.275 and 74 < y < 796]
                    anchors = sorted((y, s) for x, y, s in w if 30 < x < 65 and re.fullmatch(r"\d{7}", s))
                    for j, (h, imo) in enumerate(anchors):
                        stop = anchors[j+1][0]-2 if j+1 < len(anchors) else min(796, h+52)
                        row = sorted([(x, y, s) for x, y, s in w if h-2 < y < stop],
                                     key=lambda t: (round((t[1]-h)/4), t[0]))
                        def field(left, right):
                            return " ".join(s for x, y, s in row if left-3 <= x < right-3)
                        size = field(cap, cap+42).replace(",", "")
                        if size.isdigit() and field(nm, own):
                            yield imo, (key, p, half+1, field(nm, own), field(yard, cap), size)

    # Additional names from GIIGNL delivery lists. Use only its identity fields.
    for year in range(2023, 2027):
        key = "g" + str(year)[-2:]
        with checked(giignl, key) as doc:
            for p, top, bottom, shift in dc.PAGES[year]:
                pg = doc[p-1]
                ix = dc.COLUMNS[year][0]
                data = [(x0-shift, (y0+y1)/2, w) for x0, y0, _, y1, w, *_ in pg.get_text("words")]
                for rec in dc.extract(pg, year, top, bottom, shift):
                    y, = [h for x, h, word in data if abs(x-ix)<2 and word == rec.imo]
                    name = " ".join(k for _, _, k in sorted((round((h-y)/5), x, word)
                                    for x, h, word in data if 62 <= x < ix-2 and abs(h-y) < 5.2))
                    yield rec.imo, (key, p, 1+int(shift>0), name, rec.builder, str(rec.capacity))


def build(data, ids, deliveries):
    names, lookup, identities = defaultdict(list), defaultdict(list), defaultdict(set)
    for imo, rec in ids:
        names[imo].append(rec)
        identities[name_key(rec[3]), builder(rec[4])].add(imo)
    for g in deliveries:
        lookup[name_key(g[1])].append(g)
    rows = []
    for r in data.itertuples():
        row = dict.fromkeys(FIELDS, "")
        row.update(imo=r.imo, edition=r.edition, target=r.target, builder=r.builder, plan_m3=r.m3, y=int(r.y))
        status = "no_fleet_identity"
        if names[r.imo]:
            row.update(zip(IDENTITY, names[r.imo][0]))
            status = "no_unique_name"
        links = {}
        for src in names[r.imo]:
            key = name_key(src[3])
            if not key or len(lookup[key]) != 1:
                continue
            g, = lookup[key]
            if not (builder(src[4]) == builder(g[2]) == r.builder):
                status = "builder_conflict_or_missing"
                continue
            if len(identities[key, r.builder]) != 1:
                status = "ambiguous_identity"
                continue
            if int(g[5][:4]) < r.edition:
                status = "before_edition"
                continue
            links.setdefault(g[0], (src, g))
        if len(links) == 1:
            src, g = next(iter(links.values()))
            exact = int(int(g[4]) == int(r.m3))
            row.update(zip(IDENTITY, src))
            row.update(zip(LINK, (*g, int(int(g[5][:4]) <= r.target), exact)))
            status = "strict" if exact else "capacity_differs"
        elif links:
            status = "ambiguous_identity"
        row["status"] = status
        rows.append({k: str(v) for k, v in row.items()})
    return rows


def validate(rows, data, refs):
    assert len(rows) == 239 and list(rows[0]) == FIELDS
    assert len({r["imo"] for r in rows}) == len(rows)
    for row, t in zip(rows, data.itertuples()):
        assert (row["imo"], row["builder"]) == (t.imo, t.builder)
        assert tuple(int(row[x]) for x in ("edition", "target", "plan_m3", "y")) == (t.edition, t.target, t.m3, t.y)
        if row["name_source"]:
            assert row["name_source"] in refs and row["page_half"] in ("1", "2")
        if not row["data_row"]:
            assert not any(row[k] for k in LINK)
            continue
        assert name_key(row["gtt_name"]) == name_key(row["reported_name"]) != ""
        assert builder(row["gtt_builder"]) == builder(row["fleet_builder"]) == t.builder
        yr, mo = map(int, row["gtt_month"].split("-"))
        assert yr >= t.edition and 1 <= mo <= 12
        assert int(row["gtt_y"]) == int(yr <= t.target)
        assert int(row["strict"]) == int(int(row["gtt_m3"]) == t.m3)
        assert row["status"] == ("strict" if row["strict"] == "1" else "capacity_differs")
    use = [r for r in rows if r["data_row"]]
    assert len({r["data_row"] for r in use}) == len(use)
    print("2018 to 2024 targets:", len(rows), "on time:", sum(int(x["y"]) for x in rows))
    print("Link status:", dict(Counter(r["status"] for r in rows)))
    carriers = [r for r in use if r["gtt_type"] in ("LNGC", "LNG Carrier")]
    for label, obs, expected in [
            ("Carriers, exact capacity", [r for r in carriers if r["strict"] == "1"], (123,110,110,123)),
            ("Carriers, unrestricted capacity", carriers, (161,145,145,161)),
            ("All types, exact capacity", [r for r in use if r["strict"] == "1"], (128,113,113,128)),
            ("All types, unrestricted capacity", use, (176,156,155,175))]:
        counts = len(obs), sum(int(r["y"]) for r in obs), sum(int(r["gtt_y"]) for r in obs), sum(r["gtt_y"]==r["y"] for r in obs)
        print(label, "linked, panel by year, GTT by year, agreement:", *counts)
        assert counts == expected
        months = [12*(int(r["gtt_month"][:4])-int(r["target"]))+int(r["gtt_month"][5:])-12 for r in obs]
        print("  Delivered by target year end plus 0, 1, 2 and 3 months:",
              *(sum(m <= k for m in months) for k in range(4)))
        for r in obs:
            if r["gtt_y"] != r["y"]:
                print("  Disagreement:", r["imo"], r["target"], r["gtt_name"], r["gtt_month"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gtt", "igu", "giignl", "output"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    published = ROOT / "gtt_early.csv"
    data = cohort()
    refs = {r["key"]: r for r in read(ROOT / "sources.csv")}
    if any((args.gtt, args.igu, args.giignl, args.output)):
        if not (args.gtt and args.igu and args.giignl):
            parser.error("Provide --gtt, --igu and --giignl together for source checks or extraction")
        records = build(data, identifiers(args.igu, args.giignl, refs), gtt_rows(args.gtt))
        if published.exists():
            assert records == read(published), "Source extraction and distributed table differ"
    else:
        records = read(published)
    validate(records, data, refs)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
