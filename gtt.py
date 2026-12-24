"""Recheck GTT delivery months for the panel, 2025 roster, archive and 2026 list.

python gtt.py verifies decisions from the frozen links in gtt.csv.
python gtt.py --raw-root DIRECTORY rebuilds gtt.csv from the exact GTT HTML
and IGU PDF snapshots plus the local input tables. Raw inputs are read only.

GTT gives no IMO. Use an IMO linked name and require a unique normalized
match in the supplier table, LNG carrier type, scheduled builder family,
exact scheduled capacity and no date before the schedule edition year.
GTT delivery months are retrospective checks. Never change panel labels,
resolve missing outcomes, infer an exact receipt day or supply forecast inputs.
"""
import argparse
import csv
import hashlib
import html
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GTT = "https://www.gtt.fr/fr/references-partenaires/navires-construits"
HASHES = {
    "gtt.html": "67770eb91c5d2db151d017f5822f10d8d4f1cb12f4a8d06ad53e27bc63d61671",
    "IGU_2026.pdf": "2194e8bd0d3d71c271bcddabe3cdf13bf8425cc62a1c17e7bac0d29ed1b26bc1",
}
BUILDERS = {
    "HHI": "Hyundai", "HD HHI": "Hyundai", "HD HSHI": "Hyundai",
    "HSHI": "Hyundai", "HANWHA OCEAN": "Hanwha", "SHI": "Samsung",
    "HZ": "Hudong", "JIANGNAN": "Jiangnan", "DSIC": "Dalian",
    "DALIAN": "Dalian", "STX": "STX", "MHI": "Mitsubishi",
    "MHI YOKOHAMA": "Mitsubishi", "IMABARI": "Imabari",
    "IMABARI GROUP": "Imabari", "IMABARI KOYO DOCKYARD": "Imabari",
}
RAW = ["data_row", "reported_month", "gtt_name", "gtt_type", "gtt_m3",
       "gtt_builder", "technology"]


def read(stem):
    with (HERE / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def locate(root, name):
    for path in root.rglob(name):
        if hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[name]:
            return path
    raise FileNotFoundError("Missing or altered snapshot: " + name)


def normalize(name):
    value = unicodedata.normalize("NFKD", name.upper())
    return re.sub("[^A-Z0-9]", "", value)


def supplier(path):
    text = path.read_text(encoding="utf-8")
    assert GTT in text
    table = re.search(r"<table\b.*?</table>", text, re.S)[0]
    records = defaultdict(list)
    for i, row in enumerate(re.findall(r"<tr\b.*?>(.*?)</tr>", table, re.S)):
        cells = [html.unescape(re.sub(r"<[^>]*>", "", s)).strip()
                 for s in re.findall(r"<td\b.*?>(.*?)</td>", row, re.S)]
        assert len(cells) == 6
        if not i:
            assert cells[:2] == ["DELIVERY", "SHIP NAME"]
            continue
        if normalize(cells[1]):
            records[normalize(cells[1])].append(dict(zip(RAW, [str(i)] + cells)))
    assert i == 841 and records["ALHRAITHI"][0]["data_row"] == "1"
    return records


def active_names(path):
    """Read only vessel names next to IMO numbers, before parenthetical notes."""
    import pymupdf
    names = {}
    with pymupdf.open(path) as pdf:
        for page in range(65, 78):
            words = pdf[page-1].get_text("words")
            for half in [0, 1]:
                part = [(x-half*595.275, y, s) for x, y, _, _, s, *_ in words
                        if 0 < x-half*595.275 < 590 and 82 < y < 796]
                anchors = sorted((y, s) for x, y, s in part
                                 if abs(x-40) < 5 and re.fullmatch(r"\d{7}", s))
                for j, (top, imo) in enumerate(anchors):
                    end = anchors[j+1][0]-2 if j+1 < len(anchors) else min(796, top+58)
                    tokens = sorted((round((y-top)/4), x, s) for x, y, s in part
                                    if top-2 <= y < end and 78 <= x < 149)
                    name = " ".join(s for _, _, s in tokens).split("(")[0].strip()
                    assert imo not in names
                    names[imo] = (str(page), name)
    assert len(names) == 804
    return names


def roster(names):
    owners = {(r["imo"], r["edition"]): r["owner"] for r in read("owners")}
    registry = {r["imo"]: r for r in read("registry_facts") if r["imo"]}
    extra = {"repeat", "no_id", "ambiguous"}
    for r in read("validation_panel"):
        old = r["status"] in extra
        if old and r["target"] != "2025":
            continue
        i = r["imo"] if r["status"] != "no_id" else ""
        owner = owners.get((i, r["edition"]), "")
        main = bool(r["y"] and owner and owner != "european owner")
        late = main and r["y"] == "0" and not r["active"] and not r["delivery"]
        if late:
            assert int(r["later"]) > int(r["target"])
        src = registry.get(i) if r["target"] == "2025" else None
        if src and src["indexed_search_status"] == "matched_particulars":
            # Use only the present name, never a build year.
            vessel, key, where = src["vessel_name"], "registry_facts", src["order"]
        else:
            where, vessel = names.get(i, ("", ""))
            key = "ig26" if where else ""
        yield dict(cohort="extra_2025" if old else "panel", imo=i, target=r["target"],
                   edition=r["edition"], builder=r["builder"], m3=r["m3"],
                   status=r["status"], y=r["y"], owner_sample=int(main),
                   relisted_only=int(late), vessel=vessel, name_key=key,
                   name_locator=where, reference_month="")
    for r in read("archive_links"):
        i = r["imo"]
        where, vessel = names.get(i, ("", ""))
        date = r["card_date"].split(".")
        month = "20"+date[2]+"-"+date[1] if i else ""
        yield dict(cohort="archive", imo=i, target=r["target"], edition="2014",
                   builder=r["builder"], m3=r["m3"], status="hull_"+r["hull"],
                   y=str(int(float(r["y"]))) if r["y"] else "", owner_sample=0,
                   relisted_only=0, vessel=vessel, name_key="ig26" if where else "",
                   name_locator=where, reference_month=month)
    for r in read("service_date_2026"):
        yield dict(cohort="forward", imo=r["imo"], target="2026", edition="2025",
                   builder=r["builder"], m3=r["m3"], status=r["id"],
                   y=r["annual_outcome"], owner_sample=0, relisted_only=0,
                   vessel=r["name"], name_key="service_date_2026",
                   name_locator=r["id"], reference_month=r["delivery"][:7])


def evaluate(row, entries):
    hit = entries[0] if len(entries) == 1 else dict.fromkeys(RAW, "")
    reason = "matched"
    if not row["imo"]:
        reason = "no_imo"
    elif not row["vessel"]:
        reason = "no_imo_linked_name"
    elif not entries:
        reason = "no_exact_name"
    elif len(entries) > 1:
        reason = "ambiguous_name"
    elif hit["gtt_type"] not in ("LNGC", "LNG Carrier"):
        reason = "type_differs"
    elif BUILDERS.get(hit["gtt_builder"].upper()) != row["builder"]:
        reason = "builder_differs"
    elif re.sub(r"\s+", "", hit["gtt_m3"]) != row["m3"]:
        reason = "capacity_differs"
    elif int(hit["reported_month"][-4:]) < int(row["edition"]):
        reason = "predates_edition"
    matched = reason == "matched"
    month = outcome = same = month_same = ""
    if matched:
        mm, yyyy = hit["reported_month"].split("/")
        assert 1 <= int(mm) <= 12
        month = yyyy+"-"+mm
        outcome = int(int(yyyy) <= int(row["target"]))
        if row["y"]:
            same = int(outcome == int(float(row["y"])))
        if row["reference_month"]:
            month_same = int(month == row["reference_month"])
    return dict(row, candidates=len(entries), **hit, reason=reason,
                matched=int(matched), gtt_month=month, gtt_y=outcome,
                agreement=same, month_agreement=month_same)


def run(root):
    if root:
        names = active_names(locate(root, "IGU_2026.pdf"))
        records = supplier(locate(root, "gtt.html"))
    else:
        # Replay the identity criteria on frozen candidate rows. Only the
        # original snapshots can establish completeness of the name search.
        frozen = read("gtt")
        names = {r["imo"]: (r["name_locator"], r["vessel"])
                 for r in frozen if r["name_key"] == "ig26"}
        records = {}
        for r in frozen:
            key = normalize(r["vessel"])
            if int(r["candidates"]) == 1:
                assert key == normalize(r["gtt_name"])
            records[key] = [{k: r[k] for k in RAW}] * int(r["candidates"])
    results = [evaluate(r, records.get(normalize(r["vessel"]), [])) for r in roster(names)]
    assert sum(r["owner_sample"] for r in results) == 314
    assert sum(r["relisted_only"] for r in results) == 46
    assert len(results) == 400
    assert len([r for r in results if r["target"] == "2025"]) == 91
    # Repeated listings are retained only for tracing the 2025 snapshot.
    used = [r["data_row"] for r in results if r["matched"] and r["cohort"] != "extra_2025"]
    assert len(used) == len(set(used))
    if root:
        with (HERE / "gtt.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    else:
        assert [{k: str(v) for k, v in r.items()} for r in results] == frozen
    for cohort in ["panel", "extra_2025", "archive", "forward", "owner_sample", "relisted_only"]:
        rows = [r for r in results if r["cohort"] == cohort or r.get(cohort) == 1]
        print(cohort, len(rows), "matched", sum(r["matched"] for r in rows),
              "annual agreement", Counter(r["agreement"] for r in rows if r["matched"]),
              "month agreement", Counter(r["month_agreement"] for r in rows if r["matched"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    run(parser.parse_args().raw_root)

