"""Verify the retrospective Arctic LNG 2 evidence supplement.

Run python ice_check.py offline. With --raw-root PATH, additionally verify
saved files under PATH (optional inputs, see ice_sources.csv). Public
documents with no hash were checked via the indicated online passages.
The programme count covers November 2026. Blank handover dates do not
distinguish paused work, replacement plans, cancellation or later completion.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
from html import unescape

HERE = Path(__file__).resolve().parent

# Yermakov (I03), table 2 in printed order. Row number plus 40 gives the
# Zvezda hull number in rows 1 to 15. The final six orders are at Hanwha.
PROJECT = (
    "9904546", "9904675", "9904687", "9904699", "9904704", "9918779",
    "9918781", "9918793", "9918808", "9918810", "9918822", "9918834",
    "9918846", "9918858", "9918860", "9918004", "9918028", "9918016",
    "9918030", "9918042", "9918054",
)
# Rosneft's handover months (I04), FCDO's later IMO match (I05)
# and the exhaustive two-ship count through November 2026 (I06).
DELIVERED = {"9904546": "2025-12", "9904704": "2026-06"}


def read(filename):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def raw_checks(root, refs, rows):
    import pymupdf
    wanted = {r["sha256_if_saved"]: k for k, r in refs.items() if r["sha256_if_saved"]}
    docs = {}
    for p in root.rglob("r7_ice_*"):
        if not p.is_file():
            continue
        b = p.read_bytes()
        k = wanted.get(hashlib.sha256(b).hexdigest())
        if not k:
            continue
        if p.suffix == ".pdf":
            with pymupdf.open(p) as doc:
                text = " ".join(page.get_text() for page in doc)
        else:
            text = unescape(re.sub("<[^>]+>", " ", b.decode("utf-8", "replace")))
        docs[k] = " ".join(text.split())
    assert set(docs) == set(wanted.values()), "Missing or changed source files"
    months = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
    for r in rows:
        i = r["order_and_table_row"]
        y, m, d = map(int, r["listed_contract_term_end"].split("-"))
        contract = f"Срок контракта N {i} - до {d} {months[m-1]} {y}"
        assert f'заводской номер {r["hull"]} (далее - судно N {i},' in docs["I01"]
        assert f'Сумма контракта N {i} - {r["listed_contract_usd"]} долларов США' in docs["I01"]
        assert contract in docs["I01"]
    assert "14 судов-газовозов" in docs["I02"]
    for imo, name in (("9904546", "ALEKSEY KOSYGIN"), ("9904704", "KONSTANTIN POSIET"),
                      ("9904675", "PYOTR STOLYPIN")):
        assert f"{imo} ({name})" in docs["I05"]
    for item in ("as of November 2026", "only two vessels", "Aleksey Kosygin in December 2025",
                 "Konstantin Posiet in June 2026", "remaining 10"):
        assert item in docs["I06"]
    assert "suspended production" in docs["I07"]
    assert "принимают в эксплуатацию" in docs["I08"]
    assert "номерами 043 и 044" in docs["I09"]
    print(f"Verified {len(docs)} saved primary and supporting sources.")


def run(raw_root=None):
    rows = read("ice_status.csv")
    refs = {r["key"]: r for r in read("ice_sources.csv")}
    owners = {r["imo"]: r for r in read("owners.csv")}
    selected = {i for i in PROJECT[1:15] if i in owners}
    assert len(rows) == len(selected) == 12 and selected == {r["imo"] for r in rows}
    assert set(PROJECT).intersection(owners) == set(PROJECT).difference({"9918822", "9918834"})
    assert len(DELIVERED) == 2 and set(DELIVERED) <= set(PROJECT[:5])
    for r in rows:
        imo = r["imo"]
        row = PROJECT.index(imo) + 1
        owner = owners[imo]
        assert int(r["target"]) == int(owner["edition"]) + 1
        assert owner["source"] == r["schedule_key"] and owner["pdf_page"] == r["schedule_page"]
        assert owner["reported_owner"] == "Smart LNG"
        assert owner["reported_vessel"].endswith(r["hull"])
        assert row == int(r["order_and_table_row"]) == int(r["hull"]) - 40
        assert set(r["source_keys"].split()) <= set(refs)
        assert r["delivery_month"] == DELIVERED.get(imo, "")
        cutoff = r["target"] + "-12"
        assert cutoff < r["as_of"] == "2026-11"
        hit = imo in DELIVERED and DELIVERED[imo] <= cutoff
        assert int(r["delivered_by_year_end"]) == int(hit) == 0
        assert int(r["term_after_schedule_year"]) == int(r["listed_contract_term_end"][:7] > cutoff)
    assert sum(int(r["term_after_schedule_year"]) for r in rows) == 11
    if raw_root:
        raw_checks(raw_root, refs, rows)
    print("Zvezda follow-up: 12 annual misses, one later handover month, 11 dates unavailable.")
    print("Original project in the schedule: 13 at Zvezda plus six at Hanwha.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    run(parser.parse_args().raw_root)

