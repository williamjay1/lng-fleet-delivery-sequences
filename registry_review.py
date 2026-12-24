"""Compare indexed build years with status at the end of 2025.

Functions used by owner_late.py to read registry_facts.csv.
Only the Python standard library is needed. The input records the results
of public web searches by IMO on 15 December 2026. Links identify the
indexed pages. The script starts from the extracted fields. It performs
no live queries. Indexed fields may change or share underlying sources.

The 2024 IGU order book defines the cohort. The original classification
uses delivery records through 2025 (by) or a later date in the 2026 order
book (open). Missing means no IMO. Unlinked means no original outcome.
VF denotes VesselFinder, SP Sea Project and MVT MarineVesselTraffic.
Matched VF entries have an IMO and LNG tanker designation in particulars.
SP identifies LNG carriers in the two additional matches. Expected years
and a yard number used as a name are excluded. Build year and commercial
delivery are distinct events. This check revisits the same cohort.
"""

import csv
from collections import Counter


def check(condition, message):
    if not condition:
        raise ValueError(message)


def build_year(row, expanded):
    imo = row["imo"]
    status = row["indexed_search_status"]
    vf, sp, mvt = (row[k + "_url"] for k in ("vf", "sp", "mvt"))
    detail = "Review source fields for order " + row["order"]
    if status in ("no_imo", "no_usable_result"):
        check((not imo) == (status == "no_imo"), detail)
        check(not any((vf, sp, mvt, row["vf_year"], row["sp_year"], row["mvt_year"])), detail)
        return None
    check(imo and row["vessel_name"], detail)
    if status in ("matched_particulars", "hull_label"):
        check(vf == "https://www.vesselfinder.com/vessels/details/" + imo, detail)
        check(row["vf_year"] == row["vf_description_year"] and not (sp or mvt), detail)
        check((row["vessel_name"] == "HYUNDAI SAMHO 8177") == (status == "hull_label"), detail)
        return int(row["vf_year"]) if status == "matched_particulars" else None
    check(not vf and mvt.startswith("https://www.marinevesseltraffic.com/"), detail)
    check("/" + imo + "/" in mvt and row["mvt_year"].isdigit(), detail)
    if status == "expected_only":
        check(not sp and row["mvt_expected"] == "true", detail)
        return None
    check(status == "two_sources" and row["mvt_expected"] == "false", detail)
    check(sp.startswith("https://www.seaproject.live/vessel/" + imo + "/"), detail)
    check(row["sp_year"] == row["mvt_year"], detail)
    return int(row["sp_year"]) if expanded else None


