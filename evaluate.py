"""Score the batch and combination checks on typed test cases with known answers (tests/eval_cases.csv).
Makes the same calls app.check makes for a typed brand and batch. Run: python evaluate.py"""
import csv
from pathlib import Path

from medsafe import checks
from medsafe.db import DB_PATH, build

CASES = Path(__file__).parent / "tests" / "eval_cases.csv"


def answer(con, case, brand_cutoff, name_cutoff):
    """What the app says for one case: (answer, medicine name found)."""
    if case["check"] == "batch":
        return ("alert" if checks.batch_check(con, case["brand"], case["batch"], brand_cutoff) else "none"), ""
    med = checks.find_medicine(con, case["brand"], name_cutoff)
    hits = checks.combo_check(con, med["composition"], med["name"]) if med else []
    if not hits:
        return "none", med["name"] if med else ""
    # combo_lines gives the "ban list" headline when any entry is still banned
    kind = "banned" if any(checks.ban_kind(h["status"]) == "banned" for h in hits) else "not_in_force"
    return kind, med["name"]


def score(con, cases, brand_cutoff=90, name_cutoff=85):
    """Counts per check: hit, miss, false alarm, right 'no', wrong medicine; plus the failing cases."""
    counts = {c: dict.fromkeys(["hit", "miss", "false alarm", "right no", "wrong medicine"], 0) for c in ("batch", "combo")}
    bad = []
    for case in cases:
        got, med = answer(con, case, brand_cutoff, name_cutoff)
        n, want = counts[case["check"]], case["expect"]
        n["hit" if got == want != "none" else "right no" if got == want else
          "miss" if got == "none" else "false alarm" if want == "none" else "miss"] += 1
        if case["medicine"] and med != case["medicine"]:
            n["wrong medicine"] += 1
        if got != want or (case["medicine"] and med != case["medicine"]):
            bad.append(f"{case['check']}: '{case['brand']}' {case['batch']} expected {want}, got {got}"
                       f"{f' via {med!r}' if case['check'] == 'combo' else ''} ({case['why']})")
    return counts, bad


if __name__ == "__main__":
    if not DB_PATH.exists():
        build()
    con = checks.connect(DB_PATH)
    cases = list(csv.DictReader(open(CASES, encoding="utf-8")))
    counts, bad = score(con, cases)
    print(f"{len(cases)} typed cases. Default cutoffs: brand 90 (batch check), medicine name 85.")
    for check, n in counts.items():
        print(f"  {check}: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    print("Cases the app got wrong:" if bad else "No wrong answers.", *bad, sep="\n  ")
    print("\nBatch check by brand cutoff:")
    for cut in (60, 70, 80, 85, 90, 95, 100):
        n = score(con, [c for c in cases if c["check"] == "batch"], brand_cutoff=cut)[0]["batch"]
        print(f"  {cut}: hits {n['hit']}, misses {n['miss']}, false alarms {n['false alarm']}")
    print("Combination check by medicine-name cutoff:")
    for cut in (70, 75, 80, 85, 90, 95):
        n = score(con, [c for c in cases if c["check"] == "combo"], name_cutoff=cut)[0]["combo"]
        print(f"  {cut}: hits {n['hit']}, misses {n['miss']}, false alarms {n['false alarm']}, wrong medicine {n['wrong medicine']}")
