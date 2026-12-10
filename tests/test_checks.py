import re

import pandas as pd
import pytest

from medsafe import checks, db

# Made-up rows for tests only; not real alerts or bans.
MEDICINES = pd.DataFrame({
    "name": ["Testocet 500 Tablet", "Fakeclav 625 Tablet", "Paramix Cold Tablet", "O2 Tablet"],
    "composition": ["Paracetamol (500mg)", "Amoxycillin (500mg) + Clavulanic Acid (125mg)",
                    "Paracetamol (325mg) + Cetirizine (5mg)", "Ofloxacin (200mg) + Ornidazole (500mg)"],
    "uses": ["Fever", "Bacterial infections", "Common cold", "Diarrhea"],
    "side_effects": ["Nausea", "Diarrhea", "Sleepiness", "Nausea"],
    "image_url": ["", "", "", ""],
})
ALERTS = pd.DataFrame({
    "brand": [None, "Other Brand", None],
    "product": ["Paracetamol Tablets IP 500mg (TESTOCET 500)", "Assay Tablets", "Testocet + Fakeclav"],
    "batch": ["TC-2401 A", "TC2401A", None],
    "manufacturer": ["Example Pharma", "Elsewhere Ltd", None],
    "reason": ["Dissolution failed", "Assay failed", "Fixed dose combination prohibited"],
    "reported_by": ["CDL Kolkata", "State lab", None],
    "date": ["2026-10", "2026-11-02", "2024-08-02"],
    "source": ["cdsco-nsq", "cdsco-nsq", "fdc-ban"],
})
BANNED = pd.DataFrame({
    "sr": [1, 2, 3],
    "text": ["Test ban 1", "Test ban 2", "Test class ban: vitamins with analgesics"],
    "notification": ["Test notice 1", "Test notice 2", "Test notice 3"],
    "date": ["2024-08-12", "2024-08-12", "1983-07-23"],
    "status": ["banned", "banned", "banned"],
    "applies_only_to": ["", "injection", ""],
    "name_must_match": ["", "injection", ""],
    "ingredients": ["Cetirizine + Paracetamol", "Amoxycillin (250mg) + Clavulanic Acid (125mg)", None],
})


@pytest.fixture
def con(tmp_path):
    MEDICINES.to_parquet(tmp_path / "m.parquet")
    ALERTS.to_csv(tmp_path / "a.csv", index=False)
    BANNED.to_csv(tmp_path / "b.csv", index=False)
    db.build(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "t.db", tmp_path / "m.parquet")
    return checks.connect(tmp_path / "t.db")


def test_norm_and_extract_batch():
    assert checks.norm("tc-2401 a") == "TC2401A"
    assert checks.extract_batch("Mfd by X  B.No. TC2401A  Exp 09/27") == "TC2401A"
    assert checks.extract_batch("Batch No: AB-77/9 MFG") == "AB-77/9"
    assert checks.extract_batch("LOT X12345") == "X12345"
    assert checks.extract_batch("no batch here") is None


def test_parse_ingredients_order_free():
    a = checks.ingredient_key("Paracetamol (500mg) + Cetirizine (5mg)")
    assert a == checks.ingredient_key("Cetirizine (5 mg) +  Paracetamol (500mg)") == "cetirizine|paracetamol"
    assert checks.parse_ingredients("Cetirizine + Paracetamol") == [("cetirizine", None), ("paracetamol", None)]


def test_batch_check(con):
    hits = checks.batch_check(con, "Testocet 500", "tc 2401-a")
    assert [h["manufacturer"] for h in hits] == ["Example Pharma"]
    assert checks.batch_check(con, "Testocet 500", "ZZ999") == []      # safe strip
    assert len(checks.batch_check(con, "", "TC2401A")) == 2            # no brand: all, unconfirmed
    assert checks.newest_alert(con) == "2026-11-02"  # the fdc-ban row is not a batch alert


def test_combo_check(con):
    assert len(checks.combo_check(con, "Paracetamol (325mg) + Cetirizine (5mg)")) == 1  # any-strength ban
    assert checks.combo_check(con, "Amoxycillin (500mg) + Clavulanic Acid (125mg)", "X Injection") == []  # strength differs
    amox = "Amoxycillin (250mg) + Clavulanic Acid (125mg)"
    assert len(checks.combo_check(con, amox, "Fakeclav 375 Injection")) == 1
    assert checks.combo_check(con, amox, "Fakeclav 375 Tablet") == []  # ban covers the injection only
    assert checks.combo_check(con, "Paracetamol (500mg)") == []
    assert checks.combo_check(con, "") == []  # class-ban row with no ingredients never matches


def test_aliases():
    assert checks.ingredient_key("Vitamin B6 (Pyridoxine) (10mg) + Thyroxine (100mcg)") == "pyridoxine|thyroxine"


def test_find_and_explain(con):
    med = checks.find_medicine(con, "testocet 500")
    assert med["name"] == "Testocet 500 Tablet"
    english, hindi = checks.explain(med)
    assert "Fever" in english and hindi == "उपयोग: बुखार।\nआम दुष्प्रभाव: जी मिचलाना।\n" + checks.ASK_HI
    assert checks.find_medicine(con, "qwertyuiop") is None
    assert checks.find_medicine(con, "Paramix 650") is None  # shares only a number
    assert checks.find_medicine(con, "Fakeclav-625")["name"] == "Fakeclav 625 Tablet"  # dash typed, space in the list


# Text as Florence-2 reads it off a strip photo: one printed line per line, with OCR misspellings.
STRIP = "TESTOCET 500\nParacetaml Tablets IP 500 mg\nEach tablet contains the stated active ingredient(s).\nB.No. TC2401A MFG. 03/2026"


def test_photo_text_finds_brand_and_alert(con):
    assert checks.find_medicine(con, STRIP)["name"] == "Testocet 500 Tablet"
    hits = checks.batch_check(con, STRIP, checks.extract_batch(STRIP))
    assert [h["manufacturer"] for h in hits] == ["Example Pharma"]  # one misspelt word no longer hides the alert
    unlisted = STRIP.replace("TESTOCET 500", "DOLO-650")
    assert checks.find_medicine(con, unlisted) is None  # not "O2 Tablet" via the shared word "tablet"


def test_report_draft_never_advises_stopping():
    text = checks.report_draft("Testocet 500", "rash on arms", "2026-12-01")
    assert "rash on arms" in text and checks.ASK in text and "stop" not in text.lower()


def test_hindi_explanation():
    terms = {"fever": "बुखार", "pain relief": "दर्द से राहत", "nausea": "जी मिचलाना", "skin rash": "त्वचा पर दाने"}
    hindi = checks.hindi_explanation(" Pain reliefTreatment of Fever", "Nausea Skin rash", terms)
    assert hindi.startswith("उपयोग: दर्द से राहत, बुखार का इलाज।\nआम दुष्प्रभाव: जी मिचलाना, त्वचा पर दाने।")
    assert checks.hindi_explanation("Treatment of Fever", "Nausea Hiccups", terms) is None  # never drop a side effect
    assert checks.hindi_explanation("Treatment of", "Nausea", terms) is None


def test_every_real_status_has_a_kind():
    statuses = set(pd.read_csv(db.DATA / "banned_fdc.csv")["status"])
    assert "unclear" not in {checks.ban_kind(s) for s in statuses}


@pytest.mark.parametrize("status, kind, headline_says_ban_list", [
    ("banned", "banned", True),
    ("quashed by Delhi High Court on 01.12.2016; Union of India appeal pending in Supreme Court (as of this list)", "quashed", False),
    ("quashed by Delhi High Court on 01.12.2016; banned again by S.O. 3401(E) dated 02.08.2024 (Gazette of India)", "banned", True),
    ("stayed by Madras High Court (as of this list)", "stayed", False),
    ("on hold: claimed as licensed before 1988, so per Supreme Court order dated 14.02.2019 still under examination "
     "by an expert committee (as of this list)", "on hold", False),
    ("suspension revoked with conditions by G.S.R. 86(E) dated 13.02.2014", "lifted", False),
    ("something new", "unclear", False),
])
def test_combo_wording_follows_status(status, kind, headline_says_ban_list):
    assert checks.ban_kind(status) == kind
    hit = {"status": status, "text": "Test ban", "notification": "Test notice", "sr": 1, "list": "Test list",
           "applies_only_to": ""}
    lines = checks.combo_lines([hit])
    assert ("on the government ban list" in lines[0]) == headline_says_ban_list
    assert lines[1].startswith("- " + checks.STATUS_TEXT[kind]) and status in lines[1]
    assert "stop" not in " ".join(lines).lower()


def test_no_dose_reaches_the_combo_card():
    rows = pd.read_csv(db.DATA / "banned_fdc.csv", dtype=str).fillna("")
    for r in rows.to_dict("records"):
        line = checks.combo_lines([{**r, "text": "T"}])[1]  # entry text names product strengths, not doses
        assert not re.search(r"\d\s*(mg|mcg|g|ml|iu)\b", line, re.I), line


def test_one_banned_entry_sets_the_headline():
    hits = [{"status": s, "text": "T", "notification": "N", "sr": 1, "list": "L", "applies_only_to": ""}
            for s in ("quashed by Delhi High Court", "banned")]
    assert "on the government ban list" in checks.combo_lines(hits)[0]


def test_use_only_ban_gets_its_own_headline():
    hit = {"status": "banned", "text": "T", "notification": "N", "sr": 1, "list": "L",
           "applies_only_to": "children below 12 years", "name_must_match": None}
    assert checks.combo_lines([hit])[0] == ("**Combination check: this medicine is on the government ban list only for: "
                                            "children below 12 years.**")
    form_checked = {**hit, "applies_only_to": "injection", "name_must_match": "injection"}  # the name already showed the form
    assert "only for" not in checks.combo_lines([form_checked])[0]
    assert "only for" not in checks.combo_lines([hit, {**hit, "applies_only_to": ""}])[0]  # a full ban wins
    assert checks.ingredient_key("Naphazoline (0.056% w/v) + Zinc (0.12% w/v)") == "naphazoline|zinc sulphate"
