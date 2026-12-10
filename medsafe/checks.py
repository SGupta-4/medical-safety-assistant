"""The safety checks as plain functions, so any screen (Gradio, Streamlit) can call them."""
import re
import sqlite3
from datetime import date

from rapidfuzz import fuzz, process, utils

ASK = "Show this to your pharmacist or doctor."

BATCH_RE = re.compile(r"\b(?:B\.?\s*No|Batch(?:\s*No)?|Lot(?:\s*No)?)\s*\.?\s*[:\-]?\s*(?=[A-Z\-/]*\d)([A-Z0-9][A-Z0-9\-/]{2,})", re.I)
PART_RE = re.compile(r"^(.*?)\s*\(([^)]*)\)\s*$")
# Dataset names with brackets, slashes or a second spelling -> the plain name the ban list uses.
ALIASES = {
    "vitamin b6 (pyridoxine)": "pyridoxine", "thiamine(vitamin b1)": "thiamine",
    "clioquinol (iodochlorhydroxyquin)": "clioquinol", "lidocaine/lignocaine": "lidocaine",
    "methylcobalamin/mecobalamin": "methylcobalamin", "milk of magnesia": "magnesium hydroxide",
    "zinc sulfate": "zinc sulphate", "zinc sulphate monohydrate": "zinc sulphate",
    "zinc": "zinc sulphate",  # the dataset drops the salt; eye drops listed as "Zinc" match 2024 bans that say Zinc Sulphate
}


def norm(text):
    """Capital letters only, no spaces, dashes or dots: 'b-23 07a' -> 'B2307A'."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def extract_batch(text):
    """Pull the batch number out of text read from a strip ('B.No. ABC123' -> 'ABC123')."""
    m = BATCH_RE.search(text or "")
    return m.group(1) if m else None


def parse_ingredients(composition):
    """'Paracetamol (500mg) + Cetirizine (5mg)' -> [('cetirizine', '5mg'), ('paracetamol', '500mg')].
    Strength is None when not given."""
    out = []
    for part in str(composition).split("+"):
        part = " ".join(part.split())
        if not part:
            continue
        m = PART_RE.match(part)
        name, strength = (m.group(1), m.group(2).replace(" ", "").lower()) if m else (part, None)
        # shortcut: only the spelling variants in ALIASES match; extend it when a new ban list adds names.
        out.append((ALIASES.get(name.lower(), name.lower()), strength))
    return sorted(out)


def ingredient_key(composition):
    """Order-free key for a combination: 'cetirizine|paracetamol'."""
    return "|".join(name for name, _ in parse_ingredients(composition))


def connect(db_path):
    con = sqlite3.connect(db_path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def newest_alert(con):
    return con.execute("SELECT MAX(date) FROM alerts").fetchone()[0]


def batch_check(con, brand, batch, min_score=90):
    """Failed-quality alerts with this exact batch and a brand close to the one given.
    Without a brand, every alert with that batch is returned and marked unconfirmed."""
    if not batch:
        return []
    rows = con.execute("SELECT * FROM alerts WHERE batch_norm = ?", (norm(batch),)).fetchall()
    hits = []
    for r in rows:
        # token_set_ratio finds a short brand inside a long product name: 1728/1728 real alert rows vs 1568 for WRatio.
        # Photo text: score each line alone, so one misspelt word elsewhere on the strip can't hide the alert.
        score = max(fuzz.token_set_ratio(b, str(r["brand"]), processor=utils.default_process)
                    for b in brand.splitlines()) if brand else None
        if score is None or score >= min_score:
            hits.append({**dict(r), "brand_score": score})
    return hits


def combo_check(con, composition, name=""):
    """Ban entries whose combination matches these ingredients (and strengths, where the ban names them).
    A ban limited to one form (e.g. injection) matches only when the medicine name shows that form."""
    mine = parse_ingredients(composition)
    rows = con.execute("SELECT * FROM banned WHERE ingredient_key = ?",
                       ("|".join(n for n, _ in mine),)).fetchall()
    hits = []
    for r in rows:
        banned = parse_ingredients(r["ingredients"])
        form = r["name_must_match"]
        if form and not re.search(form, name, re.I):
            continue
        if all(s is None or s == m for (_, s), (_, m) in zip(banned, mine)):
            hits.append(dict(r))
    return hits


# Plain words for each kind of ban-list status; the list's own status text is shown after it.
STATUS_TEXT = {
    "banned": "Banned by the government.",
    "quashed": "A court quashed this ban.",
    "stayed": "A court stayed this ban.",
    "on hold": "This ban is on hold while it is reviewed.",
    "lifted": "This ban was lifted, with conditions.",
    "unclear": "Status not clear in this app's list.",
}


def ban_kind(status):
    """Sort a ban-list status into one of the STATUS_TEXT keys."""
    s = str(status).lower()
    if s == "banned" or "banned again" in s:
        return "banned"
    for kind in ("quashed", "stayed", "on hold"):
        if kind in s:
            return kind
    return "lifted" if "revoked" in s else "unclear"


# A clause of a status that names an amount, e.g. ", max 300 mg a day". The app never shows doses.
DOSE_CLAUSE = re.compile(r"[,;]?[^,;:]*\d\s*(?:mg|mcg|g|ml|iu)\b[^,;]*", re.I)


def use_only(hit):
    """A ban limited to a use or group of people the app can't see, e.g. nimesulide for 'children below 12 years'."""
    only = hit["applies_only_to"] or ""
    return bool(only) and not hit.get("name_must_match") and not only.startswith("named example")


def combo_lines(hits):
    """Markdown lines for combo_check hits. Only entries still marked banned get the 'ban list' headline."""
    banned = [h for h in hits if ban_kind(h["status"]) == "banned"]
    if any(not use_only(h) for h in banned):
        lines = ["**Combination check: this combination is on the government ban list.**"]
    elif banned:
        lines = [f"**Combination check: this medicine is on the government ban list only for: "
                 f"{'; '.join(h['applies_only_to'] for h in banned)}.**"]
    else:
        lines = ["**Combination check: this combination was named in a government ban notice, but the list this app "
                 "holds does not show that ban in force (details below). Newer court orders or notices may be missing.**"]
    for h in hits:
        only = f" Applies only to: {h['applies_only_to']}." if h["applies_only_to"] else ""
        status = DOSE_CLAUSE.sub("", h["status"])
        if status != h["status"]:
            status += " (the notice also sets a dose limit, not shown here)"
        lines.append(f"- {STATUS_TEXT[ban_kind(h['status'])]} {h['text']} ({h['notification']}; entry {h['sr']} "
                     f"of {h['list']}). Status: {status}.{only}")
    return lines


def find_medicine(con, text, min_score=85):
    """Best medicine-name match for typed text or text read off a strip (one line at a time), or None.
    min_score 85: any strip line with the word 'tablet' scores 80 against short names like 'O2 Tablet'."""
    names = [r[0] for r in con.execute("SELECT name FROM medicines")]
    best = None
    for line in (text or "").splitlines():
        # token_set_ratio: 'dolo 650' scored 85 against 'Algina 650 Tablet' with WRatio, 67 here.
        m = process.extractOne(line, names, scorer=fuzz.token_set_ratio, processor=utils.default_process, score_cutoff=min_score)
        if m and (not best or m[1] > best[1]):
            best = m
    if not best:
        return None
    return dict(con.execute("SELECT * FROM medicines WHERE name = ?", (best[0],)).fetchone())


ASK_HI = "यह जानकारी अपने फार्मासिस्ट या डॉक्टर को दिखाएँ।"
HI_PREFIX = {"treatment and prevention of": "{} का इलाज और बचाव", "treatment of": "{} का इलाज",
             "prevention of": "{} से बचाव"}


def _hindi_terms(text, terms):
    """Dataset text glued from 1mg terms ('Treatment of FeverTreatment of Cough') -> Hindi terms, longest
    match first. None when any word is not in the glossary, so nothing is silently left out."""
    words = re.sub(r"(?<=[a-z)])(?=[A-Z])", " ", str(text)).lower().split()
    out, prefix, i = [], None, 0
    while i < len(words):
        for n in range(min(len(words) - i, 12), 0, -1):
            key = " ".join(words[i:i + n])
            if key in HI_PREFIX and not prefix:
                prefix = HI_PREFIX[key]
                break
            if key in terms:
                out.append(prefix.format(terms[key]) if prefix else terms[key])
                prefix = None
                break
        else:
            return None
        i += n
    return out if out and not prefix else None


def hindi_explanation(uses, side_effects, terms):
    """Hindi from the glossary (data/hindi_terms.csv), or None if a term is missing. No doses."""
    used, effects = _hindi_terms(uses, terms), _hindi_terms(side_effects, terms)
    if not used or not effects:
        return None
    return f"उपयोग: {', '.join(dict.fromkeys(used))}।\nआम दुष्प्रभाव: {', '.join(dict.fromkeys(effects))}।\n{ASK_HI}"


def explain(med):
    """Short English lines from the dataset, and the Hindi text when the glossary covers every term."""
    english = f"{med['name']} contains {' '.join(med['composition'].split())}.\nUsed for: {med['uses']}.\nCommon side effects: {med['side_effects']}."
    return english, med.get("hindi")


def report_draft(medicine, what_happened, when=None):
    """A draft the person sends to the national side-effect programme (PvPI) themselves."""
    return (
        "Suspected side effect report (draft)\n"
        f"Medicine: {medicine or 'not known'}\n"
        f"What happened: {what_happened}\n"
        f"Date noticed: {when or date.today().isoformat()}\n\n"
        "Send this using the PvPI consumer form (https://www.ipc.gov.in), "
        "or call the PvPI helpline 1800-180-3024.\n" + ASK
    )
