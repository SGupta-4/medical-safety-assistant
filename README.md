---
title: Medical Safety Assistant
emoji: 📈
colorFrom: indigo
colorTo: purple
pinned: false
short_description: Check Indian medicines for failed batches and banned combos
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"  # ZeroGPU runs 3.12 or 3.10
app_file: app.py
preload_from_hub:
  - Qwen/Qwen2.5-VL-7B-Instruct
  - facebook/mms-tts-hin
---

# Medicine safety assistant

Take one photo of a medicine strip (or type the brand and batch) and get three answers:

1. **Batch check:** did this batch fail a government quality test? Which lab found it, and when?
2. **Combination check:** is this mix of ingredients on India's ban lists?
3. **What it is for:** a short explanation, in Hindi with audio once the Hindi text is generated.

A fourth tab turns a side-effect complaint (Hindi, Hinglish or English) into a draft report the person sends to PvPI themselves.

**This is not medical advice.** The app only checks public government lists, which can be incomplete or out of date.

The app never gives doses and never tells anyone to stop a medicine. Every result ends with "Show this to your pharmacist or doctor."

## Run it

```bash
pip install -r requirements.txt
python -m medsafe.db     # builds data/medsafe.db (the app also does this on first start)
python app.py            # open http://127.0.0.1:7860
python -m pytest -q      # tests
python evaluate.py       # scores the checks on tests/eval_cases.csv
```

## Data files

| File | What | Where it comes from |
| --- | --- | --- |
| `data/medicines_watch.csv` | Failed-quality (NSQ) alerts | [Medicines Watch](https://www.oquilia.com/data/medicines-watch), CC BY 4.0. Column mapping is `ALERT_COLUMNS` in `medsafe/db.py`; its fixed-dose-combination ban rows are skipped by the batch check. |
| `data/banned_fdc.csv` | Drugs banned under Section 26A, one row per combination: the CDSCO list (444 entries, up to 08.06.2017), the 2018 and 2019 entries of CDSCO's updated list (status as on 22.11.2021: 327 FDCs of 07.09.2018, S.O. 4379(E)-4706(E), and 80 of 11.01.2019, S.O. 180(E)-259(E)), the 14 FDCs banned on 02.06.2023 (S.O. 2394(E)-2407(E)), the 156 FDCs banned on 12.08.2024 (S.O. 3285(E)-3440(E)) and the 16 banned in 2026 (S.O. 3068(E)-3083(E)) | `list` says which source a row comes from. The CDSCO rows are built from CDSCO's "List of drugs prohibited for manufacture and sale" PDF and, for 2018 and 2019, its "Updated Banned Drugs List" PDF; the 2023, 2024 and 2026 rows are built from the Gazette of India notifications themselves (the 2023 copy is the one the Delhi Drugs Control Department publishes). `text` is the entry as printed; `ingredients` is the same in the medicine dataset's spelling (empty for drug classes and lifted bans, which can't be matched by ingredients); `status` keeps the PDF's footnotes (entries 96-439 were quashed by the Delhi High Court in 2016); `name_must_match` limits a form-only ban (e.g. injection) to medicines of that form; `check_note` marks entries where the PDF itself looks wrong. S.O. 4616(E) of 2018 is not in the updated list, and S.O. 3284(E) of 2024 (Etodolac + Paracetamol) is not in the file yet. |
| medicine list | 11,825 medicines: name, composition, uses, side effects | [dmedhi/indian-medicines](https://hf.co/datasets/dmedhi/indian-medicines), downloaded at build time |

## How it works

- `medsafe/checks.py`: the checks as plain functions (batch-number extraction, fuzzy brand matching with rapidfuzz, ingredient-set matching, report draft).
- `medsafe/models.py`: Qwen2.5-VL-7B reads the strip's brand and batch, MMS-TTS speaks Hindi. Qwen runs on the Space's ZeroGPU (CPU elsewhere, slowly: it needs about 16 GB of memory) and loads at start; MMS-TTS runs on CPU. Each photo uses a few seconds of the visitor's daily ZeroGPU allowance (2 minutes signed out, 5 minutes with a free account).
- `medsafe/db.py`: loads the three sources into one SQLite file.
- `app.py`: the Gradio screen.

## Results

| Part | Measure | Result |
| --- | --- | --- |
| Strip reading | Florence-2-large on 42 rendered strip images (21 clean, 21 with photo blur and glare; not real photos) | Batch read exactly 36/42; wrong medicine shown 0/42; real alerts found 13/16; about 23 s a photo on 4 CPUs |
| Strip reader comparison | Florence-2-large vs Qwen2.5-VL-7B (float16, both T4s) on the same 42 rendered strips, re-drawn on Kaggle | Batch read exactly: Florence 36/42, Qwen 42/42. Right medicine: 40/42 each (both miss "Allegra 120"). Real alerts found: Florence 13/16, Qwen 14/16 (Qwen read CEFELO-O LB's batch right but the brand match missed it). False alarms 0/26 each. About 4 s an image for Florence and 6 s for Qwen on a T4 |
| Batch check | 28 typed brand + batch cases (`python evaluate.py`): 18 real alerts, 10 safe or look-alike batches | Hits 15/18, false alarms 0/10. The 3 misses are misspelt brands ("Azitral" for Azithral); changing the brand cutoff anywhere from 60 to 100 makes no difference |
| Combination check | 24 typed brand names: 8 banned, 5 quashed bans, 11 safe or look-alike medicines | Hits 13/13, false alarms 1/11 (Letroz: letrozole is banned only for inducing ovulation, the card says so). 1 safe medicine not found ("Allegra 120" is listed as "Allegra 120mg") |
| Hindi explanation | Clarity 1-5 from 3 Hindi speakers (30 explanations) | _to fill_ |
| Side-effect detection | F1 on held-back 20% | _to fill_ |

These numbers come from typed and rendered cases picked by hand, not from real phone photos or real users, so real-world results will likely be lower.

**Ban check on the medicine list:** of the 11,825 medicines in dmedhi/indian-medicines (uploaded Dec 2024), 53 contain a combination banned outright by the August 2024 Gazette notifications (S.O. 3285(E) to 3440(E)), and 106 more contain a combination whose 2016 ban was quashed by the Delhi High Court. 32 of those were banned again in 2018, and the app now shows them as banned. A hand check of all 53 found no false matches (3 eye drops count only if the dataset's "Zinc" is zinc sulphate, as the ban says). Products are counted as listed in the dataset, not as on sale today. A further 31 nimesulide and letrozole products match bans that cover only some patients or uses; the app says so and they are not counted.

## Limits

- One failed sample does not prove every strip in a batch is bad.
- The check is only as fresh as the newest alert file; the app shows its date.
- Ingredient spellings must match the medicine dataset's; `ALIASES` in `medsafe/checks.py` covers the known variants.
- Class bans ("vitamins with analgesics", "analgin with any other drug") are listed but not checked automatically.
- MMS-TTS Hindi is CC BY-NC 4.0: non-commercial use only.

## Data credits

Quality alerts: Medicines Watch by Oquilia (CC BY 4.0). Medicine list: dmedhi/indian-medicines. Ban lists: CDSCO and the Gazette of India.
