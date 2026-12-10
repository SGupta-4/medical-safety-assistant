"""Gradio screen for the medicine safety assistant. Run: python app.py"""
import gradio as gr

from medsafe import checks
from medsafe.db import DB_PATH, build

if not DB_PATH.exists():
    build()
con = checks.connect(DB_PATH)
NEWEST = checks.newest_alert(con)


def batch_card(brand, batch):
    if not batch:
        return "**Batch check:** no batch number found. Type it in the batch box."
    if not NEWEST:
        return "**Batch check:** quality-alert data is not loaded yet."
    hits = checks.batch_check(con, brand, batch)
    if not hits:
        return f"**Batch check:** no quality alert found for batch `{batch}` (alerts up to {NEWEST})."
    lines = [f"**Batch check: batch `{batch}` appears in {len(hits)} government quality alert(s).**"]
    for h in hits:
        unsure = "" if h["brand_score"] is not None else " (brand not confirmed: same batch number only)"
        lines.append(f"- {h['brand']} by {h['manufacturer']}: {h['reason']}. Found by {h['lab']} on {h['date']}{unsure}.")
    lines.append("One failed sample does not prove every strip is bad.")
    return "\n".join(lines)


def combo_card(med):
    if not med:
        return "**Combination check:** medicine not found. Check the name you typed."
    hits = checks.combo_check(con, med["composition"], med["name"])
    if not hits:
        return f"**Combination check:** {med['name']} is not on the ban lists this app holds."
    lines = ["**Combination check: this combination is on the government ban list.**"]
    for h in hits:
        only = f" Applies only to: {h['applies_only_to']}." if h["applies_only_to"] else ""
        lines.append(f"- {h['text']} ({h['notification']}; entry {h['sr']} of {h['list']}). Status: {h['status']}.{only}")
    return "\n".join(lines)


def check(image, brand, batch):
    note = ""
    if image is not None:
        try:
            from medsafe.models import read_strip
            text = read_strip(image)
            brand, batch = brand or text, batch or checks.extract_batch(text)
            note = f"Read from photo: `{' / '.join(text.splitlines())}`\n\n"
        except Exception as e:  # typed boxes stay usable when the photo model fails
            note = f"Could not read the photo ({e}). Type the brand and batch.\n\n"
    med = checks.find_medicine(con, brand)
    audio, explanation = None, "Medicine not found."
    if med:
        english, hindi = checks.explain(med)
        explanation = f"**{med['name']}**\n\n" + (f"{hindi}\n\n_(machine-written Hindi)_\n\n" if hindi else "") + english
        if hindi:
            from medsafe.models import speak_hindi
            audio = speak_hindi(hindi)
    footer = f"\n\n**{checks.ASK}**"
    return note + batch_card(brand, batch) + footer, combo_card(med) + footer, explanation + footer, audio


with gr.Blocks(title="Medicine safety assistant") as demo:
    gr.Markdown("# Medicine safety assistant\nTake a photo of the strip, or type the brand and batch number. "
                "This app never gives doses and never tells you to stop a medicine.")
    with gr.Tab("Check a medicine"):
        with gr.Row():
            image = gr.Image(type="pil", label="Photo of the strip")
            with gr.Column():
                brand = gr.Textbox(label="Brand name (e.g. Augmentin 625)")
                batch = gr.Textbox(label="Batch number (B.No.)")
                go = gr.Button("Check", variant="primary")
        batch_out, combo_out = gr.Markdown(), gr.Markdown()
        explain_out, audio_out = gr.Markdown(), gr.Audio(label="Listen in Hindi")
        go.click(check, [image, brand, batch], [batch_out, combo_out, explain_out, audio_out])
    with gr.Tab("Report a side effect"):
        med_in = gr.Textbox(label="Medicine")
        what = gr.Textbox(label="What happened? (Hindi, Hinglish or English)", lines=3)
        when = gr.Textbox(label="Date noticed (optional)")
        draft = gr.Textbox(label="Your draft report", lines=10)
        gr.Button("Make draft").click(checks.report_draft, [med_in, what, when], draft)
    gr.Markdown(f"Quality alerts up to {NEWEST or 'not loaded'}. Data: Medicines Watch by Oquilia (CC BY 4.0), "
                "dmedhi/indian-medicines, CDSCO ban notices.")

if __name__ == "__main__":
    demo.launch()
