"""The photo reader and Hindi voice for the live app. The checks run without them."""
import json
import re
from functools import cache

import spaces  # before torch: on a ZeroGPU Space this lends CUDA to @spaces.GPU calls; a no-op anywhere else
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from medsafe.checks import extract_batch, norm

OCR_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"  # Apache 2.0; read 42/42 test batches vs 36/42 for Florence-2-large (README)
TTS_MODEL = "facebook/mms-tts-hin"  # CC BY-NC 4.0: non-commercial use only
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROMPT = ("This is the back of an Indian medicine strip. Reply with JSON only, like "
          '{"brand": "...", "batch": "...", "expiry": "...", "ingredients": ["..."]}. '
          "Copy the batch number exactly as printed, character by character. Use null for anything you cannot see.")

# ZeroGPU wants models put on cuda when the app starts, not inside @spaces.GPU.
# max_pixels caps a 12 MP phone photo at ~1 MP (1,280 image tokens); every test strip was already under it.
processor = AutoProcessor.from_pretrained(OCR_MODEL, max_pixels=1280 * 28 * 28)  # the documented size= form is ignored here (transformers 5.27)
ocr = AutoModelForImageTextToText.from_pretrained(OCR_MODEL, dtype=torch.bfloat16).to(DEVICE).eval()


@cache
def _tts():  # small enough for CPU, so it uses no GPU quota
    from transformers import AutoTokenizer, VitsModel
    return AutoTokenizer.from_pretrained(TTS_MODEL), VitsModel.from_pretrained(TTS_MODEL)


@spaces.GPU(duration=30)
def read_strip(image):
    """Brand and batch Qwen2.5-VL reads off a PIL image of a strip, one per line ('B.No. ...'), as app.check expects."""
    msgs = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        ids = ocr.generate(**inputs, max_new_tokens=200, do_sample=False)
    raw = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        got = {}
    batch = str(got.get("batch") or "")
    batch = extract_batch(batch) or batch or extract_batch(raw)  # drops a copied label: "B.No. DD21007" -> "DD21007"
    # norm: extract_batch stops at a space, and batch matching ignores spaces and dashes anyway.
    return "\n".join(filter(None, [str(got.get("brand") or ""), batch and f"B.No. {norm(batch)}"]))


def speak_hindi(text):
    """(sample_rate, waveform) for gr.Audio."""
    tokenizer, model = _tts()
    with torch.no_grad():
        wav = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
    return model.config.sampling_rate, wav
