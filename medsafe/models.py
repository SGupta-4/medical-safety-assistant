"""The photo reader and Hindi voice for the live app. The checks run without them."""
from functools import cache

import spaces  # before torch: on a ZeroGPU Space this lends CUDA to @spaces.GPU calls; a no-op anywhere else
import torch
from transformers import AutoProcessor, Florence2ForConditionalGeneration

OCR_MODEL = "florence-community/Florence-2-large"  # native-transformers copy of microsoft/Florence-2-large (MIT); read 36/42 test batches vs 23/42 for base, ~2x slower
TTS_MODEL = "facebook/mms-tts-hin"  # CC BY-NC 4.0: non-commercial use only
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ZeroGPU wants models put on cuda when the app starts, not inside @spaces.GPU.
processor = AutoProcessor.from_pretrained(OCR_MODEL)
ocr = Florence2ForConditionalGeneration.from_pretrained(OCR_MODEL).to(DEVICE)


@cache
def _tts():  # small enough for CPU, so it uses no GPU quota
    from transformers import AutoTokenizer, VitsModel
    return AutoTokenizer.from_pretrained(TTS_MODEL), VitsModel.from_pretrained(TTS_MODEL)


@spaces.GPU(duration=30)
def read_strip(image):
    """All text Florence-2 reads off a PIL image of a strip."""
    task = "<OCR_WITH_REGION>"  # plain <OCR> glues lines together ("DuoB.No."), which hides the batch label
    inputs = processor(text=task, images=image.convert("RGB"), return_tensors="pt").to(DEVICE)
    ids = ocr.generate(**inputs, max_new_tokens=256, num_beams=3)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    lines = processor.post_process_generation(text, task=task, image_size=image.size)[task]["labels"]
    return "\n".join(l.replace("</s>", "").strip() for l in lines)


def speak_hindi(text):
    """(sample_rate, waveform) for gr.Audio."""
    tokenizer, model = _tts()
    with torch.no_grad():
        wav = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
    return model.config.sampling_rate, wav
