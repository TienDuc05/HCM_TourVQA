
"""Optional BLIP visual QA with a small, explicit Vietnamese vocabulary."""

import importlib
import os
import re
import threading
import unicodedata
from typing import Any

from PIL import Image

ENABLE_VISUAL_QA = os.getenv("ENABLE_VISUAL_QA", "0") == "1"
MODEL = os.getenv("VISUAL_QA_MODEL", "Salesforce/blip-vqa-base")
_cache: tuple[Any, Any, str, Any] | bool | None = None  # (model, processor, device, torch); False = nạp lỗi
_model_lock = threading.Lock()


def norm(text: str | None) -> str:
    text = (text or "").lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def translate(question: str) -> str | None:
    q = norm(question)
    if re.match(r"\s*(what|how|is|are|does|do|which)\b", q):
        return question.strip()
    if "mau gi" in q or "mau nao" in q:
        subject_text = re.split(r"\b(?:truoc|ben canh|canh|gan|phia sau)\b", q, maxsplit=1)[0]
        # Bỏ dấu thì "tường" (wall) và "tượng" (statue) đều thành "tuong" — trước đây "Bức tường màu gì?" bị hỏi
        # BLIP về "the statue". Câu còn dấu quyết định; câu gõ không dấu giữ cách đoán cũ ("buc tuong" -> tượng).
        raw = unicodedata.normalize("NFC", question or "").lower()
        statue = r"\btuong\b" if "tượng" in raw else (r"(?!)" if "tường" in raw else r"\bbuc tuong\b")
        # Parts and foreground objects come before the surrounding landmark.
        subjects = [
            (r"\b(ao|ao so mi|ao thun)\b", "the person's shirt"),
            (r"\bquan (cua|nguoi|anh|chi|ong|ba)\b", "the person's trousers"),
            (r"\b(la co|co tren|co truoc)\b", "the flag"),
            (r"\b(xe may|xe gan may)\b", "the motorbike"),
            (r"\b(o to|xe hoi)\b", "the car"),
            (r"\bxe\b", "the vehicle"),
            (r"\bmai\b", "the roof"),
            (r"\bcong\b|\bcua (so|chinh|ra vao|go|sat)\b|^cua\b", "the gate or door"),
            (statue, "the statue"),
            (r"\btuong\b", "the wall"),
            (r"\b(toa nha|nha tho|cong trinh|ngoi chua)\b", "the building"),
        ]
        for pattern, subject in subjects:
            if re.search(pattern, subject_text):
                return f"What color is {subject}?"
        return None
    if "bao nhieu thap" in q or "co may thap" in q:
        return "How many towers are visible?"
    if "bao nhieu nguoi" in q or "co may nguoi" in q:
        return "How many people are visible?"
    if "bien hieu" in q or "ghi gi" in q:
        return "What text or sign is visible?"
    if "thoi tiet" in q:
        return "What is the weather like?"
    if "trong anh co gi" in q or "nhin thay gi" in q:
        return "What is visible in the image?"
    return None


def get_model() -> tuple[Any, Any, str, Any] | None:
    global _cache
    if not ENABLE_VISUAL_QA:
        return None
    with _model_lock:
        if isinstance(_cache, tuple):
            return _cache
        if _cache is False:
            return None
        try:
            # Nạp trễ (chỉ khi bật ENABLE_VISUAL_QA); kiểu Any vì khai báo kiểu của transformers chưa đầy đủ.
            torch: Any = importlib.import_module("torch")
            transformers: Any = importlib.import_module("transformers")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = transformers.BlipProcessor.from_pretrained(MODEL)
            model = transformers.BlipForQuestionAnswering.from_pretrained(MODEL)
            pack: tuple[Any, Any, str, Any] = (model.to(device).eval(), processor, device, torch)
            _cache = pack
            return pack
        except Exception as exc:
            print("[VQA] unavailable:", exc)
            _cache = False
            return None


def answer_visual(image: Image.Image, question: str) -> dict[str, str] | None:
    translated = translate(question)
    if not translated:
        return None
    pack = get_model()
    if not pack:
        return None
    model, processor, device, torch = pack
    try:
        inputs = processor(images=image.convert("RGB"), text=translated, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=20)
        return {"answer": processor.decode(output[0], skip_special_tokens=True).strip(),
                "source": "BLIP-VQA", "translated_question": translated}
    except Exception as exc:
        print("[VQA] failed:", exc)
        return None
