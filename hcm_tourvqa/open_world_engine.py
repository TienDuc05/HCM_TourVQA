import importlib
import json
import os
import re
import threading
import unicodedata
from typing import Any

import requests
from PIL import Image

from .fast_qa_engine import (LANDMARKS, Place, answer_matches_type, detect_intent, expected_answer_type,
                            fact_matches_question)

VLMPack = tuple[Any, Any, Any, str, str]

OPEN_WORLD_ENABLED = os.getenv("OPEN_WORLD_ENABLED", "1") == "1"
OPEN_WORLD_MODE = os.getenv("OPEN_WORLD_MODE", "auto").strip().lower()
OPEN_WORLD_GPU_MODEL = os.getenv("OPEN_WORLD_GPU_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
OPEN_WORLD_CPU_MODEL = os.getenv("OPEN_WORLD_CPU_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct")
OPEN_WORLD_MAX_TOKENS = int(os.getenv("OPEN_WORLD_MAX_TOKENS", "160"))
OPEN_WORLD_LIGHT_IMAGE = int(os.getenv("OPEN_WORLD_LIGHT_IMAGE", "512"))
OPEN_WORLD_LIGHT_TOKENS = int(os.getenv("OPEN_WORLD_LIGHT_TOKENS", "60"))
WIKI_LANGS = tuple(s.strip() for s in os.getenv("WIKI_LANGS", "vi").split(",") if s.strip())
LIGHT_PROMPT = ("Describe the place in this photo in one short sentence: the type of "
                "building or place, its style and notable features.")

_model_cache: dict[tuple[str, str], VLMPack] = {}
_model_lock = threading.Lock()


def _norm(s: str | None) -> str:
    s = (s or "").lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _choose_model() -> tuple[str | None, str]:
    torch: Any = importlib.import_module("torch")
    if OPEN_WORLD_MODE == "off":
        return None, "off"
    if OPEN_WORLD_MODE == "strong":
        return OPEN_WORLD_GPU_MODEL, "strong"
    if OPEN_WORLD_MODE == "light":
        return OPEN_WORLD_CPU_MODEL, "light"
    if torch.cuda.is_available():
        return OPEN_WORLD_GPU_MODEL, "strong"
    return OPEN_WORLD_CPU_MODEL, "light"


def vlm_can_answer_questions() -> bool:
    if not OPEN_WORLD_ENABLED:
        return False
    try:
        return _choose_model()[1] == "strong"
    except (ImportError, OSError):
        return False


def _load_model() -> VLMPack | None:
    with _model_lock:
        return _load_model_unlocked()


def preload_model() -> None:
    try:
        _load_model()
    except Exception as exc:
        print(f"[OPEN-WORLD] chưa nạp trước được VLM: {exc}")


def _load_model_unlocked() -> VLMPack | None:
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")

    model_name, mode = _choose_model()
    if not model_name:
        return None

    key = (model_name, "cuda" if torch.cuda.is_available() else "cpu")
    if key in _model_cache:
        return _model_cache[key]

    print(f"[OPEN-WORLD] loading {model_name} ({mode}) ...")
    processor = transformers.AutoProcessor.from_pretrained(model_name)

    model_cls: Any = None
    errors: list[str] = []

    candidates: list[str]
    if "SmolVLM" in model_name:
        candidates = [
            "SmolVLMForConditionalGeneration",
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
        ]
    elif "Qwen3-VL" in model_name or "Qwen3VL" in model_name:
        candidates = [
            "Qwen3VLForConditionalGeneration",
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
        ]
    else:
        candidates = [
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
        ]

    for cls_name in candidates:
        try:
            cls = getattr(transformers, cls_name)
            model_cls = cls
            break
        except AttributeError as exc:
            errors.append(f"{cls_name}: {exc}")

    if model_cls is None:
        raise RuntimeError(
            "Không tìm thấy model class tương thích trong transformers. "
            + " | ".join(errors[-3:])
        )

    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs.update({
            "torch_dtype": "auto",
            "device_map": "auto",
        })
    else:
        kwargs.update({
            "torch_dtype": torch.float32,
        })

    try:
        model = model_cls.from_pretrained(model_name, **kwargs)
    except TypeError:
        dtype_value = kwargs.pop("torch_dtype", None)
        if dtype_value is not None:
            kwargs["dtype"] = dtype_value
        model = model_cls.from_pretrained(model_name, **kwargs)

    if not torch.cuda.is_available():
        model.to("cpu")

    model.eval()
    if mode == "light" and hasattr(getattr(processor, "image_processor", None), "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    print(f"[OPEN-WORLD] model class: {model.__class__.__name__}")
    pack: VLMPack = (model, processor, torch, model_name, mode)
    _model_cache[key] = pack
    return pack


def _json_from_text(text: str | None) -> dict[str, Any]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except ValueError:
        return {}


def _run_vlm(image: Image.Image, question: str) -> dict[str, Any]:
    if not OPEN_WORLD_ENABLED:
        return {"available": False, "reason": "disabled"}

    try:
        pack = _load_model()
        if not pack:
            return {"available": False, "reason": "mode_off"}

        model, processor, torch, model_name, mode = pack
        light = mode == "light"
        img = image.convert("RGB").copy()
        side = OPEN_WORLD_LIGHT_IMAGE if light else 1024
        img.thumbnail((side, side), Image.Resampling.LANCZOS)

        prompt = LIGHT_PROMPT if light else f"""
You are identifying a real-world place or landmark from a tourist photograph.
The image may be OUTSIDE the project's known Ho Chi Minh City dataset.

Do not force it into a known class.
Identify the most likely real-world place if visually recognizable.
The user's Vietnamese question is: {question}

Return JSON only with these keys:
candidate_name: most likely proper name, or empty string if impossible
city: city if reasonably known, else empty
country: country if reasonably known, else empty
confidence: one of high, medium, low
visual_description: one short factual visual description
answer_to_question: answer in Vietnamese in 3 to 5 concise sentences. The first sentence must directly answer the user's exact question. The remaining sentences may add only relevant visual or landmark context; if uncertain say so clearly

Do not invent a precise name when the image is generic.
""".strip()

        messages: list[dict[str, Any]] = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }]

        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            messages2: list[dict[str, Any]] = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }]
            chat = processor.apply_chat_template(
                messages2,
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = processor(text=chat, images=[img], return_tensors="pt")

        try:
            inputs = inputs.to(model.device)
        except Exception:
            inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        try:
            inputs.pop("token_type_ids", None)
        except Exception:
            pass

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=OPEN_WORLD_LIGHT_TOKENS if light else OPEN_WORLD_MAX_TOKENS,
                do_sample=False,
            )

        generated = output[0][input_len:]
        try:
            text = processor.decode(generated, skip_special_tokens=True).strip()
        except Exception:
            text = processor.batch_decode(
                generated.unsqueeze(0),
                skip_special_tokens=True,
            )[0].strip()
        data: dict[str, Any] = _json_from_text(text)
        if light:
            data = {"visual_description": text.strip().splitlines()[0].strip() if text.strip() else "",
                    "confidence": "low"}

        candidate = str(data.get("candidate_name") or "").strip()
        if _norm(candidate) in {"unknown", "unknown landmark", "khong ro", "khong xac dinh", "none"}:
            candidate = ""

        return {
            "available": True,
            "model": model_name,
            "mode": mode,
            "candidate_name": candidate,
            "city": str(data.get("city") or "").strip(),
            "country": str(data.get("country") or "").strip(),
            "confidence": str(data.get("confidence") or "low").strip().lower(),
            "visual_description": str(data.get("visual_description") or "").strip(),
            "answer_to_question": str(data.get("answer_to_question") or "").strip(),
            "raw": text[:1200],
            "reason": "",
        }
    except Exception as exc:
        return {
            "available": False,
            "candidate_name": "",
            "confidence": "low",
            "reason": str(exc),
        }


def _wiki_api(lang: str) -> str:
    return f"https://{lang}.wikipedia.org/w/api.php"


def _wiki_search(query: str | None, lang: str = "vi", limit: int = 5) -> list[str]:
    query = re.sub(r"\s+", " ", (query or "")).strip()[:140]
    if len(query) < 3:
        return []
    try:
        r = requests.get(
            _wiki_api(lang),
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "utf8": 1,
                "srlimit": limit,
            },
            headers={"User-Agent": "HCM-TourVQA-AcademicProject/2.0"},
            timeout=10,
        )
        r.raise_for_status()
        hits: list[dict[str, Any]] = r.json().get("query", {}).get("search", [])
        return [x.get("title", "") for x in hits if x.get("title")]
    except (requests.RequestException, ValueError):
        return []


def _wiki_extract(title: str, lang: str = "vi") -> dict[str, str] | None:
    if not title:
        return None
    try:
        r = requests.get(
            _wiki_api(lang),
            params={
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "titles": title,
                "format": "json",
                "utf8": 1,
            },
            headers={"User-Agent": "HCM-TourVQA-AcademicProject/2.0"},
            timeout=10,
        )
        r.raise_for_status()
        pages: dict[str, dict[str, Any]] = r.json().get("query", {}).get("pages", {})
        info: dict[str, Any] = next(iter(pages.values())) if pages else {}
        extract: str = (info.get("extract") or "").strip()
        if not extract:
            return None
        return {"title": info.get("title") or title, "extract": extract[:3000], "lang": lang}
    except (requests.RequestException, ValueError):
        return None


def _wiki_matches_candidate(candidate: str, page: dict[str, Any] | None, city: str = "") -> bool:
    if not candidate or not page:
        return False
    from .general_knowledge_engine import is_about_place

    nc = _norm(candidate)
    title: str = page.get("title", "")
    nt = _norm(title)
    location_names: dict[str, tuple[str, ...]] = {
        "hcm": ("saigon", "sai gon", "ho chi minh"),
        "hanoi": ("hanoi", "ha noi"),
        "paris": ("paris",),
    }
    intended = nc + " " + _norm(city)
    intended_locations = {k for k, names in location_names.items() if any(n in intended for n in names)}
    title_locations = {k for k, names in location_names.items() if any(n in nt for n in names)}
    if intended_locations and title_locations and intended_locations.isdisjoint(title_locations):
        return False

    for place in LANDMARKS:
        names = (place.get("landmark", ""), place.get("english_alias", ""))
        if any(_norm(name) == nc for name in names if name):
            return is_about_place(place, title)
    unlisted: Place = {"landmark": candidate}
    return is_about_place(unlisted, title)


def _find_wikipedia(candidate: str, city: str = "", country: str = "",
                    fallback_query: str = "") -> dict[str, str] | None:
    queries: list[str] = []
    if candidate:
        queries.extend([
            " ".join(x for x in [candidate, city, country] if x),
            candidate,
        ])
    if fallback_query:
        queries.append(fallback_query)

    seen: set[str] = set()
    for query in queries:
        nq = _norm(query)
        if not nq or nq in seen:
            continue
        seen.add(nq)
        for lang in WIKI_LANGS:
            hits = _wiki_search(query, lang=lang, limit=4)
            for title in hits[:3]:
                if not _wiki_matches_candidate(candidate or fallback_query, {"title": title}, city):
                    continue
                page = _wiki_extract(title, lang=lang)
                if page and _wiki_matches_candidate(candidate or fallback_query, page, city):
                    return page
    return None


INTENT_HINTS: dict[str, list[str]] = {
    "location": ["located", "location", "city", "district", "country", "nằm", "tọa lạc", "quận", "thành phố"],
    "construction_date": ["built", "constructed", "completed", "opened", "founded", "year", "xây", "khởi công", "hoàn thành", "năm"],
    "architecture_style": ["architecture", "architectural", "style", "gothic", "roman", "baroque", "kiến trúc", "phong cách"],
    "architect": ["architect", "designed by", "kiến trúc sư", "thiết kế"],
    "historical_event": ["history", "historical", "event", "lịch sử", "sự kiện"],
    "height": ["height", "metre", "meter", "cao", "mét"],
    "floor_count": ["floor", "storey", "story", "tầng"],
    "function": ["used", "function", "purpose", "dùng", "chức năng"],
}


def _sentences(text: str | None) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text or "") if len(x.strip()) > 20]


def _answer_from_wiki(page: dict[str, str] | None, question: str, candidate: str) -> str | None:
    if not page:
        return None

    title, extract = page["title"], page["extract"]
    intent = detect_intent(question)
    atype = expected_answer_type(question)
    sents = [sent for sent in _sentences(extract)
             if answer_matches_type(sent, atype)
             and fact_matches_question(question, "", sent, {"landmark": title})]

    if not sents:
        return f"Khả năng cao đây là {title}." if intent == "identity" else None

    if intent == "identity":
        intro = " ".join(sents[:2])
        return (f"Khả năng cao đây là {title}. " + intro)[:1400]

    if intent in {"description", "general", "history"}:
        return " ".join(sents[:3])[:1400]

    hints = INTENT_HINTS.get(intent, [])
    nq = _norm(question)
    qwords = set(nq.split())

    ranked: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sents):
        ns = _norm(sent)
        hint_score = sum(1 for h in hints if _norm(h) in ns)
        overlap = len(qwords & set(ns.split()))
        score = hint_score * 3 + overlap
        ranked.append((score, idx, sent))

    ranked.sort(reverse=True, key=lambda x: x[0])
    if ranked and ranked[0][0] > 0:
        _, best_idx, best_sent = ranked[0]

        context: list[str] = []
        for idx in [best_idx + 1, best_idx - 1, best_idx + 2]:
            if 0 <= idx < len(sents):
                sent = sents[idx]
                if sent != best_sent and sent not in context:
                    context.append(sent)
            if len(context) >= 2:
                break
        return " ".join([best_sent] + context)[:1400]

    return None


def run_open_world(image: Image.Image, question: str, ocr_text: str = "", geo: dict[str, Any] | None = None,
                   allow_external: bool = True, allow_vlm: bool = True) -> dict[str, Any]:
    vlm: dict[str, Any] = (_run_vlm(image, question) if allow_vlm else
                           {"available": False, "reason": "disabled", "confidence": "low"})

    candidate: str = vlm.get("candidate_name", "") if vlm else ""
    city: str = vlm.get("city", "") if vlm else ""
    country: str = vlm.get("country", "") if vlm else ""
    confidence = str((vlm or {}).get("confidence", "low")).strip().lower()
    trusted_candidate = bool(candidate and confidence in {"medium", "high"})
    trusted_vlm_answer = trusted_candidate
    if not trusted_candidate:
        candidate = ""

    geo_name = ""
    if geo:
        geo_name = (geo.get("name") or geo.get("display_name") or "").strip()
        if not candidate and geo.get("name"):
            candidate = geo.get("name", "").strip()
            trusted_candidate = bool(candidate)

    fallback_query = ""
    if ocr_text:
        fallback_query = ocr_text
    elif geo_name:
        fallback_query = geo_name

    wiki = _find_wikipedia(candidate, city, country, fallback_query) if allow_external else None

    resolved_name: str = wiki["title"] if wiki else candidate
    answer = _answer_from_wiki(wiki, question, resolved_name) if wiki else None
    source = "open_world_vlm_wikipedia" if wiki else "open_world_vlm"

    if not answer and trusted_vlm_answer:
        answer = (vlm.get("answer_to_question") or "").strip()

    if not answer and resolved_name:
        answer = f"Ứng viên có khả năng nhất là {resolved_name}."

    if not answer and vlm.get("visual_description"):
        answer = (
            "Ảnh không khớp đủ chắc với danh sách địa danh của hệ thống, "
            "nên chưa xác định được tên. Mô tả hình ảnh tự động (tiếng Anh): "
            + vlm["visual_description"]
        )
        source = "open_world_visual_description"

    if not answer:
        answer = (
            "Hệ thống chưa xác định được tên chính xác. "
            "Ảnh vẫn được giữ ở chế độ open-world thay vì ép vào một lớp trong dataset."
        )
        source = "open_world_unresolved"

    return {
        "candidate_name": resolved_name or "",
        "answer": answer,
        "source": source,
        "wiki": wiki,
        "vlm": vlm,
        "external_resolved": bool(wiki or resolved_name),
    }

