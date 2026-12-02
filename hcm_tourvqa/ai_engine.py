import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from difflib import SequenceMatcher
from typing import Any, cast


for _stream in (sys.stdout, sys.stderr):
    try:
        cast(Any, _stream).reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass


import numpy as np
import requests
from PIL import ExifTags, Image, ImageOps

from .project_data import (
    BACKGROUND_ID, CALIBRATION_PATH, DATA_ROOT, INDEX_INFO_PATH, INDEX_META_PATH, INDEX_PATH, LANDMARK_BY_ID,
    LANDMARK_BY_NAME, LANDMARK_INDEX, LANDMARKS, LANDMARKS_PATH, META_ROOT, QA_DATA, QA_PATH, ROOT,
    UNKNOWN_LOG_PATH, ImageIndex, JsonDict, ModelPack, RagPack, Vector, normalize_text,
)
from .image_recognition import (
    CLIP_MODEL, INDEX_VIEWS, RECOG_THRESHOLD_INFO, RECOG_THRESHOLDS, RECOGNITION_CACHE_SIZE,
    RECOGNITION_CACHE_TTL, RETRIEVAL_DINO_MODEL, RETRIEVAL_MODEL_ID, cached_recognition_features,
    clear_recognition_cache, clip_image_embedding, clip_landmark_prototypes, get_clip, get_dino, index_view,
    landmark_prompts, load_image_index, open_upload, prepare_image, recognition_cache_info,
    recognition_features, recognize_from_features, recognize_open_set, reload_thresholds, retrieval_embedding,
    torch_load_help,
)
from .local_qa import (
    INTENT_RERANK_MARGIN, LOCAL_KB_ABSENT_INTENTS, PRACTICAL_ANCHOR_QUESTIONS, RAG_ALT_MIN, RAG_KEY_TYPE_CHECK,
    RAG_MODEL, RAG_SEMANTIC_MIN, RAG_STRICT_INTENTS, RAG_STRICT_MIN, TIME_SENSITIVE_INTENTS, _build_rag_corpus,
    _get_rag, answer_known, answer_known_local, answer_via_semantic_rag, is_identity_question,
    is_overview_question, local_date_answer, local_measure_answer, require_semantic_rag, rerank_intent_answer,
)
from .fast_qa_engine import (
    ALT_QUESTIONS, answer_known_fast, answer_matches_type, asked_date, detect_intent, expand_focused_answer,
    expected_answer_type, fact_matches_question, intent_candidates, is_descriptive_identity,
    mentions_asked_date, route_question,
)
from .general_knowledge_engine import (
    answer_external_landmark, answer_practical_local, detect_practical_intent, is_obviously_off_domain,
    is_realtime_question, should_external_fallback,
)
from .open_world_engine import (
    run_open_world, vlm_can_answer_questions,
)
from .recognition_core import (
    decide_batch, load_thresholds, retrieval_class_scores,
)
from .visual_qa import (
    answer_visual,
)
from .english_qa import (
    answer_english, display_name, is_english_question, mention_note, prepare as prepare_english, unknown_message,
)


__all__ = [
    "ALLOW_EXTERNAL_LOOKUP", "ALT_QUESTIONS", "analyze", "answer_external_landmark", "answer_known",
    "answer_known_fast", "answer_known_local", "answer_matches_type", "answer_practical_local",
    "answer_via_semantic_rag", "answer_visual", "apply_question_mention", "asked_date", "BACKGROUND_ID",
    "_build_rag_corpus", "cached_recognition_features", "CALIBRATION_PATH", "clear_recognition_cache",
    "clip_image_embedding", "clip_landmark_prototypes", "CLIP_MODEL", "DATA_ROOT", "decide_batch",
    "describe_unknown", "detect_intent", "detect_practical_intent", "ENABLE_OCR", "ENABLE_VLM",
    "expand_focused_answer", "expected_answer_type", "extract_gps", "extract_ocr_text",
    "fact_matches_question", "get_clip", "get_dino", "_get_rag", "ImageIndex", "INDEX_INFO_PATH",
    "INDEX_META_PATH", "INDEX_PATH", "index_view", "INDEX_VIEWS", "intent_candidates", "INTENT_RERANK_MARGIN",
    "is_descriptive_identity", "is_identity_question", "is_obviously_off_domain", "is_overview_question",
    "is_realtime_question", "JsonDict", "LANDMARK_ALIASES", "LANDMARK_BY_ID", "LANDMARK_BY_NAME",
    "LANDMARK_INDEX", "landmark_prompts", "LANDMARKS", "LANDMARKS_PATH", "load_image_index", "load_thresholds",
    "local_date_answer", "LOCAL_KB_ABSENT_INTENTS", "local_measure_answer", "_log_unknown",
    "match_known_from_text", "MENTION_TOPK", "mentions_asked_date", "META_ROOT", "ModelPack", "normalize_text",
    "open_upload", "PRACTICAL_ANCHOR_QUESTIONS", "prepare_image", "QA_DATA", "QA_PATH", "question_mentions",
    "RAG_ALT_MIN", "RAG_KEY_TYPE_CHECK", "RAG_MODEL", "RAG_SEMANTIC_MIN", "RAG_STRICT_INTENTS",
    "RAG_STRICT_MIN", "RagPack", "RECOG_THRESHOLD_INFO", "RECOG_THRESHOLDS", "recognition_cache_info",
    "RECOGNITION_CACHE_SIZE", "RECOGNITION_CACHE_TTL", "recognition_features", "recognize_from_features",
    "recognize_open_set", "reload_thresholds", "requests", "require_semantic_rag", "rerank_intent_answer", "retrieval_class_scores",
    "RETRIEVAL_DINO_MODEL", "retrieval_embedding", "RETRIEVAL_MODEL_ID", "reverse_geocode", "ROOT",
    "route_question", "run_open_world", "should_external_fallback", "SUGGESTION_COUNT", "time",
    "TIME_SENSITIVE_INTENTS", "torch_load_help", "UNKNOWN_LOG_PATH", "Vector", "vlm_can_answer_questions",
    "warmup",
]


ENABLE_OCR = os.getenv("ENABLE_OCR", "1") == "1"
ENABLE_VLM = os.getenv("ENABLE_VLM", "1") == "1"
ALLOW_EXTERNAL_LOOKUP = os.getenv("ALLOW_EXTERNAL_LOOKUP", "1") == "1"

_ocr_cache: Any = None


def warmup(log: Callable[..., object] = print) -> None:
    t = time.perf_counter()
    get_clip()
    get_dino()
    clip_landmark_prototypes()
    load_image_index()
    recognition_features(Image.new("RGB", (224, 224)))
    log(f"[khởi động] {RETRIEVAL_MODEL_ID} + index: {time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    rag = _get_rag()
    log(f"[khởi động] RAG ngữ nghĩa: {time.perf_counter() - t:.1f}s"
        + ("" if rag else " (không dùng được — thiếu sentence-transformers?)"))
    t = time.perf_counter()
    english = prepare_english()
    log(f"[khởi động] hỏi đáp tiếng Anh: {time.perf_counter() - t:.1f}s" + ("" if english else " (không dùng được)"))


def extract_ocr_text(image: Image.Image) -> JsonDict:
    if not ENABLE_OCR:
        return {"available": False, "text": "", "reason": "disabled"}

    global _ocr_cache
    try:
        easyocr: Any = importlib.import_module("easyocr")
        import torch
        if _ocr_cache is None:
            _ocr_cache = easyocr.Reader(["vi", "en"], gpu=torch.cuda.is_available())
        results = _ocr_cache.readtext(np.array(image.convert("RGB")), detail=0, paragraph=True)
        text = " ".join(str(x) for x in results).strip()
        return {"available": True, "text": text, "reason": ""}
    except Exception as exc:
        return {"available": False, "text": "", "reason": str(exc)}


def match_known_from_text(text: str) -> JsonDict | None:
    n = normalize_text(text)
    if not n:
        return None

    best: tuple[float, JsonDict | None] = (0.0, None)
    for item in LANDMARKS:
        names = [item["landmark"], item.get("english_alias", "")]
        for name in names:
            nn = normalize_text(name)
            if not nn:
                continue
            if nn in n:
                return {"item": item, "score": 1.0}
            score = SequenceMatcher(None, n, nn).ratio()
            if score > best[0]:
                best = (score, item)
    if best[0] >= 0.66:
        return {"item": best[1], "score": best[0]}
    return None


_ALIASES_PATH = META_ROOT / "landmark_aliases.json"
MENTION_TOPK = int(os.getenv("MENTION_TOPK", "5"))
SUGGESTION_COUNT = min(int(os.getenv("SUGGESTION_COUNT", "5")), MENTION_TOPK)


def _load_landmark_aliases() -> dict[str, list[str]]:
    extra: dict[str, list[str]] = {}
    if _ALIASES_PATH.exists():
        extra = json.loads(_ALIASES_PATH.read_text(encoding="utf-8")).get("aliases", {})
    out: dict[str, list[str]] = {}
    for item in LANDMARKS:
        names: list[str] = [item["landmark"], item.get("english_alias", "")] + extra.get(item["id"], [])
        out[item["id"]] = sorted({normalize_text(n) for n in names if normalize_text(n)}, key=len, reverse=True)
    return out


LANDMARK_ALIASES = _load_landmark_aliases()


def question_mentions(question: str) -> list[str]:
    q = f" {normalize_text(question)} "
    return [lid for lid, names in LANDMARK_ALIASES.items() if any(f" {n} " in q for n in names)]


def apply_question_mention(recognition: JsonDict, question: str) -> JsonDict:
    mentioned = question_mentions(question)
    top: list[str] = [t["id"] for t in recognition.get("topk", [])[:MENTION_TOPK]]
    if not mentioned or not top:
        return recognition
    if recognition["known"] and top[0] in mentioned:
        return recognition
    cands = [lid for lid in top if lid in mentioned]
    if not cands:
        return recognition
    lid = cands[0]
    new_top: list[JsonDict] = [t for t in recognition["topk"] if t["id"] == lid] + [t for t in recognition["topk"] if t["id"] != lid]
    return {
        **recognition,
        "known": True,
        "method": "question_mention",
        "score": new_top[0]["retrieval_score"] if new_top[0].get("retrieval_score") is not None else new_top[0]["score"],
        "topk": new_top,
        "image_decision": {"known": recognition["known"], "top1": top[0], "method": recognition.get("method")},
    }


def extract_gps(image: Image.Image) -> dict[str, float] | None:
    try:
        exif = image.getexif()
        if not exif:
            return None
        gps_tag = 34853
        gps_raw = exif.get_ifd(gps_tag) if hasattr(exif, "get_ifd") else exif.get(gps_tag)
        if not gps_raw:
            return None

        gps: dict[str | int, Any] = {}
        for k, v in gps_raw.items():
            gps[ExifTags.GPSTAGS.get(k, k)] = v

        def rat(x: Any) -> float:
            try:
                return float(x)
            except (TypeError, ValueError):
                return float(x.numerator) / float(x.denominator)

        def dms(value: Any) -> float:
            return rat(value[0]) + rat(value[1]) / 60.0 + rat(value[2]) / 3600.0

        lat = dms(gps["GPSLatitude"])
        lon = dms(gps["GPSLongitude"])
        lat_ref = gps.get("GPSLatitudeRef", "N")
        lon_ref = gps.get("GPSLongitudeRef", "E")
        if isinstance(lat_ref, bytes):
            lat_ref = lat_ref.decode("ascii", errors="ignore")
        if isinstance(lon_ref, bytes):
            lon_ref = lon_ref.decode("ascii", errors="ignore")
        if lat_ref == "S":
            lat = -lat
        if lon_ref == "W":
            lon = -lon
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return {"lat": lat, "lon": lon}
    except Exception:
        return None


def reverse_geocode(gps: dict[str, float] | None) -> JsonDict | None:
    if not gps or not ALLOW_EXTERNAL_LOOKUP or os.getenv("REVERSE_GEOCODE", "0") != "1":
        return None
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={
                "format": "jsonv2",
                "lat": gps["lat"],
                "lon": gps["lon"],
                "zoom": 18,
                "addressdetails": 1,
            },
            headers={"User-Agent": "HCM-TourVQA-AcademicProject/1.0"},
            timeout=8,
        )
        r.raise_for_status()
        data = r.json()
        return {
            "display_name": data.get("display_name", ""),
            "name": data.get("name", ""),
            "type": data.get("type", ""),
        }
    except (requests.RequestException, ValueError):
        return None


def _log_unknown(record: dict[str, Any]) -> None:
    if os.getenv("LOG_UNKNOWN_UPLOADS", "0") != "1":
        return
    try:
        UNKNOWN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(UNKNOWN_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def _open_world_branch(image: Image.Image, question: str, ocr_text: str, gps: dict[str, float] | None
                       ) -> tuple[JsonDict | None, JsonDict, JsonDict, JsonDict | None]:
    geo = reverse_geocode(gps)
    try:
        upright = ImageOps.exif_transpose(image)
    except Exception:
        upright = image
    open_world = run_open_world(
        image=upright,
        question=question,
        ocr_text=ocr_text,
        geo=geo,
        allow_external=ALLOW_EXTERNAL_LOOKUP,
        allow_vlm=ENABLE_VLM,
    )
    vlm_data: JsonDict = open_world.get("vlm") or {}
    vlm: JsonDict = {
        "available": bool(vlm_data.get("available")),
        "caption": vlm_data.get("visual_description", ""),
        "reason": vlm_data.get("reason", ""),
        "model": vlm_data.get("model", ""),
        "mode": vlm_data.get("mode", ""),
        "candidate_name": vlm_data.get("candidate_name", ""),
        "confidence": vlm_data.get("confidence", "low"),
    }
    wiki = open_world.get("wiki")
    external: JsonDict | None = {
        "title": wiki.get("title", ""),
        "extract": wiki.get("extract", ""),
        "lang": wiki.get("lang", ""),
    } if wiki else None
    return geo, open_world, vlm, external


def _open_world_fields(open_world: JsonDict | None, external: JsonDict | None) -> JsonDict:
    ow: JsonDict = open_world or {}
    vlm_data: JsonDict = ow.get("vlm") or {}
    candidate = ow.get("candidate_name") or (external["title"] if external else None)
    return {
        "open_world_resolved": bool(candidate),
        "landmark": candidate or "Ngoài dataset / chưa xác định",
        "district": vlm_data.get("city", ""),
        "description": (external.get("extract", "") if external else vlm_data.get("visual_description", "")),
        "answer": ow.get("answer") or (
            "Hệ thống chưa xác định được tên chính xác. "
            "Ảnh vẫn được xử lý theo chế độ open-world."
        ),
        "answer_source": ow.get("source") or "open_world_unresolved",
        "external_candidate": candidate,
        "external_wikipedia_lang": (external.get("lang") if external else None),
        "qa_focus_reason": "open_world_resolved" if candidate else "open_world_unresolved",
        "visual_answer": vlm_data.get("answer_to_question"),
        "visual_answer_source": vlm_data.get("model") if vlm_data.get("available") else None,
        "open_world_model": vlm_data.get("model", ""),
        "open_world_mode": vlm_data.get("mode", ""),
        "open_world_confidence": vlm_data.get("confidence", "low"),
        "open_world_visual_description": vlm_data.get("visual_description", ""),
        "open_world_reason": vlm_data.get("reason", ""),
    }


def describe_unknown(image: Image.Image, question: str) -> dict[str, Any]:
    started = time.perf_counter()
    gps = extract_gps(image)
    ocr = extract_ocr_text(image)
    _, open_world, _, external = _open_world_branch(image, question, ocr.get("text", ""), gps)
    fields = _open_world_fields(open_world, external)
    fields["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return fields


def analyze(image: Image.Image, question: str, defer_open_world: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    t_cv = time.perf_counter()
    view = prepare_image(image)
    recognition: JsonDict = apply_question_mention(recognize_open_set(view), question)
    cv_seconds = time.perf_counter() - t_cv

    ocr: JsonDict = {"available": False, "text": "", "reason": "not needed"}
    gps = extract_gps(image)
    geo: JsonDict | None = None
    vlm: JsonDict = {"available": False, "caption": "", "reason": "not needed"}
    external: JsonDict | None = None
    open_world: JsonDict | None = None
    open_world_pending = False
    qa_seconds = 0.0
    ans: JsonDict
    payload: JsonDict
    english = is_english_question(question)

    if not recognition["known"]:
        ocr = extract_ocr_text(image)
        ocr_match = match_known_from_text(ocr.get("text", ""))
        if ocr_match:
            place: JsonDict = ocr_match["item"]
            recognition = {
                "known": True,
                "method": "ocr_rescue",
                "score": float(ocr_match["score"]),
                "margin": None,
                "topk": [{
                    "id": place["id"],
                    "landmark": place["landmark"],
                    "score": float(ocr_match["score"]),
                }],
            }
        elif defer_open_world:
            open_world_pending = ENABLE_VLM and (vlm_can_answer_questions()
                                                 or os.getenv("SHOW_IMAGE_DESCRIPTION", "0") == "1")
        else:
            geo, open_world, vlm, external = _open_world_branch(image, question, ocr.get("text", ""), gps)

    if recognition["known"]:
        lid = recognition["topk"][0]["id"]
        place = LANDMARK_BY_ID[lid]
        t_qa = time.perf_counter()
        route_info = {"route": "english", "intent": None} if english else route_question(question)
        visual_result = answer_visual(view, question) if route_info.get("route") == "visual" else None
        if english:
            ans = answer_english(place, question)
            route_info = ans["route"]
        elif route_info.get("route") == "visual":
            if visual_result:
                ans = {
                    "answer": visual_result["answer"],
                    "answer_source": visual_result["source"],
                    "matched_question": None,
                    "retrieval_score": None,
                    "rerank_score": None,
                    "route": route_info,
                    "intent": route_info.get("intent"),
                    "evidence": [],
                    "focus_reason": "visual_vqa",
                }
            else:
                ans = {
                    "answer": (f"Câu hỏi này cần nhìn chi tiết trong ảnh (màu sắc, số lượng, người hay vật trong "
                               f"khung hình) — mình chưa trả lời được loại câu này. Bạn có thể hỏi về lịch sử, "
                               f"kiến trúc, giờ mở cửa, giá vé hoặc đường đi tới {place['landmark']}."),
                    "answer_source": "visual_qa_required",
                    "matched_question": None,
                    "retrieval_score": None,
                    "rerank_score": None,
                    "route": route_info,
                    "intent": route_info.get("intent"),
                    "evidence": [],
                    "focus_reason": "visual_route_no_model",
                }
        else:
            ans, external_intent = answer_known_local(place, question, route_info=route_info)

            if external_intent is not None:
                external_answer = answer_external_landmark(
                    place, question, intent=external_intent,
                    allow_external=ALLOW_EXTERNAL_LOOKUP,
                )

                if external_answer:
                    ans = {
                        **ans,
                        "answer": external_answer["answer"],
                        "answer_source": external_answer["answer_source"],
                        "intent": external_answer.get("intent") or external_intent,
                        "external_sources": external_answer.get("external_sources", []),
                        "focus_reason": "external_landmark_rag",
                    }
                elif external_intent in TIME_SENSITIVE_INTENTS:
                    ans = {
                        **ans,
                        "answer": (
                            f"Mình đã nhận diện đây là {place['landmark']}, nhưng chưa có nguồn "
                            "đáng tin về giá vé / giờ mở cửa của địa điểm này. Bạn nên kiểm tra "
                            "trang chính thức hoặc hỏi trực tiếp tại quầy."
                        ),
                        "answer_source": "practical_info_unavailable",
                        "intent": external_intent,
                        "focus_reason": "time_sensitive_no_verified_source",
                    }
                else:
                    ow_known = run_open_world(
                        image=image,
                        question=(
                            f"Địa điểm đã được hệ thống xác định là {place['landmark']}. "
                            f"Hãy trả lời câu hỏi sau về chính địa điểm này: {question}"
                        ),
                        ocr_text="",
                        geo=None,
                        allow_external=ALLOW_EXTERNAL_LOOKUP,
                    ) if ENABLE_VLM and vlm_can_answer_questions() else None
                    ow_answer = (ow_known or {}).get("answer", "")
                    ow_vlm: JsonDict = (ow_known or {}).get("vlm") or {}
                    if ow_answer and (ow_known or {}).get("source") != "open_world_unresolved":
                        ans = {
                            **ans,
                            "answer": ow_answer,
                            "answer_source": "known_place_vlm_fallback",
                            "intent": external_intent,
                            "visual_answer": ow_vlm.get("answer_to_question"),
                            "visual_answer_source": ow_vlm.get("model"),
                            "focus_reason": "known_place_vlm_fallback",
                        }
                    else:
                        ans = {
                            **ans,
                            "answer": (
                                f"Mình đã nhận diện đây là {place['landmark']}, nhưng nguồn dữ liệu "
                                "hiện tại chưa có thông tin đủ chắc để trả lời câu hỏi này. "
                                "Bạn có thể thử hỏi cụ thể hơn về cách tham quan, vé, thời gian mở cửa, "
                                "đường đi, lịch sử hoặc kiến trúc."
                            ),
                            "answer_source": "general_question_unresolved",
                            "intent": external_intent,
                            "focus_reason": "external_and_vlm_unresolved",
                        }
        if recognition.get("method") == "question_mention":
            img: JsonDict = recognition.get("image_decision") or {}
            if english:
                top: JsonDict | None = LANDMARK_BY_ID.get(cast(str, img.get("top1"))) if img.get("known") else None
                note = mention_note(place, display_name(top) if top else None)
            elif img.get("known"):
                other = LANDMARK_BY_ID.get(cast(str, img.get("top1")), {}).get("landmark", "")
                note = (f"(Ảnh giống {other} nhất, nhưng câu hỏi nêu tên {place['landmark']} và ảnh cũng "
                        f"khá giống nơi này, nên mình trả lời về {place['landmark']}.) ")
            else:
                note = (f"(Mình dựa vào tên {place['landmark']} trong câu hỏi — ảnh chưa đủ rõ để tự nhận "
                        f"ra, nhưng khá giống nơi này.) ")
            ans = {**ans, "answer": note + ans["answer"]}
        qa_seconds = time.perf_counter() - t_qa
        payload = {
            "known": True,
            "landmark": place["landmark"],
            "district": place.get("district", ""),
            "category_group": place.get("category_group", ""),
            "type": place.get("type", ""),
            "description": place.get("description", ""),
            "recognition_score": recognition["score"],
            "recognition_margin": recognition.get("margin"),
            "recognition_method": recognition["method"],
            "top3": recognition["topk"][:5],
            "answer": ans["answer"],
            "answer_source": ans["answer_source"],
            "matched_question": ans.get("matched_question"),
            "rag_score": ans.get("rag_score"),
            "qa_route": ans.get("route", route_info),
            "qa_retrieval_score": ans.get("retrieval_score"),
            "qa_rerank_score": ans.get("rerank_score"),
            "qa_evidence": ans.get("evidence", []),
            "external_sources": ans.get("external_sources", []),
            "qa_intent": ans.get("intent") or route_info.get("intent"),
            "qa_focus_reason": ans.get("focus_reason"),
            "visual_answer": ans.get("visual_answer"),
            "visual_answer_source": ans.get("visual_answer_source"),
            "ocr_text": ocr.get("text", ""),
            "gps_available": gps is not None,
            "external_candidate": None,
        }
    else:
        fields = _open_world_fields(open_world, external)
        if open_world_pending:
            fields.update(answer=(f"Ảnh không khớp đủ chắc với địa danh nào trong {len(LANDMARKS)} địa danh của hệ thống, "
                                  "nên chưa xác định được tên."),
                          answer_source="open_world_pending")
        vlm_data: JsonDict = (open_world or {}).get("vlm") or {}

        suggestions: list[str] = [t["landmark"] for t in cast(list[JsonDict], recognition.get("topk") or [])[:SUGGESTION_COUNT]]
        suggestion_text = ""
        if suggestions:
            suggestion_text = ("Gợi ý (chưa đủ chắc để khẳng định): ảnh giống nhất với "
                               + ", ".join(suggestions)
                               + ". Nếu đúng là một trong các địa danh này, bấm vào tên bên dưới (hoặc gõ "
                                 "tên vào câu hỏi) để hỏi lại, hoặc thử ảnh chụp rõ mặt tiền / toàn cảnh hơn.")
        answer = fields.pop("answer") + (f"\n\n{suggestion_text}" if suggestion_text else "")
        if english:
            en_answer, suggestion_text = unknown_message(len(LANDMARKS), suggestions)
            answer = en_answer + (f"\n\n{suggestion_text}" if suggestion_text else "")

        payload = {
            "known": False,
            **fields,
            "category_group": "Open-world",
            "type": "",
            "recognition_score": recognition["score"],
            "recognition_margin": recognition.get("margin"),
            "recognition_method": (
                "open_world_vlm+wikipedia" if external
                else ("open_world_vlm" if vlm_data.get("available") else recognition["method"])
            ),
            "top3": recognition["topk"][:5],
            "suggestion_count": SUGGESTION_COUNT,
            "suggestion_text": suggestion_text,
            "open_world_pending": open_world_pending,
            "answer": answer,
            "matched_question": None,
            "rag_score": None,
            "ocr_text": ocr.get("text", ""),
            "gps_available": gps is not None,
            "qa_route": route_question(question),
            "qa_retrieval_score": None,
            "qa_rerank_score": None,
            "qa_evidence": [],
            "qa_intent": route_question(question).get("intent"),
        }

        _log_unknown({
            "time": time.time(),
            "question": question,
            "recognition": recognition,
            "ocr_text": ocr.get("text", ""),
            "gps": gps,
            "geo": geo,
            "vlm_caption": vlm.get("caption", ""),
            "open_world_model": vlm_data.get("model", ""),
            "open_world_confidence": vlm_data.get("confidence", ""),
            "external_candidate": fields["external_candidate"],
        })

    payload["answer_language"] = "en" if english else "vi"
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    payload["timing"] = {
        "cv_seconds": round(cv_seconds, 3),
        "qa_seconds": round(qa_seconds, 3),
        "total_seconds": round(time.perf_counter() - started, 3),
    }
    payload["image_index_active"] = load_image_index() is not None
    payload["ocr_available"] = bool(ocr.get("available"))
    payload["vlm_enabled"] = ENABLE_VLM
    payload["external_lookup_enabled"] = ALLOW_EXTERNAL_LOOKUP
    return payload
