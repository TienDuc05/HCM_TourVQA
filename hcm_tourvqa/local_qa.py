import importlib
import os
import re
import sys
import threading
from collections import OrderedDict
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from .fast_qa_engine import (
    ALT_QUESTIONS, answer_known_fast, answer_matches_type, asked_date, content_tokens, detect_intent,
    expand_focused_answer, expected_answer_type, fact_matches_question, intent_candidates,
    is_descriptive_identity, mentions_asked_date, name_answer_supported, norm, route_question, unsupported_tokens,
)
from .general_knowledge_engine import (
    answer_practical_local, detect_practical_intent, is_obviously_off_domain, is_realtime_question,
    should_external_fallback,
)
from .project_data import LANDMARK_BY_NAME, LANDMARKS, QA_DATA, JsonDict, RagPack, normalize_text


RAG_MODEL = os.getenv(
    "RAG_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

RAG_SEMANTIC_MIN = float(os.getenv("RAG_SEMANTIC_MIN", "0.45"))
RAG_STRICT_MIN = float(os.getenv("RAG_STRICT_MIN", "0.70"))
RAG_ALT_MIN = float(os.getenv("RAG_ALT_MIN", "0.50"))
RAG_KEY_TYPE_CHECK = os.getenv("RAG_KEY_TYPE_CHECK", "time")
RAG_STRICT_INTENTS = {"architect", "builders", "height", "length", "floor_count", "deity", "protector",
                      "river", "street", "observation_deck"}
TIME_SENSITIVE_INTENTS = {"ticket", "opening_hours"}
LOCAL_KB_ABSENT_INTENTS = TIME_SENSITIVE_INTENTS | {"facilities", "rules", "services"}

SEM_SUPPORT_MIN = float(os.getenv("QA_SEM_SUPPORT_MIN", "0.20"))
SEM_UNSUPPORTED_MIN = float(os.getenv("QA_SEM_UNSUPPORTED_MIN", "2"))
SEM_MARGIN_MIN = float(os.getenv("QA_SEM_MARGIN_MIN", "0.10"))
SEM_KEY_SUPPORT_MIN = float(os.getenv("QA_SEM_KEY_SUPPORT_MIN", "0.50"))
LEX_SEMANTIC_MIN = float(os.getenv("QA_LEX_SEMANTIC_MIN", "0.65"))


_rag_cache: RagPack | Literal[False] | None = None
RAG_LOAD_ERROR: str | None = None
_rag_corpus_cache: list[JsonDict] | None = None
_question_cache: OrderedDict[str, npt.NDArray[np.float32]] = OrderedDict()
_question_cache_model: Any = None
_question_cache_lock = threading.Lock()
QUESTION_CACHE_SIZE = 256


PRACTICAL_ANCHOR_QUESTIONS = {
    "ticket": ["Giá vé vào cửa là bao nhiêu?", "Mua vé ở đâu?", "Vào cổng có mất phí không?"],
    "opening_hours": ["Mấy giờ thì mở cửa?", "Buổi tối đóng cửa lúc mấy giờ?", "Cuối tuần có mở cửa không?"],
    "transport": ["Đi đến đây bằng phương tiện gì?", "Có tuyến xe buýt nào đi qua đây không?"],
    "directions": ["Đường đi đến đây như thế nào?", "Chỉ đường giúp tôi tới chỗ này."],
    "facilities": ["Có chỗ gửi xe máy không?", "Nhà vệ sinh nằm ở đâu?", "Có thang máy không?", "Có wifi không?"],
    "rules": ["Có được phép chụp ảnh không?", "Có quy định gì về trang phục không?", "Có được mang đồ ăn vào không?"],
    "nearby": ["Gần đây có quán ăn nào ngon không?", "Xung quanh đây còn chỗ nào để đi chơi?"],
    "visit": ["Nên đi tham quan vào lúc nào trong ngày?", "Tham quan hết khoảng bao lâu?"],
    "access": ["Làm thế nào để lên đài quan sát?"],
}


def _build_rag_corpus() -> list[JsonDict]:
    global _rag_corpus_cache
    if _rag_corpus_cache is not None:
        return _rag_corpus_cache

    docs: list[JsonDict] = []
    for item in LANDMARKS:
        text = (
            f"{item['landmark']}. "
            f"Vị trí: {item.get('district','')}. "
            f"Loại: {item.get('category_group','')} {item.get('type','')}. "
            f"{item.get('description','')}"
        )
        docs.append({
            "landmark_id": item["id"],
            "kind": "description",
            "text": text,
            "embed_text": text,
            "answer": item.get("description", ""),
            "source": "landmarks.json",
        })

    for qa in QA_DATA:
        item = LANDMARK_BY_NAME.get(qa.get("landmark", ""))
        if not item:
            continue
        docs.append({
            "landmark_id": item["id"],
            "kind": "qa",
            "text": f"Câu hỏi: {qa.get('question','')} Trả lời: {qa.get('answer','')}",
            "embed_text": qa.get("question", ""),
            "answer": qa.get("answer", ""),
            "source": "vqa_dataset.json",
            "question": qa.get("question", ""),
            "keys": [qa.get("question", "")] + ALT_QUESTIONS.get(qa.get("id", ""), []),
            "identity": is_identity_question(qa.get("question", "")),
            "intents": {detect_intent(k) for k in [qa.get("question", "")] + ALT_QUESTIONS.get(qa.get("id", ""), [])},
            "key_type": expected_answer_type(qa.get("question", "")),
        })
        base = docs[-1]
        for alt in ALT_QUESTIONS.get(qa.get("id", ""), []):
            docs.append({**base, "embed_text": alt, "alt": True, "key_type": expected_answer_type(alt),
                         "identity": base["identity"] or is_identity_question(alt)})

    for intent, questions in PRACTICAL_ANCHOR_QUESTIONS.items():
        for q in questions:
            docs.append({
                "landmark_id": None,
                "kind": "practical_anchor",
                "text": q,
                "embed_text": q,
                "answer": "",
                "intent": intent,
            })

    _rag_corpus_cache = docs
    return docs


def _get_rag() -> RagPack | Literal[False]:
    global _rag_cache, RAG_LOAD_ERROR
    if _rag_cache is not None:
        return _rag_cache

    try:
        st: Any = importlib.import_module("sentence_transformers")
        model = st.SentenceTransformer(RAG_MODEL)
        docs = _build_rag_corpus()
        texts = [d["embed_text"] for d in docs]
        embeddings: npt.NDArray[np.float32] = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        _rag_cache = (model, docs, embeddings)
    except Exception as exc:
        _rag_cache = False
        RAG_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        print(f"[hỏi đáp] CẢNH BÁO: không nạp được tìm kiếm ngữ nghĩa ({RAG_MODEL}) — {RAG_LOAD_ERROR}",
              file=sys.stderr)
    return _rag_cache


def require_semantic_rag() -> None:
    if not _get_rag():
        raise SystemExit("Không nạp được tìm kiếm ngữ nghĩa nên không đo hỏi đáp: "
                         f"{RAG_LOAD_ERROR}. Số đo lúc này sẽ thiếu hẳn một tầng trả lời.")


def _question_embedding(model: Any, question: str) -> npt.NDArray[np.float32]:
    global _question_cache_model
    with _question_cache_lock:
        if model is not _question_cache_model:
            _question_cache.clear()
            _question_cache_model = model
        hit = _question_cache.get(question)
        if hit is not None:
            _question_cache.move_to_end(question)
            return hit
    emb: npt.NDArray[np.float32] = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0].astype(np.float32)
    with _question_cache_lock:
        if model is _question_cache_model:
            _question_cache[question] = emb
            while len(_question_cache) > QUESTION_CACHE_SIZE:
                _question_cache.popitem(last=False)
    return emb


def _place_name_tokens(place: JsonDict) -> frozenset[str]:
    return frozenset(normalize_text(place.get("landmark", "")).split())


def _key_overlap(key: str, question: str, skip: frozenset[str]) -> float:
    wanted = content_tokens(key, skip)
    return 1.0 - len(unsupported_tokens(key, question, skip)) / len(wanted) if wanted else 0.0


def semantic_agreement(place: JsonDict, question: str, matched_question: str | None) -> float | None:
    rag = _get_rag()
    if not rag or not matched_question:
        return None
    model, docs, embeddings = rag
    idx = [i for i, d in enumerate(docs)
           if d["kind"] == "qa" and d["landmark_id"] == place["id"] and d.get("question") == matched_question]
    if not idx:
        return None
    return float((embeddings[idx] @ _question_embedding(model, question)).max())


_IDENTITY_Q_RE = re.compile(
    r"^(day|cho nay|noi nay|dia diem nay|cong trinh nay|toa nha nay|ngoi nha nay"
    r"|dia diem trong anh|cong trinh trong anh|toa nha trong anh)"
    r" (la|ten la|ten goi la)( \w+){0,4} (nao|dau|gi)( vay| a| the)?$"
    r"|\bten (cua )?(cong trinh|dia danh|dia diem|noi|cho|toa nha)( nay| trong (anh|hinh))\b"
)


def is_identity_question(question: str) -> bool:
    q = normalize_text(question)
    return bool(_IDENTITY_Q_RE.search(q)) or is_descriptive_identity(q)


def answer_via_semantic_rag(place: JsonDict, question: str) -> JsonDict | None:
    rag = _get_rag()
    if not rag:
        return None
    model, docs, embeddings = rag

    allow_identity = is_identity_question(question)
    atype = expected_answer_type(question)
    idxs = [
        i for i, d in enumerate(docs)
        if (d["kind"] == "practical_anchor"
            or (d["landmark_id"] == place["id"]
                and answer_matches_type(d.get("answer", ""), atype)
                and fact_matches_question(question, d.get("question", ""), d.get("answer", ""), place)))
        and (allow_identity or not d.get("identity"))
    ]
    if not any(docs[i]["landmark_id"] == place["id"] for i in idxs):
        return None

    q_emb = _question_embedding(model, question)
    sims = embeddings[idxs] @ q_emb
    alt_mask = np.array([bool(docs[i].get("alt")) for i in idxs])
    sims = np.where(alt_mask & (sims < RAG_ALT_MIN), -1.0, sims)
    if RAG_KEY_TYPE_CHECK != "off":
        kt = [docs[i].get("key_type") for i in idxs]
        bad = np.array([t is not None and t != atype and (RAG_KEY_TYPE_CHECK == "all" or t == "time") for t in kt])
        sims = np.where(bad, -1.0, sims)
    best_local = int(np.argmax(sims))
    best_idx = idxs[best_local]
    best_score = float(sims[best_local])

    if best_score < RAG_SEMANTIC_MIN or docs[best_idx]["kind"] == "practical_anchor":
        return None

    doc = docs[best_idx]
    row_of = [docs[i].get("question") if docs[i]["kind"] == "qa" else docs[i]["kind"] for i in idxs]
    runner_up = max((float(s) for s, r in zip(sims, row_of) if r != row_of[best_local]), default=0.0)
    margin = round(best_score - max(runner_up, 0.0), 4)
    skip = _place_name_tokens(place)
    if doc["kind"] == "qa":
        keys: list[str] = doc.get("keys") or [doc.get("question", ""), doc.get("embed_text", "")]
        evidence = " ".join(keys) + " " + str(doc.get("answer", ""))
        key_support = round(max((_key_overlap(k, question, skip) for k in keys), default=0.0), 4)
    else:
        evidence = str(doc.get("text") or doc.get("answer", ""))
        key_support = 0.0
    wanted = content_tokens(question, skip)
    missing = unsupported_tokens(question, evidence, skip)
    support = round(1.0 - len(missing) / len(wanted), 4) if wanted else 1.0
    identity_answer = allow_identity and bool(doc.get("identity"))
    off_topic = support < SEM_SUPPORT_MIN and len(missing) >= SEM_UNSUPPORTED_MIN
    not_distinct = margin < SEM_MARGIN_MIN and key_support < SEM_KEY_SUPPORT_MIN
    if not identity_answer and (off_topic or not_distinct):
        return None
    return {
        "answer": doc["answer"],
        "answer_source": "semantic_rag_local",
        "matched_question": doc.get("question"),
        "rag_score": round(best_score, 4),
        "rag_margin": margin,
        "support": support,
        "unsupported": len(missing),
        "key_support": key_support,
        "identity_answer": identity_answer,
        "intents": doc.get("intents") or set(),
    }


def answer_known(place: JsonDict, question: str, route_info: JsonDict | None = None) -> JsonDict:
    return rerank_intent_answer(place, question, answer_known_fast(place, question, route_info=route_info))


INTENT_RERANK_MARGIN = float(os.getenv("INTENT_RERANK_MARGIN", "0.05"))


def rerank_intent_answer(place: JsonDict, question: str, ans: JsonDict) -> JsonDict:
    if ans.get("answer_source") != "fast_intent_qa" or not ans.get("matched_question"):
        return ans
    atype = expected_answer_type(question)
    cands = [x for x in intent_candidates(place, cast(str, ans.get("intent")))
             if answer_matches_type(x.get("answer", ""), atype)
             and fact_matches_question(question, x.get("question", ""), x.get("answer", ""), place)]
    if len(cands) < 2:
        return ans
    rag = _get_rag()
    if not rag:
        return ans
    model, docs, embeddings = rag
    by_q = {x.get("question"): x for x in cands}
    idx = [i for i, d in enumerate(docs)
           if d["kind"] == "qa" and d["landmark_id"] == place["id"] and d.get("question") in by_q]
    if not idx:
        return ans
    q_emb = _question_embedding(model, question)
    best: dict[str, float] = {}
    for i, s in zip(idx, embeddings[idx] @ q_emb):
        s = float(s)
        if docs[i].get("alt") and s < RAG_ALT_MIN:
            continue
        best[docs[i]["question"]] = max(best.get(docs[i]["question"], -1.0), s)
    if not best:
        return ans
    top_q = max(best, key=lambda q: best[q])
    cur_q = ans["matched_question"]
    if top_q == cur_q or best[top_q] < best.get(cur_q, -1.0) + INTENT_RERANK_MARGIN:
        return ans
    row = by_q[top_q]
    new: JsonDict = {**ans, "answer": row.get("answer", ""), "matched_question": top_q,
           "focus_reason": f"intent_semantic_rerank:{ans.get('intent')}", "rerank_score": round(best[top_q], 4)}
    new["answer"] = expand_focused_answer(place, question, new)
    return new


_OVERVIEW_RE = re.compile(
    r"\bke (so|qua|so qua|cho \w+ nghe|ve)\b"
    r"|\bgioi thieu\b"
    r"|\bcho \w+ biet (ve|them|so|chut|mot chut|thong tin)\b"
    r"|\btong quan\b"
    r"|\bthong tin (ve|chung|co ban|tong quat)\b"
    r"|\bco gi (dac biet|noi bat|hay|thu vi|dang chu y)\b"
    r"|\b(noi|cho|dia diem|cong trinh) (nay|nay la) (la )?(gi|nao|noi nao|cho nao)\b"
    r"|\bday la (dau|gi|noi nao|cho nao)\b"
)


_OVERVIEW_QUALIFIER_RE = re.compile(
    r"\b(dip|mua|buoi|sang som|ban dem|cuoi tuan|cuoi nam|dau nam|ngay le|le hoi|tet|giang sinh"
    r"|trung thu|nam nay|gan day|hom nay)\b"
)


def is_overview_question(question: str) -> bool:
    q = normalize_text(question)
    return bool(_OVERVIEW_RE.search(q)) and not _OVERVIEW_QUALIFIER_RE.search(q)


def local_date_answer(place: JsonDict, asked: tuple[str, tuple[int, int] | None]) -> JsonDict | None:
    cands: list[tuple[int, int, str, str | None]] = []
    for qa in QA_DATA:
        if qa.get("landmark") != place.get("landmark"):
            continue
        answer = str(qa.get("answer") or "")
        if mentions_asked_date(answer, asked):
            cands.append((3, len(answer), answer, qa.get("question")))
        elif mentions_asked_date(qa.get("question"), asked):
            cands.append((1, len(answer), answer, qa.get("question")))
    described = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(place.get("description") or ""))
                 if mentions_asked_date(s, asked)]
    cands += [(2, len(s), s, None) for s in described]
    if not cands:
        return None
    _, _, text, matched = max(cands, key=lambda c: (c[0], c[1]))
    extra = next((s for s in described if s != text and s not in text), None)
    if matched is not None and extra:
        text = f"{text.rstrip()} {extra}"
    return {"answer": text, "answer_source": "local_date_match", "matched_question": matched,
            "focus_reason": "asked_date_local"}


_MEASURE_IN_DESCRIPTION = {
    "floor_count": re.compile(r"\b\d+\s*tầng\b"),
    "height": re.compile(r"\bcao\b[^.;]{0,30}?\d+(?:[,.]\d+)?\s*(?:m|mét)\b"),
    "length": re.compile(r"\bdài\b[^.;]{0,30}?\d+(?:[,.]\d+)?\s*(?:m|mét|km)\b"),
}
_MEASURE_IN_ANSWER = {
    "floor_count": re.compile(r"\b\d+\s*tầng\b"),
    "height": re.compile(r"\b\d+(?:[,.]\d+)?\s*(?:m|mét)\b"),
    "length": re.compile(r"\b\d+(?:[,.]\d+)?\s*(?:m|mét|km)\b"),
}


def local_measure_answer(place: JsonDict, intent: str | None) -> JsonDict | None:
    pattern = _MEASURE_IN_DESCRIPTION.get(intent or "")
    if pattern is None:
        return None
    for sentence in re.split(r"(?<=[.!?])\s+", str(place.get("description") or "")):
        if pattern.search(sentence):
            return {"answer": sentence.strip(), "answer_source": "local_description", "matched_question": None,
                    "focus_reason": "measure_from_description"}
    return None


def answer_known_local(place: JsonDict, question: str,
                       route_info: JsonDict | None = None) -> tuple[JsonDict, str | None]:
    route_info = route_info or route_question(question)
    ans = answer_known(place, question, route_info=route_info)

    use_external, external_intent = should_external_fallback(question, ans)
    if (LEX_SEMANTIC_MIN > -1 and not use_external and ans.get("answer_source") == "fast_lexical_qa"
            and not question.isascii()):
        agreement = semantic_agreement(place, question, ans.get("matched_question"))
        if agreement is not None:
            agreement = round(agreement, 4)
            ans = {**ans, "semantic_agreement": agreement}
            if agreement < LEX_SEMANTIC_MIN:
                use_external, external_intent = True, str(ans.get("intent") or "general")

    if is_obviously_off_domain(question):
        return {
            "answer": (
                "Mình đã nhận diện được địa điểm, nhưng câu hỏi này không liên quan "
                "đến địa điểm hoặc trải nghiệm du lịch. Hãy hỏi về lịch sử, kiến trúc, "
                "cách tham quan, đường đi, vé, thời gian mở cửa hoặc những điều có thể "
                "làm tại địa điểm này."
            ),
            "answer_source": "out_of_domain",
            "matched_question": None,
            "retrieval_score": None,
            "rerank_score": None,
            "route": route_info,
            "intent": "out_of_domain",
            "evidence": [],
            "focus_reason": "outside_project_scope",
        }, None

    if is_realtime_question(question):
        return {
            **ans,
            "answer": (
                f"Mình đã nhận diện đây là {place['landmark']}, nhưng hệ thống không có dữ liệu "
                "thời gian thực (lượng khách, thời tiết) nên không trả lời chắc được. Bạn có thể "
                "xem dự báo thời tiết hoặc bản đồ (mức độ đông đúc) trước khi đi."
            ),
            "answer_source": "realtime_unavailable",
            "matched_question": None,
            "intent": "realtime",
            "focus_reason": "no_realtime_data",
        }, None

    asked = None if detect_practical_intent(question) else asked_date(question)
    consistent = asked is not None and any(mentions_asked_date(ans.get(k), asked) for k in ("answer", "matched_question"))
    if asked and ans.get("answer_source") != "fast_exact_qa" and (
            not consistent or ans.get("answer_source") in {"fast_focus_summary", "fast_no_matching_fact"}):
        dated = local_date_answer(place, asked)
        if dated:
            return {**ans, **dated, "route": route_info}, None
    if asked and ans.get("answer_source") != "fast_exact_qa" and not consistent:
        return {**ans, "answer": "", "answer_source": "fast_no_matching_fact", "matched_question": None,
                "focus_reason": "asked_date_not_in_kb"}, detect_intent(question) or "general"

    if not use_external:
        return ans, None

    practical = answer_practical_local(place, question, intent=external_intent)
    if practical:
        return {
            **ans, **practical, "route": route_info,
            "matched_question": None, "focus_reason": "verified_practical_local",
        }, None

    if external_intent in LOCAL_KB_ABSENT_INTENTS:
        return ans, external_intent

    if (ans.get("answer_source") == "fast_focus_summary" and place.get("description")
            and is_overview_question(question)):
        return {
            **ans,
            "answer": place["description"],
            "answer_source": "local_description",
            "focus_reason": "local_description",
        }, None

    semantic = answer_via_semantic_rag(place, question)
    if semantic and asked and not any(mentions_asked_date(semantic.get(k), asked) for k in ("answer", "matched_question")):
        semantic = None
    if semantic and ans.get("intent") == "alternate_name" and not name_answer_supported(
            norm(question), semantic.get("matched_question"), semantic.get("answer")):
        semantic = None
    unit = _MEASURE_IN_ANSWER.get(str(ans.get("intent")))
    unit_mismatch = bool(semantic and unit and not unit.search(str(semantic.get("answer") or "")))
    if unit_mismatch:
        semantic = None
        if unit and unit.search(str(ans.get("answer") or "")):
            return ans, None
    no_fact = ans.get("answer_source") == "fast_no_matching_fact"
    if no_fact and semantic:
        sem_intents: set[str] = semantic.get("intents") or set()
        if (semantic.get("rag_score", 0) < RAG_STRICT_MIN
                or (ans.get("intent") in RAG_STRICT_INTENTS and ans.get("intent") not in sem_intents
                    and sem_intents - {"general", "description"})):
            semantic = None
    if not semantic and (no_fact or unit_mismatch):
        measured = local_measure_answer(place, ans.get("intent"))
        if measured:
            return {**ans, **measured, "route": route_info}, None
        return ans, external_intent
    if semantic:
        return {
            **ans,
            "answer": semantic["answer"],
            "answer_source": semantic["answer_source"],
            "matched_question": semantic.get("matched_question"),
            "rag_score": semantic.get("rag_score"),
            "rag_margin": semantic.get("rag_margin"),
            "support": semantic.get("support"),
            "key_support": semantic.get("key_support"),
            "intent": external_intent,
            "focus_reason": "semantic_rag_local",
        }, None

    return ans, external_intent
