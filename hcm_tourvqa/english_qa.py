import json
import os
import re
import threading
import unicodedata
from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from .local_qa import _get_rag, _question_embedding, is_identity_question
from .project_data import LANDMARK_BY_NAME, META_ROOT, QA_DATA, JsonDict

TRANSLATIONS_PATH = META_ROOT / "qa_translations_en.json"

EN_SCORE_MIN = float(os.getenv("EN_SCORE_MIN", "0.9"))
EN_SUPPORT_MIN = float(os.getenv("EN_SUPPORT_MIN", "0.25"))
EN_UNSUPPORTED_MIN = float(os.getenv("EN_UNSUPPORTED_MIN", "1"))
EN_MARGIN_MIN = float(os.getenv("EN_MARGIN_MIN", "0.2"))
EN_KEY_SUPPORT_MIN = float(os.getenv("EN_KEY_SUPPORT_MIN", "0.75"))

ABSTAIN_SOURCES = frozenset({"english_unresolved", "english_practical_unavailable", "english_visual_unsupported"})

_WH = frozenset(
    "what when where who whom whose which why how is are was were does did since during will would should could "
    "shall has have had".split()
)
_EN_WORDS = frozenset(
    "what when where who whom whose which why how is are was were does did this that these those it its of for "
    "with from by built build designed design opened open opening close closing ticket tickets price called "
    "name named many much tall high old year years there inside place building made used famous about since "
    "during has have had you your people usually visitors visit come take would should could been any into "
    "than other also".split()
)
_SUBJECTS = frozenset(
    "you i we they it this the people visitors tourists vehicles cars seniors children kids foreigners foreign".split()
)
EN_PRACTICAL_KB_MIN = float(os.getenv("EN_PRACTICAL_KB_MIN", "0.70"))
EN_LEX_WEIGHT = float(os.getenv("EN_LEX_WEIGHT", "1.0"))
EN_LEX_ANSWER_WEIGHT = float(os.getenv("EN_LEX_ANSWER_WEIGHT", "0.25"))
_STOP = frozenset(
    "a an the of to in on at for with by from this that these those it its is are was were be been being do does "
    "did done what when where who whom whose which why how many much can could should would will i you we they he "
    "she me my your our their there here about as and or any some has have had into than then so if not no yes "
    "also just only very still now please tell know s place thing one".split()
)

_IDENTITY = re.compile(
    r"^(what|which)( \w+){0,3} (is|was) (this|that|it)( \w+){0,2}$"
    r"|^(what|which) (is|was) (this|that|it)( \w+){0,3}$"
    r"|\bname of (this|that|the place|the building)\b"
    r"|\b(this|that)( \w+){0,5} called$"
    r"|^where (is|am) (this|i)\b"
    r"|^can i ask what( \w+){0,3} (this|that|it) is$"
    r"|^what is the (name of the )?(building|place|landmark|structure|site)( \w+)? in the (photo|picture|image)$"
)
_HOURS_TICKETS = re.compile(
    r"\btickets?\b|\badmission\b|\bentr(y|ance) fees?\b|\bfees?\b|\bhow much (is|does) it cost to\b"
    r"|\b(opening|closing) (hours?|times?)\b|\bwhat time (does|do|is|are)\b|\b(is it|are they) (open|closed)\b"
    r"|\bopen (on|at|until|till|today|tomorrow|every)\b|\bletting (visitors|people|guests) in\b"
)
_PRACTICAL = re.compile(
    r"\bparking\b|\btoilets?\b|\brestrooms?\b|\belevators?\b|\bwifi\b|\bsmok(e|ing)\b|\btripods?\b|\bdress code\b"
    r"|\bbring (food|drinks?)\b|\b(buy|get) (a )?drinks?\b|\bbus\b|\bdirections?\b|\bhow (do i|can i|to) get (here|there)\b"
    r"|\brestaurants?\b|\bcafes?\b|\bguided tours?\b|\bweather\b|\brainy season\b"
)
_VISUAL = re.compile(
    r"\bhow many (people|persons)\b|\bwhat colou?r (is|are) the (sky|clothes|shirt)\b"
    r"|\bis it (day|night|daytime|nighttime|raining|sunny)\b"
)

_lock = threading.Lock()
_rows_cache: list[JsonDict] | None = None
_emb_cache: tuple[Any, npt.NDArray[np.float32], npt.NDArray[np.int64]] | None = None


def _normalize(text: str) -> str:
    s = (text or "").lower().replace("’", "'")
    s = re.sub(r"\b(what|where|who|it|that|there|how)'s\b", r"\1 is", s)
    s = re.sub(r"[^a-z0-9'\s]", " ", s).replace("'s ", " ").replace("'", " ")
    return re.sub(r"\s+", " ", s).strip()


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 6 and token.endswith("ing"):
        return token[:-3]
    return token


def content_tokens(text: str, skip: frozenset[str] = frozenset()) -> list[str]:
    return [t for t in dict.fromkeys(_stem(x) for x in _normalize(text).split())
            if t not in _STOP and t not in skip and len(t) > 1]


def unsupported_tokens(question: str, evidence: str, skip: frozenset[str] = frozenset()) -> list[str]:
    have = {_stem(x) for x in _normalize(evidence).split()}
    return [t for t in content_tokens(question, skip) if t not in have]


def _has_vietnamese_letters(text: str) -> bool:
    return any(unicodedata.combining(c) or c in "đĐ" for c in unicodedata.normalize("NFD", text))


def is_english_question(question: str) -> bool:
    if not question or _has_vietnamese_letters(question):
        return False
    tokens = _normalize(question).split()
    if not tokens:
        return False
    if tokens[0] in ("do", "can") and len(tokens) > 1 and tokens[1] in _SUBJECTS:
        return True
    return tokens[0] in _WH or len(set(tokens) & _EN_WORDS) >= 2


def is_identity_question_en(question: str) -> bool:
    return bool(_IDENTITY.search(_normalize(question)))


def _load_translations() -> dict[str, JsonDict]:
    data = json.loads(TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k != "meta"}


def english_rows() -> list[JsonDict]:
    global _rows_cache
    if _rows_cache is None:
        tr = _load_translations()
        rows: list[JsonDict] = []
        for qa in QA_DATA:
            item = LANDMARK_BY_NAME.get(qa.get("landmark", ""))
            en = tr.get(str(qa.get("id")))
            if not item or not en:
                continue
            alts = [str(a) for a in en.get("alt_questions", [])]
            rows.append({
                "id": qa["id"], "landmark_id": item["id"], "category": qa.get("category", ""),
                "question": en["question"], "answer": en["answer"], "vi_question": qa.get("question", ""),
                "keys": [en["question"], *alts],
                "identity": is_identity_question(qa.get("question", "")) or is_identity_question_en(en["question"]),
            })
        _rows_cache = rows
    return _rows_cache


def _embeddings() -> tuple[Any, npt.NDArray[np.float32], npt.NDArray[np.int64]] | None:
    global _emb_cache
    if _emb_cache is not None:
        return _emb_cache
    rag = _get_rag()
    if not rag:
        return None
    model = rag[0]
    with _lock:
        if _emb_cache is None:
            texts: list[str] = []
            owner: list[int] = []
            for i, r in enumerate(english_rows()):
                for t in (*r["keys"], r["vi_question"]):
                    texts.append(t)
                    owner.append(i)
            emb: npt.NDArray[np.float32] = model.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)
            _emb_cache = (model, emb, np.asarray(owner, dtype=np.int64))
    return _emb_cache


def prepare() -> bool:
    return _embeddings() is not None


def display_name(place: JsonDict) -> str:
    alias = str(place.get("english_alias") or "").strip()
    return f"{alias} ({place['landmark']})" if alias and alias != place["landmark"] else str(place["landmark"])


def _name_tokens(place: JsonDict) -> frozenset[str]:
    words = f"{place.get('english_alias', '')} {_normalize(str(place.get('landmark', '')))}"
    return frozenset(_stem(x) for x in _normalize(words).split()) | frozenset({"saigon", "ho", "chi", "minh", "city"})


def identity_answer(place: JsonDict) -> str:
    rows = [r for r in english_rows() if r["landmark_id"] == place["id"] and r["category"] == "nhan_dien" and r["identity"]]
    rows.sort(key=lambda r: (not str(r["id"]).endswith("_nhan_dien_1"), str(r["id"])))
    return rows[0]["answer"] if rows else f"This is {display_name(place)}."


def semantic_candidate(place: JsonDict, question: str, exclude: Iterable[str] = ()) -> JsonDict | None:
    pack = _embeddings()
    if pack is None:
        return None
    model, emb, owner = pack
    rows = english_rows()
    skip_ids = set(exclude)
    idx = [i for i, r in enumerate(rows) if r["landmark_id"] == place["id"] and r["id"] not in skip_ids]
    if not idx:
        return None
    q_emb = _question_embedding(model, question)
    skip = _name_tokens(place)
    wanted = content_tokens(question, skip)
    q_set = set(wanted)
    key_sims = emb[np.isin(owner, idx)] @ q_emb
    key_owner = owner[np.isin(owner, idx)]
    cosine = {i: float(key_sims[key_owner == i].max()) for i in idx}

    def jaccard(key: str) -> float:
        k = set(content_tokens(key, skip))
        return len(q_set & k) / len(q_set | k) if q_set and k else 0.0

    def lexical(i: int) -> float:
        both = set(content_tokens(f"{rows[i]['question']} {rows[i]['answer']}", skip))
        cover = len(q_set & both) / len(q_set) if q_set else 0.0
        return EN_LEX_WEIGHT * max(jaccard(k) for k in rows[i]["keys"]) + EN_LEX_ANSWER_WEIGHT * cover

    sims = np.array([cosine[i] + lexical(i) for i in idx])
    order = np.argsort(-sims)
    best = idx[int(order[0])]
    score = float(sims[order[0]])
    runner = float(sims[order[1]]) if len(order) > 1 else 0.0
    row = rows[best]
    missing = unsupported_tokens(question, " ".join(row["keys"]) + " " + row["answer"], skip)

    def key_overlap(key: str) -> float:
        words = content_tokens(key, skip)
        return 1.0 - len(unsupported_tokens(key, question, skip)) / len(words) if words else 0.0

    return {
        "qa_id": row["id"], "answer": row["answer"], "matched_question": row["question"],
        "score": round(score, 4), "margin": round(score - max(runner, 0.0), 4),
        "support": round(1.0 - len(missing) / len(wanted), 4) if wanted else 1.0,
        "unsupported": len(missing),
        "key_support": round(max(key_overlap(k) for k in row["keys"]), 4),
        "identity": bool(row["identity"]),
    }


def passes_gates(c: JsonDict, gates: dict[str, float] | None = None) -> bool:
    g = gates or {"score": EN_SCORE_MIN, "support": EN_SUPPORT_MIN, "unsupported": EN_UNSUPPORTED_MIN,
                  "margin": EN_MARGIN_MIN, "key": EN_KEY_SUPPORT_MIN}
    if c["score"] < g["score"]:
        return False
    off_topic = c["support"] < g["support"] and c["unsupported"] >= g["unsupported"]
    not_distinct = c["margin"] < g["margin"] and c["key_support"] < g["key"]
    return not (off_topic or not_distinct)


def route_english(question: str) -> str:
    q = _normalize(question)
    if _VISUAL.search(q):
        return "visual"
    if is_identity_question_en(question):
        return "identity"
    if _HOURS_TICKETS.search(q):
        return "hours_tickets"
    if _PRACTICAL.search(q):
        return "practical"
    return "knowledge"


def unresolved_message(place: JsonDict) -> str:
    return (f"I recognized this as {display_name(place)}, but I don't have reliable information to answer that "
            "question. You can ask about its history, architecture, when it was built or who built it.")


def answer_english(place: JsonDict, question: str, exclude: Iterable[str] = (),
                   gates: dict[str, float] | None = None) -> JsonDict:
    route = route_english(question)
    base: JsonDict = {"route": {"route": route, "language": "en"}, "intent": route, "retrieval_score": None,
                      "rerank_score": None, "evidence": [], "matched_question": None, "answer_language": "en"}
    name = display_name(place)
    if route == "visual":
        return {**base, "answer_source": "english_visual_unsupported", "focus_reason": "visual_route_no_model",
                "answer": (f"This question needs details from the photo itself (colors, counts, people or objects "
                           f"in the frame), which I can't answer yet. You can ask about the history or architecture "
                           f"of {name}.")}
    if route == "identity":
        return {**base, "answer_source": "english_identity", "focus_reason": "identity",
                "answer": identity_answer(place)}
    cand = semantic_candidate(place, question, exclude)
    if route in ("hours_tickets", "practical") and not (
            cand and passes_gates(cand, gates) and cand["score"] >= EN_PRACTICAL_KB_MIN):
        if route == "hours_tickets":
            return {**base, "answer_source": "english_practical_unavailable", "focus_reason": "time_sensitive",
                    "answer": (f"I recognized this as {name}, but I don't have a verified source for ticket prices "
                               "or opening hours. Please check the official website or ask at the entrance.")}
        return {**base, "answer_source": "english_practical_unavailable", "focus_reason": "practical_not_in_kb",
                "answer": (f"I recognized this as {name}, but I don't have verified information about that "
                           "(facilities, rules, transport or services). Please check the official website or ask "
                           "on site.")}
    if cand and passes_gates(cand, gates):
        return {**base, "answer_source": "english_semantic_qa", "focus_reason": "semantic_en",
                "answer": cand["answer"], "matched_question": cand["matched_question"], "qa_id": cand["qa_id"],
                "rag_score": cand["score"], "rag_margin": cand["margin"], "support": cand["support"],
                "key_support": cand["key_support"]}
    return {**base, "answer_source": "english_unresolved", "focus_reason": "english_gates_rejected",
            "answer": unresolved_message(place), "candidate": cand}


def mention_note(place: JsonDict, other: str | None) -> str:
    name = display_name(place)
    if other:
        return (f"(The photo looks most like {other}, but your question names {name} and the photo is also quite "
                f"similar to it, so I'm answering about {name}.) ")
    return f"(I'm going by the name {name} in your question — the photo alone isn't clear enough, but it looks quite similar.) "


def unknown_message(count: int, suggestions: list[str]) -> tuple[str, str]:
    answer = (f"The photo doesn't match any of the {count} landmarks in the system closely enough, so I can't name "
              "it yet.")
    hint = ""
    if suggestions:
        hint = ("Suggestions (not certain): the photo looks most like " + ", ".join(suggestions)
                + ". If it is one of these, click its name below (or type the name in your question) to ask again, "
                  "or try a clearer photo of the front or the whole building.")
    return answer, hint
