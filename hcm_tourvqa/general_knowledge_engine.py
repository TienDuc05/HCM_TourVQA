import html
import json
import os
import re
import threading
import time
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlparse

import requests

Place = dict[str, Any]

UA = "HCM-TourVQA-AcademicProject/5.2"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})

ROOT = Path(__file__).resolve().parents[1]
PRACTICAL_INFO_PATH = ROOT / "vqa_dataset" / "data" / "metadata" / "practical_info.json"


def _load_practical_info() -> dict[str, Any]:
    try:
        return json.loads(PRACTICAL_INFO_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


PRACTICAL_INFO = _load_practical_info()


def _sub(d: Any, key: str) -> dict[str, Any]:
    v: Any = cast(dict[str, Any], d).get(key) if isinstance(d, dict) else None
    return cast(dict[str, Any], v) if isinstance(v, dict) else {}

_ALL_WIKIS: dict[str, str] = {
    "viwiki": "https://vi.wikipedia.org/w/api.php",
    "enwiki": "https://en.wikipedia.org/w/api.php",
    "enwikivoyage": "https://en.wikivoyage.org/w/api.php",
}
WIKIS = [(k, _ALL_WIKIS[k]) for k in (s.strip() for s in os.getenv("WIKI_SOURCES", "viwiki").split(","))
         if k in _ALL_WIKIS]

PRACTICAL_INTENTS: dict[str, list[str]] = {
    "access": [
        "len tren", "len day", "len do", "di len", "lam sao de len", "cach len",
        "vao trong", "vao ben trong", "cach vao", "co the vao", "co the vao ben trong", "tham quan ben trong", "di vao"
    ],
    "ticket": [
        "gia ve", "ve bao nhieu", "mua ve", "dat ve", "co mat ve", "ticket",
        "ve vao cua", "vao cua bao nhieu", "phi vao cua", "phi tham quan", "mat phi",
        "ton phi", "thu phi", "ton tien", "tham quan mat tien", "vao cua mat tien",
        "vao cua mien phi", "vao cua co mien phi", "tham quan mien phi", "tham quan co mien phi",
        "vao mien phi", "co mien phi ve",
        "ve nguoi lon", "ve tre em", "mien ve", "giam ve", "gia may chuc"
    ],
    "opening_hours": [
        "may gio", "mo cua", "dong cua", "gio mo cua", "gio tham quan",
        "tham quan luc nao", "khi nao mo"
    ],
    "transport": [
        "di bang gi", "di xe bus", "xe buyt", "metro", "taxi", "grab",
        "phuong tien", "di den day", "den day bang cach nao"
    ],
    "directions": [
        "duong di", "di nhu the nao", "lam sao den", "cach den", "toi day",
        "di tu", "chi duong"
    ],
    "visit": [
        "tham quan", "co duoc vao", "co the tham quan", "nen di", "nen tham quan",
        "mat bao lau", "choi gi", "lam gi o day"
    ],
    "rules": [
        "duoc mang", "co duoc chup", "chup anh", "quy dinh", "cam gi",
        "mac gi", "trang phuc"
    ],
    "facilities": [
        "nha ve sinh", "gui xe", "bai xe", "thang may", "thang cuon",
        "cho ngoi nghi", "ghe ngoi", "wifi",
        "bai dau", "dau xe", "do xe", "giu xe", "dau o to", "do o to"
    ],
    "nearby": [
        "gan day", "xung quanh", "gan do", "gan nhat", "an gi gan",
        "choi gi gan", "dia diem gan"
    ],
}

INTENT_SEARCH_TERMS: dict[str, list[str]] = {
    "access": ["access", "observation deck", "entrance", "elevator", "visit"],
    "ticket": ["ticket", "admission", "entrance fee", "price"],
    "opening_hours": ["opening hours", "hours", "open"],
    "transport": ["transport", "metro", "bus", "getting there"],
    "directions": ["getting there", "location", "transport"],
    "visit": ["visit", "tourist", "visitor"],
    "rules": ["visitor rules", "photography", "dress code"],
    "facilities": ["facilities", "parking", "elevator"],
    "nearby": ["nearby", "around"],
    "services": ["hotel", "accommodation", "restaurant"],
}

INTENT_SENTENCE_HINTS: dict[str, list[str]] = {
    "access": ["access", "entrance", "elevator", "lift", "deck", "floor", "visit", "vào", "lên", "thang máy"],
    "ticket": ["ticket", "admission", "fee", "price", "vé", "giá"],
    "opening_hours": ["open", "hours", "daily", "close", "giờ", "mở cửa"],
    "transport": ["metro", "bus", "taxi", "transport", "station", "xe buýt", "phương tiện"],
    "directions": ["located", "street", "station", "road", "location", "đường", "nằm"],
    "visit": ["visit", "visitor", "tourist", "attraction", "tham quan"],
    "rules": ["photography", "dress", "prohibited", "rules", "chụp", "quy định"],
    "facilities": ["parking", "elevator", "toilet", "facility", "bãi đậu", "bãi đỗ", "bãi xe",
                   "gửi xe", "đậu xe", "đỗ xe", "giữ xe", "thang máy", "nhà vệ sinh", "wifi"],
    "nearby": ["nearby", "next to", "around", "close to", "gần"],
    "services": ["hotel", "restaurant", "khách sạn giá", "nhà nghỉ", "quán ăn"],
}


def norm(s: str | None) -> str:
    s = (s or "").lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_TICKET_RE = re.compile(r"\bve\b.*\bbao nhieu tien\b|\bmat tien (khong|ko|k|bao nhieu)\b")


_REALTIME_RE = re.compile(
    r"\bco dong (khong|ko|k)\b|\bdong (khach|nguoi|du khach)\b|\bvang (khach|nguoi|ve)\b"
    r"|\bchen chuc\b|\bthoi tiet\b|\btroi (co )?(mua|nang|lanh|nong)\b|\b(co|se) mua (khong|ko)\b"
)


def is_realtime_question(question: str) -> bool:
    return bool(_REALTIME_RE.search(norm(question)))


_SERVICES_RE = re.compile(
    r"\b(khach san gia re|nha nghi|homestay|cho nghi|cho luu tru|quanh khu|quan an ngon|quan an gan"
    r"|an uong gan)\b")


def detect_practical_intent(question: str) -> str | None:
    from .fast_qa_engine import vetoed

    q = norm(question)
    if _TICKET_RE.search(q):
        return "ticket"
    if _SERVICES_RE.search(q):
        return "services"
    for intent, phrases in PRACTICAL_INTENTS.items():
        if any(p in q for p in phrases) and not vetoed(intent, q):
            return intent
    return None


def should_external_fallback(question: str, qa_result: dict[str, Any] | None) -> tuple[bool, str]:
    practical = detect_practical_intent(question)
    if practical:
        return True, practical

    res: dict[str, Any] = qa_result or {}
    source = res.get("answer_source", "")
    score = res.get("retrieval_score")
    intent = res.get("intent", "general")

    if source in {"fast_no_matching_fact", "fast_focus_summary"}:
        return True, intent or "general"

    if source in {"fast_lexical_qa", "fast_intent_qa"} and (score is None or float(score) < 0.55):
        return True, intent or "general"

    return False, practical or intent or "general"


WIKI_CACHE_PATH = ROOT / "artifacts" / "wiki_cache.json"
WIKI_CACHE_TTL = 7 * 24 * 3600
_wiki_lock = threading.Lock()
_wiki_dirty = False
_wiki_cache: dict[str, list[Any]]
try:
    _wiki_cache = json.loads(WIKI_CACHE_PATH.read_text(encoding="utf-8"))
except (OSError, ValueError):
    _wiki_cache = {}


def _save_wiki_cache() -> None:
    global _wiki_dirty
    with _wiki_lock:
        if not _wiki_dirty:
            return
        now = time.time()
        live = {k: v for k, v in _wiki_cache.items() if now - v[0] < WIKI_CACHE_TTL}
        _wiki_dirty = False
        tmp = WIKI_CACHE_PATH.with_name(f"{WIKI_CACHE_PATH.stem}.{os.getpid()}.tmp")
        try:
            WIKI_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(live, ensure_ascii=False), encoding="utf-8")
            tmp.replace(WIKI_CACHE_PATH)
        except (OSError, TypeError, ValueError):
            try:
                tmp.unlink()
            except OSError:
                pass


def _api(api: str, params: dict[str, Any], timeout: float = 9) -> dict[str, Any]:
    global _wiki_dirty
    key = api + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    hit = _wiki_cache.get(key)
    if hit and time.time() - hit[0] < WIKI_CACHE_TTL:
        return hit[1]
    r = SESSION.get(api, params=params, timeout=timeout)
    r.raise_for_status()
    data: dict[str, Any] = r.json()
    with _wiki_lock:
        _wiki_cache[key] = [time.time(), data]
        _wiki_dirty = True
    return data


def _search(api: str, query: str, limit: int = 4) -> list[str]:
    data = _api(api, {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "format": "json",
        "utf8": 1,
    })
    hits: list[dict[str, Any]] = _sub(data, "query").get("search") or []
    return [x.get("title", "") for x in hits if x.get("title")]


def _extract(api: str, title: str) -> str:
    data = _api(api, {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "titles": title,
        "format": "json",
        "utf8": 1,
    }, timeout=10)
    pages = _sub(_sub(data, "query"), "pages")
    if not pages:
        return ""
    page: dict[str, Any] = next(iter(pages.values()))
    text: str = (page.get("extract") or "").strip()
    tail = _TAIL_SECTIONS.search(text)
    if tail:
        text = text[:tail.start()]
    return text[:18000]


_TAIL_SECTIONS = re.compile(
    r"^\s*(Xem thêm|Tham khảo|Chú thích|Liên kết ngoài|Đọc thêm|Ghi chú|"
    r"See also|References|Notes|External links|Further reading|Bibliography)\s*$",
    re.M | re.I)


def _sentences(text: str | None) -> list[str]:
    text = html.unescape(re.sub(r"\s+", " ", text or "")).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [x.strip() for x in parts if 30 <= len(x.strip()) <= 650]


_TITLE_CONTEXT_PHRASES = (
    "thanh pho ho chi minh", "tp ho chi minh", "ho chi minh city", "tp hcm",
    "ho chi minh thanh pho", "sai gon", "saigon", "hcmc", "cho lon", "cholon",
)
_TITLE_TYPE_PHRASES = (
    "cong vien van hoa", "cong vien", "khu du lich", "nha tho chinh toa", "nha tho", "bao tang",
    "hoi quan", "den tho", "khach san", "nha hat", "buu dien",
    "pho di bo", "cot co", "post office", "railway station", "assembly hall",
    "opera house", "financial tower", "walking street", "theme park", "cultural park",
    "chua", "cho", "cau", "den", "ga", "ben", "ho", "pho", "thap", "toa nha",
    "church", "cathedral", "pagoda", "temple", "museum", "hotel", "bridge",
    "park", "lake", "wharf", "tomb", "flagpole", "street", "tower", "hall",
    "central", "trung tam", "of", "the", "and", "va",
)


def _remove_title_phrases(text: str, phrases: Iterable[str]) -> str:
    for phrase in phrases:
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    return " ".join(text.split())


def _title_core(title: str) -> frozenset[str]:
    text = _remove_title_phrases(norm(title), _TITLE_CONTEXT_PHRASES)
    return frozenset(_remove_title_phrases(text, _TITLE_TYPE_PHRASES).split())


def _full_title_key(title: str) -> str:
    return _remove_title_phrases(norm(title), ("trung tam", "central"))


@lru_cache(maxsize=256)
def _place_title_forms(names: tuple[str, ...]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple((_full_title_key(name), _title_core(name)) for name in names if name)


def is_about_place(place: Place, title: str) -> bool:
    if not title:
        return False
    names: list[str] = [place.get("landmark", ""), place.get("english_alias", "")]
    source = urlparse(str(place.get("source") or ""))
    if source.hostname and source.hostname.endswith(".wikipedia.org") and source.path.startswith("/wiki/"):
        names.append(unquote(source.path.removeprefix("/wiki/")).replace("_", " "))
    full_title, core = _full_title_key(title), _title_core(title)
    for full_name, name_core in _place_title_forms(tuple(names)):
        if full_name and full_name == full_title:
            return True
        if name_core and core == name_core:
            return True
    return False


def _candidate_queries(place: Place, question: str, intent: str) -> list[str]:
    name: str = place.get("landmark", "")
    alias: str = place.get("english_alias") or name
    terms = INTENT_SEARCH_TERMS.get(intent) or []

    queries = [
        name,
        alias,
        f'"{alias}" Ho Chi Minh City',
    ]
    for term in terms[:3]:
        queries.append(f'"{alias}" {term}')
    if len(norm(question).split()) >= 3:
        queries.append(f'"{alias}" {question}')

    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        nq = norm(q)
        if nq and nq not in seen:
            seen.add(nq)
            out.append(q)
    return out


def _sentence_score(sentence: str, question: str, intent: str, place: Place) -> float:
    ns = norm(sentence)
    nq = norm(question)
    qwords = {x for x in nq.split() if len(x) >= 3}
    swords = set(ns.split())

    overlap = len(qwords & swords)
    hints = INTENT_SENTENCE_HINTS.get(intent) or []
    hint_score = sum(1 for h in hints if norm(h) in ns)

    names = [
        norm(place.get("landmark", "")),
        norm(place.get("english_alias", "")),
    ]
    name_score = sum(1 for x in names if x and x in ns)

    seq = SequenceMatcher(None, nq, ns[: max(120, len(nq) * 4)]).ratio()
    return 4.0 * hint_score + 1.8 * overlap + 2.0 * name_score + seq


_HOURS_RE = re.compile(r"\b\d{1,2}\s*(?:h\d{0,2}\b|:\d{2}|giờ|gio\b|am\b|pm\b|a\.m|p\.m)", re.I)
_PRICE_RE = re.compile(r"\d[\d.,]*\s*(?:đ\b|đồng|vnđ|vnd|usd|\$|dong\b)|(?:\$|usd|vnd)\s*\d", re.I)


def _answers_time_sensitive(sentence: str, intent: str) -> bool:
    pattern = _HOURS_RE if intent == "opening_hours" else _PRICE_RE
    return bool(pattern.search(sentence))


_QUANTITY_Q_RE = re.compile(r"\bbao nhiêu\b|\bmấy\b")


_Q_STOP = set("""
có không là gì nào này đây đó kia nơi chỗ ở đâu bao nhiêu mấy thế sao được của và
với về cho tôi mình bạn em anh chị ai khi lúc hay hoặc thì mà rồi chưa đã đang sẽ
các những một cái con chiếc nhà toà tòa công trình địa điểm điểm đi đến tới vào ra
làm như nhất rất nhiều ít bị hỏi biết muốn cần nên phải ạ nhỉ vậy nhé hả thể
""".split())


def _tokens(text: str | None) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", (text or "").lower()))


_QUESTION_WORDS = frozenset("""
co khong ko k la gi nao nay day do kia noi cho o dau bao nhieu may the sao duoc cua va voi ve toi minh ban
em anh chi ai khi luc hay hoac thi ma roi chua da dang se cac nhung mot cai con chiec nha toa cong trinh dia
diem di den vao ra lam nhu nhat rat nhieu it bi hoi biet muon can nen phai a nhi vay nhe ha oi xin vui long
khoang tam chung tren trong ngoai tai du khach chua bao tang cau pho duong vien ho lang tho quan mieu tich cot
thap khu lich vui choi vuon thu bach san ga kenh rung dinh ben danh tru so song rach
""".split())
_LOCATION_WORDS = frozenset("""
nam dia chi so nha phuong huyen thanh tphcm hcm sai gon lac vi tri vuc thuoc gan trung tam cach xa km chinh
xac cu tinh
""".split())
_PRACTICAL_WORDS = frozenset("""
gio mo dong tham hoat viec ngay le tet cuoi tuan hai ba tu sau bay chu sang chieu dem buoi hom mai ve gia tien
nguoi lon tre sinh hoc nuoc mien phi mat mua dat ticket giam uu dai ton hien khung truoc khi tieng kem phut
bat ket thuc len
""".split())


def unaddressed_words(place: Place, question: str, topic: frozenset[str], evidence: str = "") -> list[str]:
    name = set(norm(f"{place.get('landmark', '')} {place.get('english_alias', '')}").split())
    allowed = _QUESTION_WORDS | topic | name
    tokens = norm(question).split()
    text = f" {norm(evidence)} "
    out: list[str] = []
    for i, t in enumerate(tokens):
        if t.isdigit() or t in allowed:
            continue
        pairs = [" ".join(tokens[j:j + 2]) for j in (i - 1, i) if j >= 0 and j + 1 < len(tokens)]
        if evidence and any(f" {p} " in text for p in pairs):
            continue
        out.append(t)
    return out


_ADDRESS_CUE = re.compile(r"(?i:\b(?:(?<!thánh )(?<!giáo )đường|(?<!thành )phố|đại lộ|công trường|quảng trường|xa lộ"
                          r"|quốc lộ|phường|quận))\s+[A-ZĐ0-9]"
                          r"|(?i:\bsố)\s+\d+\w?,?\s+(?:(?i:đường|phố|đại lộ|công trường)|[A-ZĐ])")
_HISTORIC_PLACE = re.compile(r"đầu tiên|ban đầu|trước đây|thời xưa|\bnay (là|thuộc)\b|\bnăm \d{4}\b|mãi đến|về sau"
                             r"|dời đi|đã dời")
_ROUTE_CUE = re.compile(r"xe buýt|\bbuýt\b|tuyến (xe|buýt|số|metro)|bến xe|taxi|grab|xe ôm|metro|tàu điện|tàu thủy"
                        r"|xe máy|ô tô|xe khách")
_INTENT_CUE: dict[str, re.Pattern[str]] = {"street": _ADDRESS_CUE, "location": _ADDRESS_CUE,
                                           "directions": _ROUTE_CUE, "transport": _ROUTE_CUE}


def _relevant_to_question(sentence: str, question: str, intent: str, place: Place, source: str) -> bool:
    lower = unicodedata.normalize("NFC", sentence.lower())
    cue = _INTENT_CUE.get(intent)
    if cue is not None and source == "viwiki":
        text = unicodedata.normalize("NFC", sentence) if cue is _ADDRESS_CUE else lower
        return bool(cue.search(text)) and not _HISTORIC_PLACE.search(lower)
    hints = INTENT_SENTENCE_HINTS.get(intent) or []
    if source != "viwiki":
        return any(h in lower for h in hints)
    if hints and not any(h in lower for h in hints):
        return False
    name_tokens = set(_tokens(place.get("landmark", "")) + _tokens(place.get("english_alias", "")))
    content = {t for t in _tokens(question) if t not in _Q_STOP and t not in name_tokens}
    if not content:
        return False
    hit = len(content & set(_tokens(sentence)))
    return hit >= min(2, len(content))


def _compose_answer(place: Place, question: str, intent: str,
                    docs: Sequence[tuple[str, str, str]]) -> dict[str, Any] | None:
    from .fast_qa_engine import (answer_matches_type, asked_date, expected_answer_type, fact_matches_question,
                                 mentions_asked_date)

    asked = asked_date(question)
    q_lower = unicodedata.normalize("NFC", (question or "").lower())
    needs_number = bool(_QUANTITY_Q_RE.search(q_lower))
    unit_m = re.search(r"(?:bao nhiêu|mấy)\s+(\w+)", q_lower)
    unit = unit_m.group(1) if unit_m and unit_m.group(1) not in _Q_STOP else None
    number_re = re.compile(rf"\d[\d.,]*\s*{re.escape(unit)}\b" if unit else r"\d")
    answer_type = expected_answer_type(question)
    ranked: list[tuple[float, str, str, int, str]] = []
    for source, title, text in docs:
        if not is_about_place(place, title):
            continue
        for i, sent in enumerate(_sentences(text)):
            if not answer_matches_type(sent, answer_type) or not fact_matches_question(question, "", sent, place):
                continue
            if asked and not mentions_asked_date(sent, asked):
                continue
            if needs_number and not number_re.search(unicodedata.normalize("NFC", sent.lower())):
                continue
            if intent in {"ticket", "opening_hours"} and not _answers_time_sensitive(sent, intent):
                continue
            if not _relevant_to_question(sent, question, intent, place, source):
                continue
            score = _sentence_score(sent, question, intent, place)
            ranked.append((score, source, title, i, sent))

    ranked.sort(key=lambda x: x[0], reverse=True)
    if not ranked or (intent not in _INTENT_CUE and ranked[0][0] < 1.2):
        return None

    chosen: list[str] = []
    seen: set[str] = set()
    sources: list[tuple[str, str]] = []

    max_sentences = 1 if intent in _INTENT_CUE else 3
    for score, source, title, _idx, sent in ranked:
        key = norm(sent)
        if not key or key in seen:
            continue
        if chosen and SequenceMatcher(None, norm(chosen[0]), key).ratio() > 0.80:
            continue
        chosen.append(sent)
        seen.add(key)
        if (source, title) not in sources:
            sources.append((source, title))
        if len(chosen) >= max_sentences:
            break

    if not chosen:
        return None

    prefix = ""
    if intent == "access":
        prefix = f"Với {place['landmark']}, "
    elif intent == "ticket":
        prefix = f"Về vé tham quan {place['landmark']}, "
    elif intent == "opening_hours":
        prefix = f"Về thời gian tham quan {place['landmark']}, "
    elif intent in {"transport", "directions"}:
        prefix = f"Để đến {place['landmark']}, "

    answer = prefix + chosen[0]
    if len(chosen) > 1:
        answer += " " + " ".join(chosen[1:])

    return {
        "answer": answer[:1800],
        "answer_source": "external_landmark_rag",
        "external_sources": [
            {"wiki": source, "title": title} for source, title in sources[:3]
        ],
        "intent": intent,
    }


def answer_practical_local(place: Place, question: str, intent: str | None = None) -> dict[str, Any] | None:
    intent = intent or detect_practical_intent(question)
    if not intent:
        return None

    lid: str = place.get("id", "")
    item = _sub(PRACTICAL_INFO, lid)
    facts = _sub(item, "facts")

    lookup_intent = intent
    if lookup_intent == "visit" and "access" in facts:
        q = norm(question)
        if any(x in q for x in ["vao", "ben trong", "len tren", "len day", "cach len"]):
            lookup_intent = "access"

    fact: dict[str, Any] | None = facts.get(lookup_intent)
    if not fact and lookup_intent == "opening_hours":
        fact = next((f for f in facts.values() if re.search(r"\bgio\b", norm(f.get("answer", "")))), None)
    if not fact and lookup_intent == "construction_date" and re.search(
            r"\b(trung tu|tu bo|sua chua|phuc che|cai tao)\b", norm(question)):
        from .fast_qa_engine import answer_matches_type, fact_matches_question

        fact = next((candidate for candidate in facts.values()
                     if answer_matches_type(candidate.get("answer", ""), "time")
                     and fact_matches_question(question, "", candidate.get("answer", ""), place)), None)
    if not fact:
        return None
    if (lookup_intent in {"opening_hours", "ticket"}
            and len(unaddressed_words(place, question, _PRACTICAL_WORDS, str(fact.get("answer", "")))) > 1):
        return None

    return {
        "answer": fact.get("answer", ""),
        "answer_source": "verified_practical_kb",
        "intent": lookup_intent,
        "external_sources": [{
            "title": fact.get("source_title", ""),
            "url": fact.get("source_url", ""),
            "verified_at": item.get("last_verified", ""),
        }],
    }


def answer_external_landmark(place: Place, question: str, intent: str | None = None,
                             allow_external: bool | None = None) -> dict[str, Any] | None:
    from .fast_qa_engine import detect_intent
    intent = intent or detect_practical_intent(question) or detect_intent(question)

    practical = answer_practical_local(place, question, intent=intent)
    if practical:
        return practical

    if allow_external is None:
        allow_external = os.getenv("ALLOW_EXTERNAL_LOOKUP", "1") == "1"
    if not allow_external:
        return _location_fallback(place, intent, question)

    queries = _candidate_queries(place, question, intent)

    docs: list[tuple[str, str, str]] = []
    seen_pages: set[tuple[str, str]] = set()
    for source, api in WIKIS:
        found = 0
        for qi, query in enumerate(queries):
            if qi >= 2 and found == 0:
                break
            try:
                hits = _search(api, query, limit=3)
            except (requests.RequestException, ValueError):
                continue
            for title in hits[:2]:
                if (source, title) in seen_pages or not is_about_place(place, title):
                    continue
                seen_pages.add((source, title))
                try:
                    text = _extract(api, title)
                except (requests.RequestException, ValueError):
                    continue
                if text:
                    docs.append((source, title, text))
                    found += 1
            if found >= 2 or len(docs) >= 8:
                break
        if len(docs) >= 8:
            break

    _save_wiki_cache()
    return _compose_answer(place, question, intent, docs) or _location_fallback(place, intent, question)


def _location_fallback(place: Place, intent: str | None, question: str | None = None) -> dict[str, Any] | None:
    district = str(place.get("district") or "")
    if intent not in _INTENT_CUE or not district:
        return None
    if question is not None and len(unaddressed_words(place, question, _LOCATION_WORDS)) > 1:
        return None
    if intent in {"directions", "transport"}:
        tail = "Bấm nút “Chỉ đường” trên thẻ địa điểm để Google Maps chỉ đường từ vị trí hiện tại của bạn."
    else:
        tail = "Bấm nút “Chỉ đường” trên thẻ địa điểm để xem vị trí chính xác trên Google Maps."
    head = f"{place['landmark']} nằm ở {district}, Thành phố Hồ Chí Minh."
    if intent == "street":
        head = f"Dữ liệu trên máy chưa có số nhà, tên đường của {place['landmark']}; công trình nằm ở {district}, Thành phố Hồ Chí Minh."
    return {
        "answer": f"{head} {tail}",
        "answer_source": "local_location",
        "intent": intent,
        "external_sources": [],
    }


def is_obviously_off_domain(question: str) -> bool:
    q = norm(question)
    off = [
        "viet code", "code java", "giai phuong trinh", "lam bai tap",
        "chinh tri", "chung khoan", "bitcoin", "dich sang tieng anh",
        "ke chuyen", "viet email"
    ]
    return any(x in q for x in off)

