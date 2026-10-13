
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

Place = dict[str, Any]  # một địa danh trong landmarks.json

UA = "HCM-TourVQA-AcademicProject/5.2"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})

ROOT = Path(__file__).resolve().parent
PRACTICAL_INFO_PATH = ROOT / "vqa_dataset" / "data" / "metadata" / "practical_info.json"


def _load_practical_info() -> dict[str, Any]:
    try:
        return json.loads(PRACTICAL_INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


PRACTICAL_INFO = _load_practical_info()


def _sub(d: Any, key: str) -> dict[str, Any]:
    """d[key] nếu là dict (JSON của API / file thông tin thực tế), ngược lại dict rỗng."""
    v: Any = cast(dict[str, Any], d).get(key) if isinstance(d, dict) else None
    return cast(dict[str, Any], v) if isinstance(v, dict) else {}

_ALL_WIKIS: dict[str, str] = {
    "viwiki": "https://vi.wikipedia.org/w/api.php",
    "enwiki": "https://en.wikipedia.org/w/api.php",
    "enwikivoyage": "https://en.wikivoyage.org/w/api.php",
}
# V5.32: web cho người dùng phổ thông chỉ trả lời bằng tiếng Việt -> mặc định chỉ Wikipedia tiếng Việt.
# Bật lại nguồn tiếng Anh: WIKI_SOURCES=viwiki,enwiki,enwikivoyage
WIKIS = [(k, _ALL_WIKIS[k]) for k in (s.strip() for s in os.getenv("WIKI_SOURCES", "viwiki").split(","))
         if k in _ALL_WIKIS]

PRACTICAL_INTENTS: dict[str, list[str]] = {
    "access": [
        "len tren", "len day", "len do", "di len", "lam sao de len", "cach len",
        "vao trong", "vao ben trong", "cach vao", "co the vao", "co the vao ben trong", "tham quan ben trong", "di vao"
    ],
    "ticket": [
        "gia ve", "ve bao nhieu", "mua ve", "dat ve", "co mat ve", "ticket",
        # V5.15: cách hỏi phí thường gặp. KHÔNG dùng "mat tien" (= "mặt tiền") hay
        # "mien phi" đơn lẻ (= "wifi miễn phí") vì bỏ dấu sẽ trùng nghĩa khác.
        "ve vao cua", "vao cua bao nhieu", "phi vao cua", "phi tham quan", "mat phi",
        "ton phi", "thu phi", "ton tien", "tham quan mat tien", "vao cua mat tien",
        "vao cua mien phi", "vao cua co mien phi", "tham quan mien phi", "tham quan co mien phi",
        "vao mien phi", "co mien phi ve",
        # V5.37: giá theo đối tượng / miễn giảm ("Vé người lớn giá mấy chục nghìn?", "Trẻ em có được
        # miễn vé không?" từng khớp RAG "Chợ rộng bao nhiêu?", "Ga có bán vé qua mạng không?")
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
        # "cho ngoi" (chỗ ngồi) bỏ dấu trùng "cho ngôi chùa" -> dùng cụm không nhập nhằng
        "cho ngoi nghi", "ghe ngoi", "wifi",
        # V5.14: từ đồng nghĩa của "gửi xe" (câu "Có bãi đậu ô tô gần cổng không?"
        # từng khớp câu Q&A về cổng chính)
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


# V5.16: câu hỏi phí có từ chen giữa ("vé vào nhà thờ bao nhiêu tiền", "vào chợ có mất
# tiền không") — kiểm tra trước "access" để "vào bên trong có mất tiền không" ra ticket.
# "mat tien" chỉ tính khi đi với khong/bao nhieu (tránh "mặt tiền").
_TICKET_RE = re.compile(r"\bve\b.*\bbao nhieu tien\b|\bmat tien (khong|ko|k|bao nhieu)\b")


# V5.16: lượng khách / thời tiết lúc này — không nguồn nào trả lời chắc được (kho,
# Wikipedia, VLM). "Bưu điện có đông không?" từng khớp RAG "Công trình nào nằm ngay cạnh
# Bưu điện?" (0,72). Bỏ dấu dễ trùng: "dong" = đồng/đóng, "mua" = mua vé, "vang" = vàng
# -> chỉ dùng cụm đủ dài.
_REALTIME_RE = re.compile(
    r"\bco dong (khong|ko|k)\b|\bdong (khach|nguoi|du khach)\b|\bvang (khach|nguoi|ve)\b"
    r"|\bchen chuc\b|\bthoi tiet\b|\btroi (co )?(mua|nang|lanh|nong)\b|\b(co|se) mua (khong|ko)\b"
)


def is_realtime_question(question: str) -> bool:
    return bool(_REALTIME_RE.search(norm(question)))


# V5.37: chỗ ở / ăn uống quanh khu — kho không có ("Quanh khu này có khách sạn giá rẻ nào không?"
# từng nhận địa chỉ / số phòng của Rex, Continental, Caravelle). So theo RANH GIỚI TỪ: bỏ dấu thì
# "nhà nghĩa" chứa "nha nghi", "chó nghiệp vụ" chứa "cho nghi"; không dùng "cho o" (= "chợ ở").
_SERVICES_RE = re.compile(
    r"\b(khach san gia re|nha nghi|homestay|cho nghi|cho luu tru|quanh khu|quan an ngon|quan an gan"
    r"|an uong gan)\b")


def detect_practical_intent(question: str) -> str | None:
    from fast_qa_engine import vetoed  # V5.16: "mở cửa lần đầu ngày nào" không phải giờ mở cửa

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
    """
    Trigger external retrieval when:
    - the question is a practical visitor question not represented in local QA;
    - local QA says no matching fact / summary fallback;
    - lexical match is weak.
    """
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


# V5.10: bộ nhớ đệm kết quả API Wikipedia (RAM + artifacts/wiki_cache.json).
# Hỏi lại cùng địa danh không phải gọi mạng; nội dung bài ổn định nên giữ 7 ngày.
WIKI_CACHE_PATH = ROOT / "artifacts" / "wiki_cache.json"
WIKI_CACHE_TTL = 7 * 24 * 3600
_wiki_lock = threading.Lock()
_wiki_dirty = False
_wiki_cache: dict[str, list[Any]]  # khoá truy vấn -> [thời điểm, JSON trả về]
try:
    _wiki_cache = json.loads(WIKI_CACHE_PATH.read_text(encoding="utf-8"))
except Exception:
    _wiki_cache = {}


def _save_wiki_cache() -> None:
    global _wiki_dirty
    # V5.39: ghi file TRONG khoá và file tạm riêng mỗi tiến trình — trước đây nhiều luồng web / nhiều
    # script chạy song song cùng ghi một "wiki_cache.tmp", có thể làm hỏng file cache.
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
        except Exception:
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
    # Bỏ các mục cuối bài: "Xem thêm" liệt kê địa danh KHÁC (25/9: hỏi số tầng
    # Bitexco nhận câu về tháp đôi 81 tầng ở quận 8 trong mục Xem thêm)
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


# Remove complete phrases, rather than individual words such as "Thành" in
# "Bến Thành" or "Hồ" in a person's name. Place types are not distinguishing
# evidence: two churches or two museums can share all those words.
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
    # Wikipedia also uses the shorter "Bưu điện Sài Gòn". Retain its city
    # here: a type-only name must never match the post office in another city.
    return _remove_title_phrases(norm(title), ("trung tam", "central"))


@lru_cache(maxsize=256)
def _place_title_forms(names: tuple[str, ...]) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple((_full_title_key(name), _title_core(name)) for name in names if name)


def is_about_place(place: Place, title: str) -> bool:
    """Accept a declared alias or the same complete distinguishing name.

    Partial name overlap is unsafe (Giác Lâm vs Giác Viên, Đức Bà vs Tân
    Định). Extra distinguishing words also reject a namesake in another city.
    Names containing only a place type and city require the full title.
    """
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
    # For a natural-language question, pairing it with the known place can find
    # a relevant Wikivoyage/Wikipedia result without forcing a local QA fact.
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
    """Câu về vé/giờ phải chứa MẪU giờ (7h30, 8:00, 8 giờ, 9 am) hoặc MẪU giá
    (40.000đ, 5 USD) — không thì chỉ là câu cùng bài chứ không trả lời câu hỏi
    (25/9: hỏi giờ mở cửa Bưu điện nhận câu "...người Sài Gòn bấy giờ... năm 1864")."""
    pattern = _HOURS_RE if intent == "opening_hours" else _PRICE_RE
    return bool(pattern.search(sentence))


_QUANTITY_Q_RE = re.compile(r"\bbao nhiêu\b|\bmấy\b")  # có dấu: "mấy" khác "máy"


# Hư từ / từ hỏi / từ chung chỉ công trình — không mang nội dung câu hỏi.
_Q_STOP = set("""
có không là gì nào này đây đó kia nơi chỗ ở đâu bao nhiêu mấy thế sao được của và
với về cho tôi mình bạn em anh chị ai khi lúc hay hoặc thì mà rồi chưa đã đang sẽ
các những một cái con chiếc nhà toà tòa công trình địa điểm điểm đi đến tới vào ra
làm như nhất rất nhiều ít bị hỏi biết muốn cần nên phải ạ nhỉ vậy nhé hả thể
""".split())


def _tokens(text: str | None) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", (text or "").lower()))


def _relevant_to_question(sentence: str, question: str, intent: str, place: Place, source: str) -> bool:
    """V5.10: câu Wikipedia phải thực sự nói về điều được hỏi. Trước đây chỉ
    cần chứa tên địa danh là đạt ngưỡng (name_score = 2 > 1,2), nên 25/9: "Có
    wifi miễn phí không?" nhận câu lịch sử; "Mấy giờ mở cửa?" (Nhà thờ Đức Bà)
    nhận câu giờ đổ chuông; "bao nhiêu phòng" nhận câu về quyết định số 709.

    Câu tiếng Việt: chứa >= min(2, số từ nội dung) từ nội dung của câu hỏi (bỏ
    hư từ và tên địa danh; so có dấu để "cửa" khác "của"). Câu tiếng Anh (enwiki,
    wikivoyage): không so được từ tiếng Việt -> phải khớp gợi ý của ý định."""
    lower = unicodedata.normalize("NFC", sentence.lower())
    hints = INTENT_SENTENCE_HINTS.get(intent) or []
    if source != "viwiki":
        return any(h in lower for h in hints)
    # Câu hỏi thực tế (tiện ích, đường đi, quy định...): câu tiếng Việt cũng phải chứa gợi ý
    # của đúng ý định — 26/9 "Có bãi đậu ô tô gần cổng không?" (Đầm Sen) nhận câu về trò
    # chơi "xe ô tô điện" vì "ô", "tô" được đếm là hai từ trùng.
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
    from fast_qa_engine import answer_matches_type, expected_answer_type, fact_matches_question

    # V5.10: câu hỏi số lượng ("bao nhiêu phòng", "cao mấy mét") chỉ nhận câu có
    # CHỮ SỐ — 25/9 hỏi "có bao nhiêu phòng?" (Dinh Độc Lập) nhận câu về cơ quan
    # quản lý dinh, không có con số nào.
    q_lower = unicodedata.normalize("NFC", (question or "").lower())
    needs_number = bool(_QUANTITY_Q_RE.search(q_lower))
    # "bao nhiêu phòng" -> phải có "<số> phòng" (không thì "Văn phòng Chính phủ" +
    # "số 709" cũng lọt); "cao bao nhiêu?" (không có danh từ) -> chỉ cần có số.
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
            if needs_number and not number_re.search(unicodedata.normalize("NFC", sent.lower())):
                continue
            if intent in {"ticket", "opening_hours"} and not _answers_time_sensitive(sent, intent):
                continue
            if not _relevant_to_question(sent, question, intent, place, source):
                continue
            score = _sentence_score(sent, question, intent, place)
            ranked.append((score, source, title, i, sent))

    ranked.sort(key=lambda x: x[0], reverse=True)
    if not ranked or ranked[0][0] < 1.2:
        return None

    chosen: list[str] = []
    seen: set[str] = set()
    sources: list[tuple[str, str]] = []

    # Relevant sentence first, then at most two other strong sentences.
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
        if len(chosen) >= 3:
            break

    if not chosen:
        return None

    # For access questions, make the response sound directly tied to the user's
    # question instead of dumping a generic encyclopedia paragraph.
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
    """Use manually verified, time-sensitive practical facts before generic RAG."""
    intent = intent or detect_practical_intent(question)
    if not intent:
        return None

    lid: str = place.get("id", "")
    item = _sub(PRACTICAL_INFO, lid)
    facts = _sub(item, "facts")

    # "Can I enter/go inside/go up?" maps to access.
    lookup_intent = intent
    if lookup_intent == "visit" and "access" in facts:
        q = norm(question)
        if any(x in q for x in ["vao", "ben trong", "len tren", "len day", "cach len"]):
            lookup_intent = "access"

    fact: dict[str, Any] | None = facts.get(lookup_intent)
    if not fact and lookup_intent == "construction_date" and re.search(
            r"\b(trung tu|tu bo|sua chua|phuc che|cai tao)\b", norm(question)):
        from fast_qa_engine import answer_matches_type, fact_matches_question

        # Visitor facts may already record a restoration date. Reuse that
        # verified evidence instead of going online or returning the build date.
        fact = next((candidate for candidate in facts.values()
                     if answer_matches_type(candidate.get("answer", ""), "time")
                     and fact_matches_question(question, "", candidate.get("answer", ""), place)), None)
    if not fact:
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
    from fast_qa_engine import detect_intent
    intent = intent or detect_practical_intent(question) or detect_intent(question)

    practical = answer_practical_local(place, question, intent=intent)
    if practical:
        return practical

    if allow_external is None:
        allow_external = os.getenv("ALLOW_EXTERNAL_LOOKUP", "1") == "1"
    if not allow_external:
        return None

    queries = _candidate_queries(place, question, intent)

    # V5.10: lọc theo TIÊU ĐỀ trước khi tải bài (trước đây tải tới ~40 bài rồi
    # mới để is_about_place loại), mỗi wiki dừng khi đã có 2 bài đúng địa danh,
    # và có cache. Gọi TUẦN TỰ: Wikimedia trả 429 khi gọi API song song (đã thử).
    docs: list[tuple[str, str, str]] = []
    seen_pages: set[tuple[str, str]] = set()
    for source, api in WIKIS:
        found = 0
        for qi, query in enumerate(queries):
            if qi >= 2 and found == 0:
                break  # tên + tên tiếng Anh không ra bài nào -> wiki này không có bài
            try:
                hits = _search(api, query, limit=3)
            except Exception:
                continue
            for title in hits[:2]:
                if (source, title) in seen_pages or not is_about_place(place, title):
                    continue
                seen_pages.add((source, title))
                try:
                    text = _extract(api, title)
                except Exception:
                    continue
                if text:
                    docs.append((source, title, text))
                    found += 1
            if found >= 2 or len(docs) >= 8:
                break
        if len(docs) >= 8:
            break

    _save_wiki_cache()
    return _compose_answer(place, question, intent, docs)


def is_obviously_off_domain(question: str) -> bool:
    """
    The project can answer questions outside the hand-authored QA set as long as
    they are still about the recognized place/travel experience. It should not
    pretend to be a universal assistant.
    """
    q = norm(question)
    off = [
        "viet code", "code java", "giai phuong trinh", "lam bai tap",
        "chinh tri", "chung khoan", "bitcoin", "dich sang tieng anh",
        "ke chuyen", "viet email"
    ]
    return any(x in q for x in off)
