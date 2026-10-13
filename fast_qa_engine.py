
import json
import re
import time
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

# Kiểu dữ liệu (dict đọc từ JSON): một địa danh, một cặp hỏi–đáp (kèm trường chỉ mục _intent, _keys…),
# một kết quả trả lời.
Place = dict[str, Any]
Row = dict[str, Any]
Answer = dict[str, Any]

ROOT = Path(__file__).resolve().parent
META = ROOT / "vqa_dataset" / "data" / "metadata"
LANDMARKS: list[Place] = json.loads((META / "landmarks.json").read_text(encoding="utf-8"))
QA_DATA: list[Row] = json.loads((META / "vqa_dataset.json").read_text(encoding="utf-8"))
# V5.16: cách hỏi khác cho từng câu Q&A (khoá phụ, cùng trỏ một đáp án) — xem file
_ALT_PATH = META / "qa_alt_questions.json"
ALT_QUESTIONS: dict[str, list[str]] = (json.loads(_ALT_PATH.read_text(encoding="utf-8"))["items"]
                                       if _ALT_PATH.exists() else {})

LANDMARK_BY_NAME: dict[str, Place] = {x["landmark"]: x for x in LANDMARKS}
LANDMARK_BY_ID: dict[str, Place] = {x["id"]: x for x in LANDMARKS}


def norm(s: str | None) -> str:
    s = (s or "").lower().strip().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def has_any(q: str, phrases: Iterable[str]) -> bool:
    return any(p in q for p in phrases)


# ---------------------------------------------------------------------------
# V5.16: kiểm tra LOẠI ĐÁP ÁN. Câu hỏi "năm nào / bao nhiêu / địa chỉ" mà nhận câu
# trả lời không có mốc thời gian / con số / tên đường thì chắc chắn sai (bộ 212 câu:
# "Toà nhà hoàn thành trong giai đoạn nào?" -> "Mái vòm lớn...", "Địa chỉ của chùa?"
# -> "Ngôi tháp 7 tầng"). Chỉ lọc khi chắc chắn về loại: "khi nào" đơn lẻ có thể hỏi
# dịp/mùa ("khi nào phố đông vui nhất") nên chỉ tính khi đi với động từ xây dựng.
_TIME_Q = re.compile(r"\b(nam nao|nam bao nhieu|nam may|ngay nao|thang nao|giai doan nao|tu bao gio|tu nam nao)\b")
# "khi nào / thời điểm nào / thời gian nào" cũng có thể hỏi dịp ("thời điểm nào trong năm
# phố nhộn nhịp nhất") -> chỉ là câu hỏi mốc thời gian khi đi với động từ xây dựng/ra đời.
_TIME_SOFT_Q = re.compile(r"\b(khi nao|thoi diem nao|thoi gian nao|luc nao|bao gio)\b")
_EVENT_VERBS = re.compile(
    r"\b(xay|xay dung|hoan thanh|hoan tat|khanh thanh|thanh lap|ra doi|khai truong|dao"
    r"|dung|cung hien|mo rong|dong tho|khoi cong|lap|co tu|thi cong|nien dai|bat dau|hinh thanh|xuat hien"
    r"|trung tu|tu bo|sua chua|phuc che|cai tao)\b"
)
_NUMBER_Q = re.compile(r"\bbao nhieu\b(?! tien)|\bmay (tang|met|km|ha|phong|thap|hien vat)\b")
_ADDRESS_Q = re.compile(r"\b(dia chi|so nha|so may)\b")
_TYPE_ANSWER = {
    "time": re.compile(r"\d{3,4}|the ky|thap nien|khang chien|\bthoi\b|trieu"),
    "number": re.compile(r"\d|\b(mot|hai|ba|bon|sau|bay|tam|chin|muoi|tram|nghin|ngan|trieu)\b"),
    "address": re.compile(r"\b(duong|pho|xa lo|quoc lo|so \d+|\d+)\b"),
}


def expected_answer_type(question: str) -> str | None:
    q = norm(question)
    if _TIME_Q.search(q) or (_TIME_SOFT_Q.search(q) and _EVENT_VERBS.search(q)):
        return "time"
    if _ADDRESS_Q.search(q):
        return "address"
    if _NUMBER_Q.search(q):
        return "number"
    return None


def answer_matches_type(answer: str, atype: str | None) -> bool:
    return atype is None or bool(_TYPE_ANSWER[atype].search(norm(answer)))


# Từ khoá của ý định thực tế nhưng câu hỏi thật ra hỏi nội dung/lịch sử:
# "Bảo tàng mở cửa đón khách lần đầu vào ngày nào?", "Bước vào bên trong sẽ thấy gì?",
# "Người dân hay tới đây để làm gì?".
INTENT_VETO = {
    # V5.21: "Kiến trúc sư lấy Ý TƯỞNG từ loài hoa nào…" hỏi cảm hứng thiết kế, không hỏi người thiết kế
    "architect": re.compile(r"\b(y tuong|cam hung)\b"),
    "opening_hours": re.compile(r"\b(lan dau|ngay nao|nam nao|tu nam|tu ngay|chinh thuc|khai truong|hoat dong tu)\b"),
    "access": re.compile(r"\b(thay gi|co gi|xem gi|xem duoc gi|trung bay)\b"),
    "directions": re.compile(r"\blam gi\b"),
    "transport": re.compile(r"\blam gi\b"),
    # "được xây THEO lối kiến trúc gì / phỏng theo chùa nào" không hỏi năm xây
    "construction_date": re.compile(
        r"\b(loi|kieu|phong cach) kien truc\b|\bkien truc (gi|nao)\b|\bphong theo\b|\bmo phong\b|\bgiong\b"
        r"|\btheo kieu\b"  # V5.37: "được xây theo kiểu chùa miền nào" hỏi kiểu, không hỏi năm
    ),
}


def vetoed(intent: str, q_norm: str) -> bool:
    v = INTENT_VETO.get(intent)
    if intent == "construction_date" and expected_answer_type(q_norm) == "time":
        return False
    return bool(v and v.search(q_norm))


# V5.21: câu hỏi DANH TÍNH có mô tả: "Ngôi chùa cổ ở Tân Bình này là chùa gì?", "Toà nhà cao
# nhất Việt Nam này tên gì?", "Lăng thờ Tả quân Lê Văn Duyệt là lăng gì?". Tập phát triển
# qa_dev_v521.json: 18/38 lỗi là loại này — luật cũ chỉ bắt "đây là … nào", nên câu bị so theo
# phần mô tả ("hình búp sen" -> câu Skydeck, "thờ Lê Văn Duyệt" -> câu "lăng thờ ai").
# Điều kiện: câu BẮT ĐẦU bằng danh từ nơi chốn và KẾT THÚC bằng "là <nơi chốn> gì/nào" hoặc
# "tên (là) gì". Không tính khi câu hỏi đặc điểm / tên cũ ("công trình nổi bật nhất của chùa
# là công trình nào", "trước đây tên là gì").
_PLACE_NOUN = (r"(?:ngoi chua|chua|bao tang|cay cau|cau|ngoi cho|cho|con pho|khu pho|pho|con duong|duong"
               r"|cong vien|ho|lang|ngoi den|den|nha tho|hoi quan|mieu|di tich|cot co|cong trinh|dia danh"
               r"|dia diem|toa nha|toa thap|toa|thap|khu du lich|khu vui choi|vuon bach thu|vuon thu"
               r"|vong xoay|khu|nha)")
_DESCRIPTIVE_IDENTITY_RE = re.compile(
    rf"^(?:cai |mot )?{_PLACE_NOUN}\b.*\b(?:la {_PLACE_NOUN} (?:gi|nao)|ten (?:la )?gi)"
    r"(?: (?:vay|the|a|ban|nhi|day))*$")
_DESCRIPTIVE_IDENTITY_VETO = re.compile(
    r"\b(noi bat|dac biet|dac trung|dac sac|truoc day|truoc kia|ngay xua|ten cu|ten khac|ten goi khac"
    r"|con goi|thoi phap|thoi nha nguyen)\b"
    # "Toà nhà nằm sát con SÔNG tên gì?" hỏi tên con sông, không phải tên toà nhà (tập 212 câu)
    r"|\b(?:song|kenh|rach|cong|nguoi|ong|ba|vi|vua|dai|tang) ten (?:la )?gi\b")


def is_descriptive_identity(q_norm: str) -> bool:
    return bool(_DESCRIPTIVE_IDENTITY_RE.search(q_norm)) and not _DESCRIPTIVE_IDENTITY_VETO.search(q_norm)


def detect_intent(question: str) -> str:
    q = norm(question)

    # Specific requests that also end in "tên gì / khi nào" must be routed
    # before the generic descriptive-identity and generic-time fallbacks.
    if has_any(q, ["con duoc goi bang ten", "duoc goi bang ten", "con duoc goi", "ten goi khac"]):
        return "alternate_name"
    if has_any(q, ["nhon nhip nhat", "dong vui nhat"]):
        return "seasonal_event"
    if has_any(q, ["roi ben nha rong", "ra di tim duong"]):
        return "historical_event"
    if "hang muc kien truc" in q:
        return "architecture_feature"

    # The final clause asks for the place's name; details before it describe
    # that place and must not become a nearby/architecture/history question.
    if is_descriptive_identity(q):
        return "identity"

    # Highly specific intents first
    rules = [
        ("river", ["dong song nao", "con song nao", "song nao"]),
        # V5.16: thêm từ đồng nghĩa hay gặp (kế bên, địa chỉ, dân gian gọi, che chở...).
        # Nhãn của câu Q&A trong kho cũng tính bằng hàm này nên hai phía luôn khớp nhau.
        ("nearby_landmark", ["cong trinh nao nam ngay canh", "cong trinh nao nam canh", "cong trinh nao ke ben",
                             "ke ben", "ngay canh", "canh ben", "sat ben", "ben canh"]),
        ("connects", ["noi lien hai diem", "noi hai diem", "ket noi hai diem", "noi lien hai diem nao",
                      "tu dau toi dau", "tu dau den dau"]),  # V5.21
        ("inside_place", ["trong khuon vien cua", "nam trong khuon vien"]),
        ("urban_area", ["khu do thi nao", "trong khu do thi nao", "nam trong khu do thi"]),
        ("street", ["con duong nao", "duong nao", "dau con duong", "dia chi", "so nha", "so may"]),
        ("name_origin", ["dat theo ai", "dat theo ten", "mang ten cua", "ten cua ai", "dat ten theo"]),
        ("alternate_name", ["ten goi khac", "ten khac", "con duoc goi", "con goi la",
                            "hay goi la", "thuong goi la", "dan gian goi", "mang ten gi",
                            "ten goi nao khac", "ten nao khac",
                            # V5.21: "trước đây tên là gì" (KHÔNG dùng "ten cu" — chuỗi con của "ten cua")
                            "truoc day ten", "truoc kia ten", "ngay xua ten"]),
        # V5.16: "Có phải Eiffel thiết kế không?" (hỏi có/không về người thiết kế)
        ("architect", ["kien truc su", "ai thiet ke", "nguoi thiet ke", "do ai thiet ke",
                       "thiet ke khong", "thiet ke phai khong", "nao thiet ke"]),
        ("builders", ["ai dao", "nguoi da dao", "ai xay dung", "nguoi xay dung"]),
        ("deity", ["tho vi than", "tho ai", "vi than nao", "tho nhan vat", "tho vi nao"]),
        ("protector", ["bao ho cho ai", "bao ho cho nhung ai", "che cho", "phu ho"]),
        ("religion", ["ton giao nao"]),
        ("belief", ["tin nguong nao", "theo tin nguong"]),
        ("community", ["cong dong nao"]),
        ("floor_count", ["bao nhieu tang", "co may tang", "so tang"]),
        ("height", ["chieu cao", "cao bao nhieu", "cao may met"]),
        ("length", ["tong chieu dai", "dai bao nhieu", "dai khoang bao nhieu"]),
        ("construction_date", [
            "xay dung vao", "xay vao", "duoc xay", "hoan thanh nam", "hoan thanh vao",
            "khanh thanh nam", "thanh lap nam", "thanh lap vao", "khoang nam nao",
            "duoc dao tu thoi ky", "thoi ky nao", "xay dung trong khoang",
            "xay luc nao", "xay khi nao", "duoc xay luc nao",
            "hoan tat", "giai doan nao", "nam bao nhieu",
            "khanh thanh", "dong tho", "co tu nam", "co tu thoi", "co tu bao gio"
        ]),
        ("architecture_style", [
            "phong cach kien truc", "mang phong cach", "kien truc cua nuoc nao",
            "theo phong cach gi", "kien truc cua", "kien truc theo phong cach",
            "loi kien truc", "kieu kien truc", "kien truc nao"
        ]),
        ("material_origin", ["gach xay", "nhap tu dau", "vat lieu"]),
        ("architecture_feature", [
            "dac diem kien truc", "dac diem noi bat", "diem dac trung", "tren mai",
            "mai cua", "thap dong ho", "dac trung tren mai",
            "cong trinh nao o cong chinh", "giup nhan dien", "khong gian trong anh co dac diem",
            "co dac diem gi", "phan mai", "hang muc kien truc"
        ]),
        ("design_inspiration", ["lay cam hung", "cam hung tu", "mo phong theo", "hinh mau", "phong theo",
                                "giong cong trinh nao", "giong chua nao",
                                "lay y tuong", "y tuong tu", "y tuong thiet ke"]),  # V5.21
        ("special_feature", ["diem dac biet", "nho ra o tang", "san dap truc thang", "nho ra"]),
        ("specific_gate", ["cong gi", "goi la cong gi", "cong co thap dong ho"]),
        ("observation_deck", ["dai quan sat", "skydeck", "dai quan sat ten gi"]),
        ("historical_use", ["truoc 1975", "truoc nam 1975", "truoc giai phong", "thoi nha nguyen",
                            "trieu nguyen", "tung la gi"]),
        ("conservation_function", ["doi voi dong thuc vat", "bao ton"]),
        ("access", [
            "lam sao de len", "cach len", "co the len", "len tren nay", "len day bang cach nao",
            "cach vao", "co the vao", "co the vao ben trong", "vao ben trong", "tham quan ben trong"
        ]),
        ("ticket", ["gia ve", "mua ve", "ve bao nhieu", "dat ve"]),
        ("opening_hours", ["gio mo cua", "may gio mo", "may gio dong", "mo cua luc", "tham quan luc nao"]),
        ("transport", ["di bang gi", "xe buyt", "xe bus", "metro", "phuong tien", "den day bang cach nao"]),
        ("visit", ["co the tham quan", "tham quan nhu the nao", "nen tham quan", "lam gi o day"]),
        ("visitor_use", ["nguoi dan dung de lam gi", "nguoi dan su dung", "tham quan cuoi tuan",
                         "den day de lam gi", "toi day de lam gi", "hay toi day", "hay den day"]),
        ("function", [
            "dung vao muc dich", "duoc dung vao muc dich", "dung de lam gi",
            "duoc dung de", "chuc nang gi", "su dung voi chuc nang", "hoat dong nhu", "chuc nang"
        ]),
        ("display_content", ["trung bay nhung noi dung", "trung bay ve van de", "trung bay gi"]),
        ("audience", ["doi tuong khach", "khach nao"]),
        ("products", ["ban nhung mat hang", "mat hang gi", "ban gi", "mua gi"]),
        ("seasonal_event", ["to chuc su kien gi", "vao dip tet"]),
        ("historical_event", ["gan lien voi su kien", "su kien lich su nao"]),
        ("historical_status", ["vi tri nhu the nao trong lich su", "lau doi nhat"]),
        ("place_type", ["loai hinh dia diem", "thuoc loai", "loai dia diem", "loai cong trinh", "loai hinh cong trinh",
                        "kieu dia diem"]),
        ("location", ["quan nao", "khu vuc nao", "nam o dau", "vi tri", "thuoc quan"]),
        ("visual_count", ["bao nhieu thap", "co may thap", "bao nhieu nguoi", "co may nguoi"]),
        ("visual", ["mau gi", "mau nao", "bien hieu ghi gi", "trong anh co gi", "nhin thay gi", "thoi tiet"]),
        ("identity", [
            "day la dia danh nao", "day la dia diem nao", "day la cong trinh nao",
            "cong trinh trong anh la gi", "cong trinh trong anh ten la gi",
            "toa nha trong anh ten la gi", "day la ngoi chua nao", "day la di tich nao",
            "buc anh nay chup dia danh nao", "buc anh nay chup", "dia diem trong anh la dau",
            "day la dia danh nao", "day la dia diem nao tai", "day la dia diem nao",
            "day la dau"
            # V5.21: bỏ "ten la gi" (khớp cả "trước đây tên là gì", "đài quan sát tên là gì");
            # câu "<nơi chốn> ... tên (là) gì / là <loại> gì" xem _DESCRIPTIVE_IDENTITY_RE
        ]),
        ("history", ["lich su", "y nghia"]),
        ("description", ["co gi noi bat", "noi bat", "gioi thieu", "thong tin", "mo ta"]),
    ]

    for intent, phrases in rules:
        hit = has_any(q, phrases)
        if intent == "identity" and not hit:
            hit = is_descriptive_identity(q)
        if intent == "architect" and not hit:
            # V5.21: "Có phải Eiffel thiết kế bưu điện không?" (có tân ngữ sau "thiết kế")
            hit = bool(re.search(r"\bco phai\b.*\bthiet ke\b", q))
        if hit and not vetoed(intent, q):
            return intent

    # Generic year questions after specific rules
    if "nam nao" in q or "khi nao" in q or expected_answer_type(q) == "time":
        return "construction_date"

    return "general"


def route_question(question: str) -> dict[str, Any]:
    intent = detect_intent(question)
    route = "visual" if intent in {"visual", "visual_count"} else ("identity" if intent == "identity" else "knowledge")
    return {
        "route": route,
        "intent": intent,
        "score": 1.0,
        "method": "fast_fine_grained_router",
    }


def question_similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    seq = SequenceMatcher(None, a, b).ratio()
    sa, sb = set(a.split()), set(b.split())
    jac = len(sa & sb) / max(1, len(sa | sb)) if sa and sb else 0.0

    # Extra boost when key answer-type words overlap
    important = {
        "kien truc", "thiet ke", "xay", "nam", "quan", "khu vuc", "chieu cao", "tang",
        "song", "trung bay", "tho", "ton giao", "tin nguong", "su kien", "muc dich",
        "chuc nang", "mat hang", "cong", "dai", "cam hung", "bao ho"
    }
    ia = {x for x in important if x in a}
    ib = {x for x in important if x in b}
    intent_overlap = 1.0 if ia and ib and ia & ib else 0.0
    return 0.52 * seq + 0.38 * jac + 0.10 * intent_overlap


_OVERLAP_STOP = {
    "la", "gi", "nao", "co", "cua", "duoc", "vao", "nam", "khi", "o", "day", "nay", "do", "the",
    "nhu", "bao", "nhieu", "may", "va", "cho", "nhung", "cac", "mot", "tu", "den", "toi", "trong",
    "ai", "sao", "vi", "khong", "hay", "thi", "ra", "len", "di", "de", "lam", "voi", "ve", "toa",
    "nha", "cong", "trinh", "dia", "danh", "diem", "noi", "chua", "tho", "khoang", "nguoi",
}


def answer_overlap(question: str, answer: str, skip: frozenset[str] = frozenset()) -> float:
    """Tỉ lệ từ nội dung của câu hỏi xuất hiện trong ĐÁP ÁN của câu Q&A (V5.16).
    Phân biệt các câu cùng loại: "Toà nhà hoàn thành năm nào?" nên nhận "... hoàn
    thành năm 1934" chứ không phải "Năm 1992" (năm thành lập bảo tàng). `skip` = các
    từ trong tên địa danh — "bảo tàng" trong câu hỏi không được kéo về đáp án "Đây là
    Bảo tàng Áo dài"."""
    qt = {t for t in norm(question).split() if t not in _OVERLAP_STOP and t not in skip and len(t) > 1}
    if not qt:
        return 0.0
    return len(qt & set(norm(answer).split())) / len(qt)


def rank_rows(question: str, rows: Iterable[Row], place: Place | None = None) -> list[tuple[float, Row]]:
    skip = frozenset(norm((place or {}).get("landmark", "")).split())
    return sorted(
        ((row_similarity(question, x)
          + 0.25 * answer_overlap(question, x.get("answer", ""), skip), x)
        for x in rows),
        key=lambda z: z[0],
        reverse=True,
    )


def row_similarity(question: str, row: Row) -> float:
    """Độ giống với câu Q&A = max theo câu gốc và các cách hỏi khác (V5.16)."""
    return max(question_similarity(question, k) for k in row.get("_keys") or [row.get("question", "")])


_FACT_EVENTS = {
    "restoration": re.compile(r"\b(trung tu|tu bo|sua chua|phuc che|cai tao|restored|restoration|renovated|renovation)\b"),
    "construction_start": re.compile(r"\b(khoi cong|dong tho|dat da|bat dau (xay|thi cong)|construction began|construction started)\b"),
    # Không dùng `dung` đơn lẻ: bỏ dấu làm "dựng" và "dùng" giống nhau,
    # khiến "đưa vào sử dụng" bị hiểu nhầm là hỏi sự kiện xây dựng.
    "construction": re.compile(
        r"\b(xay|xay dung|dung (?:cong trinh|toa nha|chua|nha tho|cot|thap)|built|constructed|construction)\b"
    ),
    "completion": re.compile(r"\b(hoan thanh|hoan tat|xay xong|khanh thanh|khai truong|completed|completion|inaugurated|inauguration|opened)\b"),
    "foundation": re.compile(r"\b(thanh lap|founded|established)\b"),
}
# These parts of a landmark have their own designers, dates and locations.
# Do not infer their facts from the building's otherwise compatible QA row.
_FACT_SUBJECTS = {
    "statue": re.compile(r"\b(tuong|statue|sculpture)\b"),
    "map": re.compile(r"\b(ban do|map|maps)\b"),
    "kitchen": re.compile(r"\b(nha bep|kitchen)\b"),
    "helipad": re.compile(r"\b(san dap truc thang|helipad)\b"),
    "bell_tower": re.compile(r"\b(thap chuong|bell tower)\b"),
    "stone_tower": re.compile(r"\b(thap da|stone tower)\b"),
    "clock": re.compile(r"\b(dong ho|clock)\b"),
    "gate": re.compile(r"\b(cong (chinh|nam|bac|dong|tay)|main gate|entrance gate|south gate|north gate)\b"),
}
_FACT_ROLES = {
    "architect": re.compile(r"\b(thiet ke|kien truc su|tac gia|dieu khac|architect|designed|designer|sculptor|sculpted)\b"),
    "builders": re.compile(r"\b(xay|dao|thi cong|built|builder|constructed|construction|excavated)\b"),
}


def _fact_subject_text(text: str) -> str:
    # Vietnamese "ý tưởng" (idea) shares the normalized word "tuong" with
    # "tượng" (statue); it is not a request about a separate object.
    # "khởi công năm ..." also contains "cong nam" after accent removal,
    # but does not ask about the south gate ("cổng Nam").
    return re.sub(
        r"\b(y tuong|bieu tuong|doi tuong|tu tuong|an tuong|khoi cong|thi cong|hoan cong)\b",
        "", norm(text)
    )


def fact_matches_question(question: str, fact_question: str | None, answer: str | None,
                          place: Place | None = None) -> bool:
    """Require explicit event/object evidence before reusing a landmark fact.

    Shared by lexical QA, semantic retrieval and external sentence selection.
    General paraphrases remain supported; specific dates and subobjects must
    be present in the original fact, rather than merely sharing its intent.
    """
    q = norm(question)
    intent = detect_intent(q)
    if intent == "identity":
        return True
    evidence = norm(f"{fact_question or ''} {answer or ''}")
    role = _FACT_ROLES.get(intent)
    if role and not role.search(evidence):
        return False
    if expected_answer_type(q) == "time":
        for event, pattern in _FACT_EVENTS.items():
            if not pattern.search(q):
                continue
            # A construction interval directly answers a generic completion
            # question: "xây dựng từ 1886 đến 1891" gives the completion year.
            construction_range = bool(
                event == "completion"
                and re.search(r"\b(xay|xay dung|thi cong)\b", evidence)
                and re.search(r"\btu (nam )?\d{3,4}\b.*\bden \d{3,4}\b", evidence)
            )
            if not construction_range and not pattern.search(evidence):
                return False
    subject_q = _fact_subject_text(q)
    subject_evidence = _fact_subject_text(evidence)
    place_text = _fact_subject_text(" ".join(
        str((place or {}).get(key) or "") for key in ("landmark", "english_alias")
    ))
    for pattern in _FACT_SUBJECTS.values():
        if (pattern.search(subject_q) and not pattern.search(place_text)
                and not pattern.search(subject_evidence)):
            return False
    return True


def _row_matches_question(question: str, row: Row, place: Place | None) -> bool:
    return fact_matches_question(question, row.get("question"), row.get("answer"), place)


def _missing_fact(place: Place, intent: str) -> Answer:
    return {
        "answer": f"Dữ liệu hiện tại chưa có thông tin đủ cụ thể để trả lời đúng trọng tâm câu hỏi này về {place['landmark']}.",
        "answer_source": "fast_no_matching_fact",
        "intent": intent,
        "matched_question": None,
        "qa_score": None,
        "focus_reason": f"missing:{intent}",
        "evidence": [],
    }


def build_index() -> defaultdict[str, list[Row]]:
    by_landmark: defaultdict[str, list[Row]] = defaultdict(list)
    for qa in QA_DATA:
        intent = detect_intent(qa.get("question", ""))
        row: Row = dict(qa)
        row["_intent"] = intent
        row["_norm_question"] = norm(qa.get("question", ""))
        row["_keys"] = [qa.get("question", "")] + ALT_QUESTIONS.get(qa.get("id", ""), [])
        row["_norm_keys"] = {norm(k) for k in row["_keys"]}
        row["_intents"] = {detect_intent(k) for k in row["_keys"]}
        by_landmark[qa.get("landmark", "")].append(row)
    return by_landmark


QA_INDEX = build_index()


def direct_metadata(place: Place, intent: str, question: str | None = None) -> str | None:
    if question and not fact_matches_question(question, "", "", place):
        return None
    if intent == "identity":
        return f"Đây là {place['landmark']}."
    if intent == "location" and place.get("district"):
        return place["district"]
    if intent == "place_type":
        return place.get("type") or place.get("category_group")
    return None


def intent_candidates(place: Place, intent: str) -> list[Row]:
    rows = QA_INDEX.get(place["landmark"], [])
    exact = [x for x in rows if intent in x["_intents"]]
    if exact:
        return exact

    compatible: dict[str, set[str]] = {
        "history": {"historical_event", "historical_use", "construction_date", "historical_status", "description"},
        "description": {"description", "architecture_feature", "architecture_style", "height", "floor_count"},
        "general": {"description", "general"},
        "architecture_feature": {
            "architecture_feature", "architecture_style", "description", "floor_count", "special_feature"
        },
    }
    allowed = compatible.get(intent, set())
    if allowed:
        rows2 = [x for x in rows if x["_intents"] & allowed]
        if rows2:
            return rows2
    return []


def broad_summary(place: Place) -> str:
    rows = QA_INDEX.get(place["landmark"], [])
    # Prefer concise, concrete highlights instead of raw metadata description.
    preferred = [
        "architecture_feature", "height", "floor_count", "historical_event",
        "construction_date", "function", "design_inspiration", "special_feature",
        "display_content", "description"
    ]
    chosen: list[str] = []
    seen: set[str] = set()
    for intent in preferred:
        for x in rows:
            if x["_intent"] == intent:
                ans = (x.get("answer") or "").strip()
                key = norm(ans)
                if ans and key not in seen:
                    chosen.append(ans)
                    seen.add(key)
                    if len(chosen) >= 3:
                        break
        if len(chosen) >= 3:
            break

    if chosen:
        # Keep broad answers concise.
        return " ".join(chosen[:3])
    desc = (place.get("description") or "").strip()
    return desc or f"Dữ liệu hiện chưa có mô tả chi tiết về {place['landmark']}."


@lru_cache(maxsize=1024)
def _cached_answer(landmark_id: str, question_norm: str) -> Answer:
    place = LANDMARK_BY_ID[landmark_id]
    question = question_norm
    intent = detect_intent(question)

    # 0) Exact normalized dataset question: return the supervised answer verbatim.
    landmark_rows = QA_INDEX.get(place["landmark"], [])
    for row in landmark_rows:
        if question in row["_norm_keys"] and _row_matches_question(question, row, place):
            return {
                "answer": row.get("answer", ""),
                "answer_source": "fast_exact_qa",
                "intent": row["_intent"],
                "matched_question": row.get("question"),
                "qa_score": 1.0,
                "focus_reason": f"exact_question:{row['_intent']}",
                "evidence": [{
                    "intent": row["_intent"],
                    "question": row.get("question"),
                    "answer": row.get("answer"),
                    "score": 1.0,
                    "source": "vqa_dataset.json",
                }],
            }

    direct = direct_metadata(place, intent, question)
    # V5.37: kho có câu cùng ý định (danh tính / quận) -> dùng câu trả lời soạn tay, đầy đủ hơn mẫu
    # cứng ("Đây là Dinh Độc Lập, còn gọi là Dinh Thống Nhất." thay vì "Đây là Dinh Độc Lập.";
    # "Khu vực Chợ Lớn, Quận 5." thay vì "Quận 5").
    kb_rows = [x for x in landmark_rows if intent in x["_intents"] and _row_matches_question(question, x, place)] if direct and intent in {"identity", "location"} else []
    if kb_rows:
        best_row = rank_rows(question, kb_rows, place)[0][1]
        return {
            "answer": best_row.get("answer", ""),
            "answer_source": "fast_intent_qa",
            "intent": intent,
            "matched_question": best_row.get("question"),
            "qa_score": 0.95,
            "focus_reason": f"kb_direct:{intent}",
            "evidence": [],
        }
    if direct:
        return {
            "answer": direct,
            "answer_source": "fast_direct_fact",
            "intent": intent,
            "matched_question": None,
            "qa_score": 1.0,
            "focus_reason": f"direct:{intent}",
            "evidence": [],
        }

    # Broad or unclassified questions: first try the closest supervised question.
    # This catches paraphrases that the rule router did not explicitly know.
    atype = expected_answer_type(question)
    if intent in {"description", "general"}:
        rows = [x for x in landmark_rows if answer_matches_type(x.get("answer", ""), atype)
                and _row_matches_question(question, x, place)]
        if rows:
            ranked_all = rank_rows(question, rows, place)
            best_row = ranked_all[0][1]
            # ngưỡng giữ nguyên thang cũ (chỉ độ giống câu hỏi); điểm đáp án chỉ để xếp hạng
            best_score = row_similarity(question, best_row)
            if best_score >= 0.40:
                return {
                    "answer": best_row.get("answer", ""),
                    "answer_source": "fast_lexical_qa",
                    "intent": best_row["_intent"],
                    "matched_question": best_row.get("question"),
                    "qa_score": round(float(best_score), 4),
                    "focus_reason": f"lexical_paraphrase:{best_row['_intent']}",
                    "evidence": [{
                        "intent": x["_intent"],
                        "question": x.get("question"),
                        "answer": x.get("answer"),
                        "score": round(float(sc), 4),
                        "source": "vqa_dataset.json",
                    } for sc, x in ranked_all[:3]],
                }

        summary = broad_summary(place)
        if not fact_matches_question(question, "", summary, place):
            return _missing_fact(place, intent)
        return {
            "answer": summary,
            "answer_source": "fast_focus_summary",
            "intent": intent,
            "matched_question": None,
            "qa_score": None,
            "focus_reason": f"summary:{intent}",
            "evidence": [],
        }

    candidates = [x for x in intent_candidates(place, intent) if answer_matches_type(x.get("answer", ""), atype)
                  and _row_matches_question(question, x, place)]
    if not candidates:
        return _missing_fact(place, intent)

    ranked = rank_rows(question, candidates, place)
    best = ranked[0][1]
    score = row_similarity(question, best)

    # After event/object filtering, a single fact of the exact requested
    # intent is unambiguous even when the paraphrase shares few literal words.
    exact_count = sum(1 for x in candidates if intent in x["_intents"])
    if exact_count == 1:
        score = max(score, 0.95)

    evidence: list[dict[str, Any]] = []
    for s, x in ranked[:3]:
        evidence.append({
            "intent": x["_intent"],
            "question": x.get("question"),
            "answer": x.get("answer"),
            "score": round(float(s), 4),
            "source": "vqa_dataset.json",
        })

    return {
        "answer": best.get("answer", ""),
        "answer_source": "fast_intent_qa",
        "intent": intent,
        "matched_question": best.get("question"),
        "qa_score": round(float(score), 4),
        "focus_reason": f"intent_match:{intent}",
        "evidence": evidence,
    }



def _clean_sentence(text: str | None) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text


def _focused_primary(place: Place, intent: str, answer: str | None) -> str:
    """Turn terse dataset fragments into a natural first sentence."""
    ans = _clean_sentence(answer)
    raw = (answer or "").strip()
    name = place["landmark"]

    if not raw:
        return ans

    if intent == "location":
        # Old direct metadata may only be "Quận 1".
        if norm(raw) == norm(place.get("district", "")) and place.get("district"):
            return f"{name} nằm tại {place['district']}, Thành phố Hồ Chí Minh."
    if intent == "place_type":
        return f"{name} là {raw.rstrip('.')}."
    if intent == "religion" and len(raw.split()) <= 5:
        return f"{name} thuộc {raw.rstrip('.')}."
    if intent == "belief" and len(raw.split()) <= 8:
        return f"{name} gắn với {raw.rstrip('.')}."
    if intent == "identity":
        return f"Đây là {name}."
    if intent == "construction_date" and not any(
        x in norm(raw) for x in ["xay", "khoi cong", "hoan thanh", "thanh lap", "khanh thanh"]
    ):
        return f"{name} có mốc thời gian liên quan là {raw.rstrip('.')}."
    return ans


RELATED_FACTS: dict[str, list[str]] = {
    "identity": [
        "location", "place_type", "architecture_feature", "architecture_style",
        "construction_date", "description"
    ],
    "location": [
        "nearby_landmark", "street", "urban_area", "river", "place_type", "description"
    ],
    "construction_date": [
        "historical_event", "historical_status", "architecture_style",
        "architecture_feature", "description"
    ],
    "architecture_style": [
        "architecture_feature", "material_origin", "architect",
        "construction_date", "description"
    ],
    "architecture_feature": [
        "architecture_style", "material_origin", "design_inspiration",
        "special_feature", "description"
    ],
    "history": [
        "construction_date", "historical_event", "historical_use",
        "historical_status", "description"
    ],
    "historical_event": [
        "construction_date", "historical_use", "historical_status", "description"
    ],
    "height": ["floor_count", "architecture_feature", "special_feature", "description"],
    "floor_count": ["height", "architecture_feature", "special_feature", "description"],
    "religion": ["belief", "deity", "protector", "community", "location", "description"],
    "belief": ["religion", "deity", "protector", "community", "description"],
    "deity": ["religion", "belief", "protector", "description"],
    "place_type": ["function", "location", "architecture_feature", "description"],
    "function": ["place_type", "display_content", "visitor_use", "description"],
    "display_content": ["function", "place_type", "description"],
    "description": [
        "architecture_feature", "architecture_style", "construction_date",
        "historical_event", "function", "special_feature"
    ],
    "general": [
        "architecture_feature", "construction_date", "historical_event",
        "function", "location", "description"
    ],
}


def _supplemental_answers(place: Place, primary_intent: str, primary_answer: str, max_items: int = 2) -> list[str]:
    rows = QA_INDEX.get(place["landmark"], [])
    wanted = RELATED_FACTS.get(primary_intent, ["description", "location", "place_type"])
    primary_norm = norm(primary_answer)
    out: list[str] = []
    seen: set[str] = {primary_norm}

    for wanted_intent in wanted:
        for row in rows:
            if row["_intent"] != wanted_intent:
                continue
            ans = _clean_sentence(row.get("answer", ""))
            key = norm(ans)
            if not ans or not key or key in seen:
                continue
            # Don't append a near-duplicate of the main answer.
            if primary_norm and SequenceMatcher(None, primary_norm, key).ratio() > 0.78:
                continue
            out.append(ans)
            seen.add(key)
            break
        if len(out) >= max_items:
            break

    # Mô tả tổng quát chỉ dùng làm "cứu cánh" khi thật sự thiếu sự kiện rời
    # (ví dụ landmark chỉ có 1 fact liên quan trong QA_INDEX). Tách mô tả
    # thành TỪNG CÂU và chỉ thêm câu nào chưa được nhắc tới ở các fact đã
    # chọn — so khớp câu-với-câu (độ dài tương đương) thay vì so cả đoạn
    # mô tả dài với 1 câu ngắn, vì cách so cả đoạn khiến tỉ lệ giống bị
    # tính thấp giả tạo (do lệch độ dài) và bộ lọc chống trùng bị lọt lưới.
    MIN_FACTS_BEFORE_DESCRIPTION_FALLBACK = 2
    if len(out) < MIN_FACTS_BEFORE_DESCRIPTION_FALLBACK:
        desc = place.get("description", "") or ""
        desc_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", desc) if s.strip()]
        for sent in desc_sentences:
            sent_clean = _clean_sentence(sent)
            key = norm(sent_clean)
            if not sent_clean or key in seen:
                continue
            is_duplicate = any(
                SequenceMatcher(None, key, existing).ratio() > 0.6
                for existing in seen
            )
            if is_duplicate:
                continue
            out.append(sent_clean)
            seen.add(key)
            if len(out) >= MIN_FACTS_BEFORE_DESCRIPTION_FALLBACK:
                break

    return out[:max_items]


def expand_focused_answer(place: Place, question: str, result: Answer) -> str:
    """
    First sentence answers the user's intent directly.
    Then add up to a few grounded facts from the same landmark.
    No free-form generation = no new hallucinated facts.
    """
    intent = result.get("intent") or detect_intent(question)

    # Kiểm tra "không có dữ liệu khớp" TRƯỚC khi đưa qua _focused_primary() —
    # nếu không, thông báo "chưa có thông tin" sẽ bị mẫu câu construction_date/
    # religion/... bọc lại thành câu vô nghĩa kiểu "...có mốc thời gian liên
    # quan là Dữ liệu hiện tại chưa có thông tin...".
    if result.get("answer_source") == "fast_no_matching_fact":
        return _clean_sentence(result.get("answer", ""))

    primary = _focused_primary(place, intent, result.get("answer", ""))
    supplements = _supplemental_answers(place, intent, primary, max_items=4)

    parts: list[str] = [primary] if primary else []
    for fact in supplements:
        if fact and norm(fact) not in {norm(x) for x in parts}:
            parts.append(fact)

    # Keep answers readable: usually 2–4 sentences depending on the stored facts.
    return " ".join(parts).strip()



def answer_known_fast(place: Place, question: str, route_info: dict[str, Any] | None = None) -> Answer:
    started = time.perf_counter()
    route_info = route_info or route_question(question)
    result = dict(_cached_answer(place["id"], norm(question)))

    # V5.1: answer the exact question first, then add grounded context.
    result["answer"] = expand_focused_answer(place, question, result)

    result["route"] = route_info
    result["retrieval_score"] = result.pop("qa_score", None)
    result["rerank_score"] = None
    result["elapsed_qa"] = round(time.perf_counter() - started, 6)
    return result
