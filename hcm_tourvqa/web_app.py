import io as _io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    if isinstance(_stream, _io.TextIOWrapper):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

import base64
import hashlib
import json
import os
import re
import secrets
import threading
import time
import traceback
import unicodedata
import warnings
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

_HF = Path(__file__).resolve().parents[1] / ".hf_home"
os.environ.setdefault("HF_HOME", str(_HF))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (_HF / "hub" / "models--openai--clip-vit-base-patch32").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from flask import Flask, Response, jsonify, request, send_file
from PIL import Image

from .ai_engine import (
    ALLOW_EXTERNAL_LOOKUP,
    ENABLE_OCR,
    ENABLE_VLM,
    INDEX_PATH,
    LANDMARKS,
    QA_DATA,
    RECOG_THRESHOLD_INFO,
    RECOG_THRESHOLDS,
    analyze,
    describe_unknown,
    open_upload,
)
from .fast_qa_engine import LANDMARKS as PLACES
from .general_knowledge_engine import PRACTICAL_INFO

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
BAD_IMAGE = "Không đọc được ảnh này. Hãy thử một ảnh JPG hoặc PNG khác."
SERVER_BUSY = "Hệ thống đang gặp sự cố, hãy thử lại sau ít phút."
IMAGE_EXPIRED = "Máy chủ không còn giữ ảnh này, web sẽ gửi lại ảnh."
TOO_MANY = "Bạn gửi hơi nhanh, hãy đợi một chút rồi thử lại."
SERVER_QUEUE_FULL = "Máy chủ đang xử lý nhiều ảnh cùng lúc, bạn thử lại sau vài giây."

Image.MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "64000000"))
warnings.simplefilter("error", Image.DecompressionBombWarning)
_INFERENCE = threading.BoundedSemaphore(max(1, int(os.getenv("MAX_CONCURRENT_INFERENCE", "2"))))
INFERENCE_WAIT_SECONDS = float(os.getenv("INFERENCE_WAIT_SECONDS", "20"))
RATE_LIMITS: dict[str, tuple[int, float]] = {
    "/api/answer": (int(os.getenv("RATE_ANSWER_PER_MIN", "30")), 60.0),
    "/api/describe": (int(os.getenv("RATE_DESCRIBE_PER_MIN", "10")), 60.0),
    "/api/feedback": (int(os.getenv("RATE_FEEDBACK_PER_10MIN", "5")), 600.0),
}
_rate_hits: dict[tuple[str, str], "deque[float]"] = {}
_rate_lock = threading.Lock()
ALLOW_FILE_ORIGIN = os.getenv("ALLOW_FILE_ORIGIN", "1") == "1"

IMAGE_CACHE_BYTES = int(os.getenv("IMAGE_CACHE_MB", "64")) * 1024 * 1024
_image_cache: "OrderedDict[str, bytes]" = OrderedDict()
_image_cache_lock = threading.Lock()


class ImageExpired(Exception):
    pass


def _describe_enabled():
    from . import open_world_engine
    return ENABLE_VLM and (open_world_engine.vlm_can_answer_questions()
                           or os.getenv("SHOW_IMAGE_DESCRIPTION", "0") == "1")


def _remember_image(data: bytes) -> str:
    image_id = secrets.token_urlsafe(16)
    with _image_cache_lock:
        _image_cache[image_id] = data
        _image_cache.move_to_end(image_id)
        total = sum(len(v) for v in _image_cache.values())
        while total > IMAGE_CACHE_BYTES and len(_image_cache) > 1:
            total -= len(_image_cache.popitem(last=False)[1])
    return image_id


def _has_image() -> bool:
    return "image" in request.files or bool(request.form.get("image_id"))


def _read_image() -> tuple[Image.Image, str]:
    upload = request.files.get("image")
    if upload is not None:
        data = upload.read()
        image = open_upload(_io.BytesIO(data))
        return image, _remember_image(data)
    image_id = (request.form.get("image_id") or "").strip()
    with _image_cache_lock:
        cached = _image_cache.get(image_id)
        if cached is not None:
            _image_cache.move_to_end(image_id)
    if cached is None:
        raise ImageExpired
    return open_upload(_io.BytesIO(cached)), image_id


@app.errorhandler(413)
def too_large(_exc: Exception):
    return jsonify({"error": "Ảnh lớn quá (tối đa 20 MB). Hãy chọn ảnh nhỏ hơn."}), 413


def _client_ip() -> str:
    ip = request.remote_addr or "?"
    if ip in {"127.0.0.1", "::1"}:
        ip = request.headers.get("CF-Connecting-IP", ip)
    return ip


@app.before_request
def rate_limit() -> Response | tuple[Response, int] | None:
    rule = RATE_LIMITS.get(request.path)
    if request.method != "POST" or not rule or rule[0] <= 0:
        return None
    limit, window = rule
    now = time.monotonic()
    with _rate_lock:
        hits = _rate_hits.setdefault((request.path, _client_ip()), deque())
        while hits and now - hits[0] > window:
            hits.popleft()
        if len(hits) >= limit:
            return jsonify({"error": TOO_MANY, "code": "rate_limited"}), 429
        hits.append(now)
        if len(_rate_hits) > 5000:
            for key in [k for k, v in _rate_hits.items() if not v or now - v[-1] > 600]:
                del _rate_hits[key]
    return None


def _inline_script_hashes() -> str:
    try:
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    except OSError:
        return ""
    return " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode('utf-8')).digest()).decode()}'"
                    for s in re.findall(r"<script>(.*?)</script>", html, flags=re.S))


CONTENT_SECURITY_POLICY = (
    f"default-src 'self'; script-src 'self' {_inline_script_hashes()}; style-src 'self' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; img-src 'self' blob: data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)


@app.after_request
def security_headers(resp: Response) -> Response:
    if (ALLOW_FILE_ORIGIN and request.path.startswith(("/api/", "/samples/"))
            and request.headers.get("Origin") == "null"):
        resp.headers["Access-Control-Allow-Origin"] = "null"
        resp.headers["Vary"] = "Origin"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Permissions-Policy"] = "geolocation=(), microphone=(), payment=()"
    if resp.mimetype == "text/html":
        resp.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    return resp


@app.get("/")
def index():
    return send_file(WEB_DIR / "index.html")


_VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"
APP_VERSION = _VERSION_FILE.read_text(encoding="utf-8").strip() if _VERSION_FILE.exists() else "?"


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "version": APP_VERSION,
        "landmarks": len(LANDMARKS),
        "qa_pairs": len(QA_DATA),
        "image_index": INDEX_PATH.exists(),
        "ocr_enabled": ENABLE_OCR,
        "vlm_enabled": ENABLE_VLM,
        "external_lookup_enabled": ALLOW_EXTERNAL_LOOKUP,
        "recognition_thresholds": RECOG_THRESHOLD_INFO.get("source"),
        "recognition_threshold_values": RECOG_THRESHOLDS,
        "recognition_warnings": RECOG_THRESHOLD_INFO.get("warnings", []),
        "engine": "CLIP known-set + Open-world VLM + Wikipedia + FAST intent QA",
    })


@app.post("/api/answer")
def answer_api():
    if not _has_image():
        return jsonify({"error": "Bạn chưa chọn ảnh."}), 400
    question = (request.form.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Bạn chưa nhập câu hỏi."}), 400
    try:
        image, image_id = _read_image()
    except ImageExpired:
        return jsonify({"error": IMAGE_EXPIRED, "code": "image_expired"}), 410
    except Exception:
        return jsonify({"error": BAD_IMAGE}), 400
    if not _INFERENCE.acquire(timeout=INFERENCE_WAIT_SECONDS):
        return jsonify({"error": SERVER_QUEUE_FULL, "code": "busy"}), 503
    try:
        result = analyze(image, question, defer_open_world=True)
        result["question"] = question
        result["image_id"] = image_id
        if result.get("known"):
            card = place_card(str(result.get("landmark", "")))
            if card:
                result["place_card"] = card
        return jsonify(result)
    except Exception:
        traceback.print_exc()
        return jsonify({"error": SERVER_BUSY}), 500
    finally:
        _INFERENCE.release()


@app.post("/api/describe")
def describe_api():
    if not _has_image():
        return jsonify({"error": "Bạn chưa chọn ảnh."}), 400
    question = (request.form.get("question") or "").strip()
    try:
        image, _ = _read_image()
    except ImageExpired:
        return jsonify({"error": IMAGE_EXPIRED, "code": "image_expired"}), 410
    except Exception:
        return jsonify({"error": BAD_IMAGE}), 400
    if not _INFERENCE.acquire(timeout=INFERENCE_WAIT_SECONDS):
        return jsonify({"error": SERVER_QUEUE_FULL, "code": "busy"}), 503
    try:
        return jsonify(describe_unknown(image, question))
    except Exception:
        traceback.print_exc()
        return jsonify({"error": SERVER_BUSY}), 500
    finally:
        _INFERENCE.release()


_TIME = r"(\d{1,2})(?::|h|g)(\d{2})?"
_HOURS_RANGE = re.compile(_TIME + r"\s*(?:–|-|—|đến|tới)\s*" + _TIME)
_NO_TICKET = re.compile(r"không (?:bán|thu|mất) vé|không thu phí", re.I)
_PRICE = re.compile(r"\d{1,3}(?:[.,]\d{3})+\s?(?:đ|đồng)")
_PLACE_BY_NAME: dict[str, dict[str, Any]] = {str(p.get("landmark", "")): p for p in PLACES}


def _maps_url(name: str) -> str:
    return "https://www.google.com/maps/search/?api=1&query=" + quote(f"{name}, Thành phố Hồ Chí Minh")


def _fact(lid: str, key: str) -> dict[str, Any] | None:
    item: Any = PRACTICAL_INFO.get(lid)
    facts: Any = cast(dict[str, Any], item).get("facts") if isinstance(item, dict) else None
    fact: Any = cast(dict[str, Any], facts).get(key) if isinstance(facts, dict) else None
    return cast(dict[str, Any], fact) if isinstance(fact, dict) else None


def _short_hours(text: str) -> str | None:
    ranges = {(f"{a}:{b or '00'}", f"{c}:{d or '00'}") for a, b, c, d in _HOURS_RANGE.findall(text)}
    if len(ranges) != 1:
        return None
    start, end = next(iter(ranges))
    return f"{start}–{end}"


def _short_ticket(text: str) -> str | None:
    if "suất biểu diễn" in text:
        return "Theo suất biểu diễn"
    if _NO_TICKET.search(text) and not _PRICE.search(text):
        return "Không bán vé"
    return None


def _first_sentence(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    m = re.search(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9])", text)
    first = text[:m.start()] if m else text
    return first if len(first) <= limit else first[:limit].rsplit(" ", 1)[0] + "…"


def place_card(name: str) -> dict[str, Any] | None:
    place = _PLACE_BY_NAME.get(name)
    if not place:
        return None
    lid = str(place.get("id", ""))
    district = str(place.get("district", ""))
    ticket, hours = _fact(lid, "ticket"), _fact(lid, "opening_hours")
    ticket_text = str(ticket.get("answer") or "") if ticket else None
    hours_text = str(hours.get("answer") or "") if hours else None
    short_ticket = _short_ticket(ticket_text) if ticket_text else None
    if short_ticket == "Không bán vé" and ticket and not ticket.get("source_url"):
        short_ticket = "Thường không bán vé"
    nearby = [p for p in PLACES if p.get("district") == district and p.get("id") != lid][:3]
    return {
        "type": str(place.get("type") or place.get("category_group") or ""),
        "district": district,
        "summary": _first_sentence(str(place.get("description", ""))),
        "maps_url": _maps_url(name),
        "ticket": short_ticket,
        "has_ticket_info": ticket_text is not None,
        "hours": _short_hours(hours_text) if hours_text else None,
        "has_hours_info": hours_text is not None,
        "nearby": [{"name": str(p.get("landmark", "")), "maps_url": _maps_url(str(p.get("landmark", "")))}
                   for p in nearby],
    }


def _fold(text: str) -> str:
    s = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


@app.get("/api/landmarks")
def landmarks_api():
    rows = [{"name": str(p.get("landmark", "")), "district": str(p.get("district", ""))} for p in LANDMARKS]
    return jsonify({"landmarks": sorted(rows, key=lambda r: _fold(r["name"]))})


FEEDBACK_ENABLED = os.getenv("FEEDBACK_ENABLED", "1") == "1"
FEEDBACK_PATH = Path(os.getenv("FEEDBACK_LOG", str(ROOT / "artifacts" / "user_feedback.jsonl")))
FEEDBACK_MAX_BYTES = 5 * 1024 * 1024
_feedback_lock = threading.Lock()


@app.post("/api/feedback")
def feedback_api():
    if not FEEDBACK_ENABLED:
        return jsonify({"error": "Máy chủ này không nhận báo lỗi."}), 404

    def field(key: str, limit: int) -> str:
        return (request.form.get(key) or "").strip()[:limit]

    row: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "version": APP_VERSION,
        "question": field("question", 500),
        "answer": field("answer", 3000),
        "landmark": field("landmark", 200),
        "answer_source": field("answer_source", 80),
        "known": field("known", 5) == "true",
        "comment": field("comment", 1000),
    }
    if not (row["question"] or row["answer"] or row["comment"]):
        return jsonify({"error": "Thiếu nội dung."}), 400
    with _feedback_lock:
        try:
            if FEEDBACK_PATH.exists() and FEEDBACK_PATH.stat().st_size > FEEDBACK_MAX_BYTES:
                return jsonify({"error": "Hộp báo lỗi đã đầy, cảm ơn bạn."}), 503
            FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
            with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            traceback.print_exc()
            return jsonify({"error": SERVER_BUSY}), 500
    return jsonify({"ok": True})


def _lan_ip():
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    host = os.getenv("WEB_HOST", "127.0.0.1")
    port = int(os.getenv("WEB_PORT", "5000"))
    print("=" * 68)
    print("HCM TourVQA — Hỏi đáp địa danh Sài Gòn")
    print(f"Mở trình duyệt: http://127.0.0.1:{port}  (hoặc bấm đúp mở thẳng web/index.html)")
    if host == "0.0.0.0":
        ip = _lan_ip()
        if ip:
            print(f"Điện thoại / máy khác cùng Wi-Fi: http://{ip}:{port}  (Windows có thể hỏi cho phép qua tường lửa)")
    else:
        print("Cho máy khác cùng Wi-Fi dùng: đặt WEB_HOST=0.0.0.0 rồi chạy lại")
    if RECOG_THRESHOLD_INFO.get("source") == "calibrated":
        print(f"Ngưỡng nhận diện: đã hiệu chỉnh ({RECOG_THRESHOLD_INFO.get('calibrated_at')})")
    else:
        print("Ngưỡng nhận diện: MẶC ĐỊNH — chạy python scripts/prepare_experiment.py để hiệu chỉnh")
    print("=" * 68)
    import threading
    from . import ai_engine
    from . import open_world_engine
    ai_engine.warmup()
    if os.getenv("PRELOAD_VLM", "1") == "1" and _describe_enabled():
        threading.Thread(target=open_world_engine.preload_model, daemon=True).start()
    print("Sẵn sàng.")
    app.run(host=host, port=port, debug=False, threaded=True)

