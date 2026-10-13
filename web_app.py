import io as _io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    if isinstance(_stream, _io.TextIOWrapper):  # None khi chạy bằng pythonw; chỉ TextIOWrapper có reconfigure
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

import os
import traceback
from pathlib import Path

# Mô hình nằm trong .hf_home/ của dự án (kể cả khi chạy thẳng web_app.py, không qua start_ai.py);
# đã có sẵn thì chạy offline, không gọi mạng để kiểm tra bản mới.
_HF = Path(__file__).resolve().parent / ".hf_home"
os.environ.setdefault("HF_HOME", str(_HF))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (_HF / "hub" / "models--openai--clip-vit-base-patch32").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from flask import Flask, Response, jsonify, request, send_file

from ai_engine import (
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

ROOT = Path(__file__).resolve().parent
# V5.39: giao diện ở thư mục web/ (index.html + style.css + app.js) — máy chủ trả các file này (/, /style.css,
# /app.js), hoặc bấm đúp mở thẳng web/index.html từ ổ đĩa.
WEB_DIR = ROOT / "web"
app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # trình duyệt hỏi lại mỗi lần -> sửa giao diện là thấy ngay
# V5.32: ảnh điện thoại có thể hơn 8 MB (web tự thu nhỏ ảnh > 8 MB trước khi gửi; đây là giới hạn cứng)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
BAD_IMAGE = "Không đọc được ảnh này — hãy thử một ảnh JPG hoặc PNG khác."
SERVER_BUSY = "Hệ thống đang gặp sự cố, bạn thử lại sau ít phút nhé."


def _describe_enabled():
    """Mô tả ảnh chưa nhận ra chỉ hữu ích với VLM mạnh (GPU) hoặc khi bật SHOW_IMAGE_DESCRIPTION=1."""
    import open_world_engine
    return ENABLE_VLM and (open_world_engine.vlm_can_answer_questions()
                           or os.getenv("SHOW_IMAGE_DESCRIPTION", "0") == "1")


def _read_image():
    # Decode large JPEGs at a useful resolution and preserve EXIF for the engine.
    return open_upload(request.files["image"].stream)


@app.errorhandler(413)
def too_large(_exc: Exception):
    return jsonify({"error": "Ảnh lớn quá (tối đa 20 MB) — hãy chọn ảnh nhỏ hơn."}), 413


@app.after_request
def allow_local_file_page(resp: Response) -> Response:
    """web/index.html mở thẳng từ ổ đĩa (file://) gửi Origin "null" — chỉ nguồn này được gọi /api/*
    ngoài chính máy chủ; trang web khác trên mạng vẫn bị trình duyệt chặn như trước."""
    if request.path.startswith("/api/") and request.headers.get("Origin") == "null":
        resp.headers["Access-Control-Allow-Origin"] = "null"
        resp.headers["Vary"] = "Origin"
    return resp


@app.get("/")
def index():
    return send_file(WEB_DIR / "index.html")


# V5.37: phiên bản bản nộp (tệp VERSION ở thư mục dự án)
_VERSION_FILE = Path(__file__).resolve().parent / "VERSION"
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
    if "image" not in request.files:
        return jsonify({"error": "Bạn chưa chọn ảnh."}), 400
    question = (request.form.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Bạn chưa nhập câu hỏi."}), 400
    try:
        image = _read_image()
    except Exception:
        return jsonify({"error": BAD_IMAGE}), 400
    try:
        # V5.26: ảnh chưa nhận ra được trả lời ngay (kèm gợi ý); mô tả VLM (nếu bật) lấy sau qua /api/describe
        result = analyze(image, question, defer_open_world=True)
        result["question"] = question
        return jsonify(result)
    except Exception:
        traceback.print_exc()  # chi tiết lỗi ở cửa sổ máy chủ, người dùng chỉ thấy thông báo ngắn
        return jsonify({"error": SERVER_BUSY}), 500


@app.post("/api/describe")
def describe_api():
    """V5.26: phần open-world (VLM mô tả ảnh) cho ảnh /api/answer chưa nhận ra."""
    if "image" not in request.files:
        return jsonify({"error": "Bạn chưa chọn ảnh."}), 400
    question = (request.form.get("question") or "").strip()
    try:
        image = _read_image()
    except Exception:
        return jsonify({"error": BAD_IMAGE}), 400
    try:
        return jsonify(describe_unknown(image, question))
    except Exception:
        traceback.print_exc()
        return jsonify({"error": SERVER_BUSY}), 500


def _lan_ip():
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # không gửi gói nào, chỉ để biết địa chỉ trong mạng LAN
            return s.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    # V5.32: WEB_HOST=0.0.0.0 để điện thoại / máy khác cùng mạng Wi-Fi dùng được (mặc định chỉ máy này)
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
    # Nạp trước mô hình để request đầu tiên không phải chờ (~19 s -> ~0,2 s).
    import threading
    import ai_engine
    import open_world_engine
    ai_engine.warmup()
    if os.getenv("PRELOAD_VLM", "1") == "1" and _describe_enabled():
        # VLM chỉ dùng cho ảnh chưa nhận ra -> nạp ở luồng nền, web mở ngay
        threading.Thread(target=open_world_engine.preload_model, daemon=True).start()
    print("Sẵn sàng.")
    app.run(host=host, port=port, debug=False, threaded=True)
