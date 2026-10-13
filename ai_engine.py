
import hashlib
import json
import os
import re
import time
import threading
import unicodedata
from collections import OrderedDict
from difflib import SequenceMatcher
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import sys

# Windows: console mặc định cp1252 không in được tiếng Việt -> UnicodeEncodeError
# làm script chết giữa chừng (lỗi đã gặp 14/9). Tự chuyển sang UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import requests
from PIL import ExifTags, Image, ImageOps

from recognition_core import (
    decide_batch,
    load_thresholds,
    retrieval_class_scores,
)

from fast_qa_engine import (
    answer_known_fast, route_question, expected_answer_type, answer_matches_type, ALT_QUESTIONS, detect_intent,
    is_descriptive_identity, intent_candidates, expand_focused_answer, fact_matches_question,
)
from visual_qa import answer_visual
from open_world_engine import run_open_world, vlm_can_answer_questions
from general_knowledge_engine import (
    answer_external_landmark,
    answer_practical_local,
    should_external_fallback,
    is_obviously_off_domain,
    is_realtime_question,
)

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "vqa_dataset" / "data"
META_ROOT = DATA_ROOT / "metadata"
LANDMARKS_PATH = META_ROOT / "landmarks.json"
QA_PATH = META_ROOT / "vqa_dataset.json"
INDEX_PATH = ROOT / "artifacts" / "image_index.npz"
INDEX_META_PATH = ROOT / "artifacts" / "image_index_meta.json"
INDEX_INFO_PATH = ROOT / "artifacts" / "image_index_info.json"
# landmark_id của ảnh lớp nền trong image index (scripts/collect_background.py)
BACKGROUND_ID = "__background__"
UNKNOWN_LOG_PATH = ROOT / "artifacts" / "unknown_candidates.jsonl"
CALIBRATION_PATH = ROOT / "artifacts" / "threshold_calibration.json"

CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
# V5.10: backbone truy hồi thứ hai ghép với CLIP (xem retrieval_embedding). "" = tắt.
# V5.20: mặc định DINOv2-small đã fine-tune (scripts/finetune_dino.py) nếu có thư mục mô hình;
# đường dẫn TƯƠNG ĐỐI theo thư mục dự án để index/ngưỡng vẫn khớp khi chuyển máy. Bản gốc:
# RETRIEVAL_DINO_MODEL=facebook/dinov2-small (phải dựng lại index + hiệu chỉnh lại).
_DINO_FT = "artifacts/dinov2_ft"
RETRIEVAL_DINO_MODEL = os.getenv(
    "RETRIEVAL_DINO_MODEL",
    _DINO_FT if (ROOT / _DINO_FT / "config.json").exists() else "facebook/dinov2-small",
).strip()
# Định danh vector của image index — index, cache đặc trưng và ngưỡng đều gắn với nó.
RETRIEVAL_MODEL_ID = CLIP_MODEL + (f"+{RETRIEVAL_DINO_MODEL}" if RETRIEVAL_DINO_MODEL else "")
RAG_MODEL = os.getenv(
    "RAG_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

RAG_SEMANTIC_MIN = float(os.getenv("RAG_SEMANTIC_MIN", "0.45"))
# V5.14: khi fast_qa_engine báo "kho không có dữ kiện loại này" (fast_no_matching_fact)
# RAG chỉ được trả lời nếu khớp RẤT sát một câu Q&A (gần như cùng câu hỏi).
RAG_STRICT_MIN = float(os.getenv("RAG_STRICT_MIN", "0.70"))
# V5.16: khoá phụ (qa_alt_questions.json) chỉ được tính khi khớp mạnh — thêm khoá làm tăng
# điểm max của câu KHÔNG liên quan (1 -> 3 khoá/câu Q&A: nhầm câu ngoài kho 3 -> 12/700 ở
# ngưỡng chung 0,45). Hiệu chỉnh trên qa_calib_out_of_kb_v516.json, không trên tập báo cáo.
RAG_ALT_MIN = float(os.getenv("RAG_ALT_MIN", "0.50"))
# V5.16: khoá hỏi mốc thời gian ("…có từ năm nào?") chỉ khớp câu người dùng cũng hỏi thời gian
# ("Mùa nào trong năm đến đây đẹp nhất?" từng khớp "Thảo Cầm Viên có từ năm nào?").
# "time" | "all" (cả số, địa chỉ) | "off"
RAG_KEY_TYPE_CHECK = os.getenv("RAG_KEY_TYPE_CHECK", "time")
RAG_STRICT_INTENTS = {"architect", "builders", "height", "length", "floor_count", "deity", "protector",
                      "river", "street", "observation_deck"}
# Ý định (general_knowledge_engine.PRACTICAL_INTENTS) mà RAG cục bộ không được trả lời
TIME_SENSITIVE_INTENTS = {"ticket", "opening_hours"}
# V5.14: ý định mà kho Q&A cục bộ KHÔNG có câu nào (kiểm 26/9: 0/300 câu về tiện ích,
# quy định) -> RAG không được trả lời thay; "Có bãi đậu ô tô gần cổng không?" từng
# nhận "Đường Hoàng Minh Giám" (câu Q&A về cổng chính của công viên).
LOCAL_KB_ABSENT_INTENTS = TIME_SENSITIVE_INTENTS | {"facilities", "rules", "services"}  # V5.37: + services

# V5.7: ngưỡng nhận diện KHÔNG còn hard-code ở đây. Chúng được nạp từ
# artifacts/threshold_calibration.json (do calibrate_recognition_thresholds.py
# ghi ra) — nếu chưa có thì dùng DEFAULT_THRESHOLDS trong recognition_core.py.
# Biến môi trường RECOG_* vẫn ghi đè được khi cần thử nghiệm nhanh.
RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)


def reload_thresholds():
    """Nạp lại ngưỡng (sau khi vừa hiệu chỉnh) mà không cần khởi động lại."""
    global RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO
    RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)
    return RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO


for _w in RECOG_THRESHOLD_INFO["warnings"]:
    print(f"[nhận diện] CẢNH BÁO: {_w}", file=sys.stderr)

ENABLE_OCR = os.getenv("ENABLE_OCR", "1") == "1"
ENABLE_VLM = os.getenv("ENABLE_VLM", "1") == "1"
ALLOW_EXTERNAL_LOOKUP = os.getenv("ALLOW_EXTERNAL_LOOKUP", "1") == "1"

with open(LANDMARKS_PATH, "r", encoding="utf-8") as f:
    LANDMARKS = json.load(f)

with open(QA_PATH, "r", encoding="utf-8") as f:
    QA_DATA = json.load(f)

LANDMARK_BY_ID = {x["id"]: x for x in LANDMARKS}
LANDMARK_BY_NAME = {x["landmark"]: x for x in LANDMARKS}
LANDMARK_INDEX = {x["id"]: i for i, x in enumerate(LANDMARKS)}

_clip_cache = None
_dino_cache = None
_clip_prototypes_cache = None
_rag_cache = None
_rag_corpus_cache = None
_ocr_cache = None
_image_index_cache = None

# Only feature vectors are kept in memory; uploaded image pixels are never stored.
RECOGNITION_CACHE_SIZE = max(0, min(256, int(os.getenv("RECOGNITION_CACHE_SIZE", "64"))))
RECOGNITION_CACHE_TTL = max(0.0, float(os.getenv("RECOGNITION_CACHE_TTL", "300")))
_recognition_cache = OrderedDict()
_recognition_cache_lock = threading.RLock()
_recognition_cache_index = None
_recognition_cache_model = None
_recognition_cache_hits = 0
_recognition_cache_misses = 0


def normalize_text(s: str) -> str:
    s = (s or "").lower().strip().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def torch_load_help(exc) -> str:
    """Thông báo dễ hiểu khi không nạp được PyTorch/transformers."""
    msg = str(exc)
    if "DLL load failed" in msg or "_C" in msg or isinstance(exc, OSError):
        return (
            "Không nạp được PyTorch (DLL bị chặn). Trên Windows 11, nguyên nhân thường "
            "là Smart App Control chặn file _C.cp312-win_amd64.pyd. Cách xử lý: "
            "(1) cài lại: python -m pip install --force-reinstall torch "
            "--index-url https://download.pytorch.org/whl/cpu ; "
            "(2) nếu vẫn bị chặn: Windows Security > App & browser control > "
            "Smart App Control > Off (lưu ý: tắt rồi không bật lại được); "
            "(3) hoặc chạy bước nặng trên Colab. Lỗi gốc: " + msg
        )
    return (
        "Thiếu thư viện cho CLIP. Chạy: python -m pip install -r requirements_web.txt. "
        "Lỗi gốc: " + msg
    )


def get_clip():
    global _clip_cache
    if _clip_cache is not None:
        return _clip_cache

    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except (ImportError, OSError) as exc:
        raise RuntimeError(torch_load_help(exc)) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPModel.from_pretrained(CLIP_MODEL)
    model.to(device)
    model.eval()
    _clip_cache = (model, processor, device, torch)
    return _clip_cache


def prepare_image(image: Image.Image) -> Image.Image:
    """Ảnh RGB đúng chiều, thu nhỏ <= 768 px — đầu vào chung của CLIP và DINO (V5.26).

    - Xoay theo thẻ EXIF Orientation: ảnh điện thoại chụp dọc lưu điểm ảnh nằm ngang + thẻ xoay;
      trình duyệt hiện đúng chiều nhưng trước đây mô hình nhận ảnh nằm ngang. Không ảnh nào trong
      dataset có thẻ xoay -> index, ngưỡng và mọi số liệu đo không đổi.
    - Gọi lại trên ảnh đã chuẩn bị thì không đổi gì (thumbnail bỏ qua ảnh đã <= 768 px), nên
      recognition_features thu nhỏ ảnh MỘT lần cho cả CLIP và DINO (trước đây mỗi mô hình một lần).
    Luôn trả ảnh mới, không sửa ảnh của người gọi.
    """
    try:
        img = ImageOps.exif_transpose(image)
    except Exception:  # EXIF hỏng -> giữ nguyên chiều như trước V5.26
        img = image.copy()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((768, 768), Image.Resampling.LANCZOS)
    return img


# V5.30 (đã thử, KHÔNG dùng): lưu thêm góc nhìn ("flip", "crop75") của mỗi ảnh index. Validation
# chấm chéo 0,809 -> 0,832 nhưng Test không tăng (0,748 -> 0,738) và ảnh lạ bị nhận nhầm 0,118 -> 0,151
# (vượt giới hạn 0,15 người dùng đặt) -> tắt; README mục 1, V5.30. Bật lại: ("flip", "crop75").
INDEX_VIEWS = ()


def index_view(image: Image.Image, kind: str) -> Image.Image:
    """Một góc nhìn của ảnh index: 'flip' = lật ngang, 'crop75' = ô giữa 75% mỗi chiều."""
    img = prepare_image(image)
    if kind == "flip":
        return ImageOps.mirror(img)
    if kind == "crop75":
        w, h = img.size
        return img.crop((int(w * .125), int(h * .125), int(w * .875), int(h * .875)))
    raise ValueError(f"góc nhìn không hỗ trợ: {kind}")


def open_upload(fp: str | os.PathLike[str] | IO[bytes]) -> Image.Image:
    """Mở ảnh người dùng tải lên (V5.26). JPEG lớn (cạnh dài > 3072 px, vd ảnh điện thoại 12 MP)
    được giải mã thẳng ở 1/2–1/8 độ phân giải (JPEG draft) — vẫn >= 2 lần cỡ 768 px mà
    prepare_image cần, giống bước thu nhỏ 2 tầng của thumbnail(). EXIF (GPS, chiều xoay) giữ nguyên."""
    image = Image.open(fp)
    if image.format == "JPEG":
        w, h = image.size
        f = 768 / max(w, h)
        if f < 1:
            image.draft(None, (max(1, int(2 * w * f)), max(1, int(2 * h * f))))
    image.load()
    return image


def clip_image_embedding(image: Image.Image) -> np.ndarray:
    model, processor, device, torch = get_clip()
    img = prepare_image(image)
    inputs = processor(images=img, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    with torch.inference_mode():
        feat = model.get_image_features(pixel_values=pixel_values)
        if hasattr(feat, "pooler_output"):
            feat = feat.pooler_output
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat[0].detach().cpu().float().numpy()


def get_dino():
    """Backbone truy hồi phụ (DINOv2) — None nếu RETRIEVAL_DINO_MODEL rỗng."""
    global _dino_cache
    if not RETRIEVAL_DINO_MODEL:
        return None
    if _dino_cache is not None:
        return _dino_cache
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = ROOT / RETRIEVAL_DINO_MODEL  # thư mục mô hình trong dự án (vd artifacts/dinov2_ft)
    source = str(local) if local.is_dir() else RETRIEVAL_DINO_MODEL
    processor = AutoImageProcessor.from_pretrained(source)
    model = AutoModel.from_pretrained(source).to(device).eval()
    _dino_cache = (model, processor, device, torch)
    return _dino_cache


def retrieval_embedding(image: Image.Image, clip_emb=None) -> np.ndarray:
    """Vector dùng cho truy hồi ảnh (image index).

    V5.10: ghép CLIP ViT-B/32 với DINOv2 (token CLS), mỗi phần chuẩn hoá L2 rồi
    chia sqrt(2) để tích vô hướng = trung bình cosine của hai backbone. Chọn
    trên Validation bằng scripts/compare_backbones.py. RETRIEVAL_DINO_MODEL=""
    -> chỉ CLIP như V5.9 (phải build lại index + hiệu chỉnh lại ngưỡng).
    """
    img = prepare_image(image)
    if clip_emb is None:
        clip_emb = clip_image_embedding(img)
    pack = get_dino()
    if pack is None:
        return clip_emb
    model, processor, device, torch = pack
    pixel_values = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
    with torch.inference_mode():
        cls = model(pixel_values=pixel_values).last_hidden_state[:, 0]
        cls = cls / cls.norm(dim=-1, keepdim=True)
    dino = cls[0].detach().cpu().float().numpy()
    return np.concatenate([clip_emb, dino]) / np.sqrt(2.0)


def landmark_prompts(item):
    alias = item.get("english_alias") or item["landmark"]
    cues = ", ".join(item.get("visual_cues", [])[:3])
    prompts = [
        f"a tourist photograph of {alias}, Ho Chi Minh City, Vietnam",
        f"a clear exterior photo of {alias} in Saigon, Vietnam",
        f"front facade of {alias}, Ho Chi Minh City",
        f"architecture and exterior of {alias}, Vietnam",
        f"{alias}, famous landmark in Ho Chi Minh City",
    ]
    if cues:
        prompts.extend([
            f"{alias}, Ho Chi Minh City, with {cues}",
            f"tourist landmark showing {cues}, {alias}, Saigon",
        ])
    return prompts


def clip_landmark_prototypes():
    global _clip_prototypes_cache
    if _clip_prototypes_cache is not None:
        return _clip_prototypes_cache

    model, processor, device, torch = get_clip()
    prototypes = []
    for item in LANDMARKS:
        prompts = landmark_prompts(item)
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        kwargs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            feat = model.get_text_features(**kwargs)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = feat / feat.norm(dim=-1, keepdim=True)
            proto = feat.mean(dim=0)
            proto = proto / proto.norm()
        prototypes.append(proto.detach().cpu().float().numpy())

    _clip_prototypes_cache = np.stack(prototypes)
    return _clip_prototypes_cache


def load_image_index():
    """Nạp image index. Trả về (embeddings, meta, labels) — labels là chỉ số
    lớp trong LANDMARKS; ảnh thuộc id không còn trong landmarks.json bị bỏ."""
    global _image_index_cache
    if _image_index_cache is not None:
        return _image_index_cache

    if not INDEX_PATH.exists() or not INDEX_META_PATH.exists():
        return None

    try:
        info = json.loads(INDEX_INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        info = {}
    built_with = info.get("retrieval_model") or info.get("clip_model") or "openai/clip-vit-base-patch32"
    if built_with != RETRIEVAL_MODEL_ID:
        print(f"[nhận diện] CẢNH BÁO: image index build bằng {built_with}, web đang dùng "
              f"{RETRIEVAL_MODEL_ID} — bỏ qua index (chỉ còn zero-shot). Chạy "
              "python scripts/prepare_experiment.py.", file=sys.stderr)
        return None

    data = np.load(INDEX_PATH)
    embeddings = data["embeddings"].astype(np.float32)
    with open(INDEX_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if len(meta) != len(embeddings):
        print("[nhận diện] CẢNH BÁO: image_index.npz và image_index_meta.json lệch "
              "số dòng — chạy lại scripts/build_image_index.py.", file=sys.stderr)
        return None

    # V5.11: ảnh lớp nền (công trình TP.HCM khác) mang nhãn len(LANDMARKS)
    label_of = {**LANDMARK_INDEX, BACKGROUND_ID: len(LANDMARKS)}
    labels = np.array([label_of.get(m.get("landmark_id"), -1) for m in meta], dtype=np.int64)
    keep = labels >= 0
    if not keep.all():
        embeddings = embeddings[keep]
        meta = [m for m, k in zip(meta, keep) if k]
        labels = labels[keep]
    if len(embeddings) == 0:
        return None

    _image_index_cache = (embeddings, meta, labels)
    return _image_index_cache


def recognition_features(image: Image.Image):
    """Trích đặc trưng nhận diện: CHỈ chạy CLIP một lần cho mỗi ảnh.

    Trả về:
      z    — (50,) cosine ảnh–prompt văn bản của từng địa danh (zero-shot)
      sims — (N_ref,) cosine ảnh–từng ảnh Reference, hoặc None nếu chưa có index
    Hai vector thô này đủ để tính lại MỌI luật quyết định offline, nên
    calibrate/evaluate lưu chúng lại, không phải chạy CLIP lần nữa.
    """
    img = prepare_image(image)  # V5.26: xoay EXIF + thu nhỏ một lần cho cả CLIP và DINO
    emb = clip_image_embedding(img)
    z = clip_landmark_prototypes() @ emb
    idx = load_image_index()
    sims = None if idx is None else idx[0] @ retrieval_embedding(img, clip_emb=emb)
    return {"z": np.asarray(z, dtype=np.float64),
            "sims": None if sims is None else np.asarray(sims, dtype=np.float64)}


def recognize_from_features(feat, thresholds=None):
    """Quyết định nhận diện từ đặc trưng đã trích (luật V5.7, recognition_core)."""
    th = thresholds or RECOG_THRESHOLDS
    n = len(LANDMARKS)
    z = feat["z"]
    idx = load_image_index()
    sims = feat.get("sims")

    if sims is None or idx is None:
        r = support = best = None
        R = None
    else:
        labels = idx[2]
        has_bg = bool((labels == n).any())
        r, support, best = retrieval_class_scores(sims, labels, n + 1 if has_bg else n)
        R = r[None, :]

    d = decide_batch(R, z[None, :], th)
    fused = d["fused"][0]
    pred = int(d["pred"][0])
    ref_counts = (np.bincount(idx[2], minlength=n + 1)[:n] if idx is not None
                  else np.zeros(n, dtype=int))

    topk = []
    for c in d["order"][0][:5]:
        c = int(c)
        topk.append({
            "id": LANDMARKS[c]["id"],
            "landmark": LANDMARKS[c]["landmark"],
            "score": float(fused[c]),
            "retrieval_score": None if r is None or np.isnan(r[c]) else float(r[c]),
            "zero_shot_score": float(z[c]),
            "support": 0 if support is None else int(support[c]),
            "reference_count": int(ref_counts[c]),
        })

    nearest_images = []
    if sims is not None and idx is not None:
        for i in np.argsort(-sims)[:10]:
            m = idx[1][int(i)]
            nearest_images.append({
                "landmark_id": m["landmark_id"],
                "landmark": LANDMARK_BY_ID.get(m["landmark_id"], {}).get("landmark", m["landmark_id"]),
                "score": float(sims[int(i)]),
                "file": m.get("file", ""),
            })

    if R is None:
        display = float(z[pred])
        method = "clip_zero_shot_only"
    else:
        display = float(r[pred]) if not np.isnan(r[pred]) else float(z[pred])
        method = ("calibrated_retrieval_zero_shot_fusion"
                  if RECOG_THRESHOLD_INFO.get("source") == "calibrated" and thresholds is None
                  else "retrieval_zero_shot_fusion")

    return {
        "known": bool(d["known"][0]),
        "method": method,
        # score: độ tương đồng ảnh của lớp dự đoán (0..1) — dùng cho kim la bàn.
        "score": display,
        "fused_score": float(d["score"][0]),
        "margin": float(d["margin"][0]),
        "agreement": bool(d["agree"][0]),
        "decision_reason": str(d["reason"][0]),
        "thresholds_source": RECOG_THRESHOLD_INFO.get("source", "default") if thresholds is None else "custom",
        "topk": topk,
        "nearest_images": nearest_images,
        "indexed_class_count": int((ref_counts > 0).sum()),
        "background_gap": None if not np.isfinite(d["bg_gap"][0]) else float(d["bg_gap"][0]),
    }


def recognize_open_set(image: Image.Image):
    """Nhận diện tập mở; câu hỏi tiếp theo cùng ảnh dùng lại vector đã trích."""
    return recognize_from_features(cached_recognition_features(image))


def clear_recognition_cache():
    """Drop transient feature vectors, for model/index reloads and diagnostics."""
    global _recognition_cache_hits, _recognition_cache_misses
    with _recognition_cache_lock:
        _recognition_cache.clear()
        _recognition_cache_hits = _recognition_cache_misses = 0


def recognition_cache_info():
    with _recognition_cache_lock:
        return {"size": len(_recognition_cache), "limit": RECOGNITION_CACHE_SIZE,
                "hits": _recognition_cache_hits, "misses": _recognition_cache_misses}


def cached_recognition_features(image: Image.Image):
    """Bounded LRU of features, independent of questions and decision thresholds.

    A question can name a different landmark, so decisions and question hints are
    recomputed every time. The cache expires and is cleared when the active index
    changes. Benchmark extraction through recognition_features remains uncached.
    """
    global _recognition_cache_index, _recognition_cache_model
    global _recognition_cache_hits, _recognition_cache_misses
    if not RECOGNITION_CACHE_SIZE or not RECOGNITION_CACHE_TTL:
        return recognition_features(image)
    img = prepare_image(image)
    idx = load_image_index()
    key = (img.size, hashlib.sha256(img.tobytes()).digest())
    now = time.monotonic()
    with _recognition_cache_lock:
        if idx is not _recognition_cache_index or RETRIEVAL_MODEL_ID != _recognition_cache_model:
            _recognition_cache.clear()
            _recognition_cache_index = idx
            _recognition_cache_model = RETRIEVAL_MODEL_ID
        hit = _recognition_cache.get(key)
        if hit is not None and now - hit[0] < RECOGNITION_CACHE_TTL:
            _recognition_cache.move_to_end(key)
            _recognition_cache_hits += 1
            return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in hit[1].items()}
        _recognition_cache.pop(key, None)
        _recognition_cache_misses += 1

    features = recognition_features(img)
    with _recognition_cache_lock:
        # Do not insert features for an index replaced during inference.
        if idx is _recognition_cache_index and RETRIEVAL_MODEL_ID == _recognition_cache_model:
            _recognition_cache[key] = (time.monotonic(), {
                k: v.copy() if isinstance(v, np.ndarray) else v for k, v in features.items()
            })
            _recognition_cache.move_to_end(key)
            while len(_recognition_cache) > RECOGNITION_CACHE_SIZE:
                _recognition_cache.popitem(last=False)
    return features


def warmup(log: Callable[..., object] = print) -> None:
    """Nạp trước CLIP, prototype văn bản, image index và mô hình RAG.

    Không nạp trước thì request đầu tiên sau khi bật web mất ~19 s (CLIP) và câu
    hỏi đầu tiên đi qua RAG thêm ~6 s. Gọi MỘT lần trước khi web nhận request.
    """
    t = time.perf_counter()
    get_clip()
    get_dino()
    clip_landmark_prototypes()
    load_image_index()
    recognition_features(Image.new("RGB", (224, 224)))  # chạy thử một lượt
    log(f"[khởi động] {RETRIEVAL_MODEL_ID} + index: {time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    rag = _get_rag()
    log(f"[khởi động] RAG ngữ nghĩa: {time.perf_counter() - t:.1f}s"
        + ("" if rag else " (không dùng được — thiếu sentence-transformers?)"))


def _qa_similarity(a: str, b: str) -> float:
    a, b = normalize_text(a), normalize_text(b)
    seq = SequenceMatcher(None, a, b).ratio()
    sa, sb = set(a.split()), set(b.split())
    jac = len(sa & sb) / max(1, len(sa | sb))
    return 0.55 * seq + 0.45 * jac


# Câu hỏi "neo" cho các nhu cầu thực tế (vé, giờ mở cửa, gửi xe...) mà kho
# Q&A cục bộ KHÔNG BAO GIỜ chứa. Chúng nằm chung chỉ mục RAG: nếu câu hỏi của
# người dùng gần một câu neo hơn mọi câu Q&A của địa danh thì RAG từ chối trả
# lời, để analyze() chuyển sang practical_info.json (đã xác minh) rồi Wikipedia.
# Không có lớp này, "Có chỗ gửi xe không?" khớp nhầm một câu Q&A bất kỳ với
# điểm >= RAG_SEMANTIC_MIN ở 30/42 địa danh chưa có practical_info.
# Soạn độc lập, KHÔNG lấy từ tập kiểm thử qa_eval_out_of_kb.json.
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


def _build_rag_corpus():
    global _rag_corpus_cache
    if _rag_corpus_cache is not None:
        return _rag_corpus_cache

    # "embed_text" là chuỗi đem đi nhúng; "text" giữ nguyên để hiển thị/gỡ lỗi.
    # Q&A nhúng CHỈ câu hỏi (so câu hỏi với câu hỏi): nhúng cả câu trả lời dài
    # làm vector lệch về nội dung mô tả địa danh, khiến "Kể sơ qua về nơi này"
    # khớp nhầm "Địa điểm trong ảnh là đâu?" (Hit@1 0,7264 so với 0,7877).
    docs = []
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
            "identity": is_identity_question(qa.get("question", "")),
            # V5.16: loại câu hỏi (theo câu gốc + các cách hỏi khác) để chặn khớp khác loại
            "intents": {detect_intent(k) for k in [qa.get("question", "")] + ALT_QUESTIONS.get(qa.get("id", ""), [])},
            "key_type": expected_answer_type(qa.get("question", "")),
        })
        # V5.16: mỗi cách hỏi khác là một tài liệu nhúng riêng, trả về đúng câu Q&A gốc
        base = docs[-1]
        for alt in ALT_QUESTIONS.get(qa.get("id", ""), []):
            docs.append({**base, "embed_text": alt, "alt": True, "key_type": expected_answer_type(alt),
                         "identity": base["identity"] or is_identity_question(alt)})

    for intent, questions in PRACTICAL_ANCHOR_QUESTIONS.items():
        for q in questions:
            docs.append({
                "landmark_id": None,  # dùng chung cho mọi địa danh
                "kind": "practical_anchor",
                "text": q,
                "embed_text": q,
                "answer": "",
                "intent": intent,
            })

    _rag_corpus_cache = docs
    return docs


def _get_rag():
    global _rag_cache
    if _rag_cache is not None:
        return _rag_cache

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(RAG_MODEL)
        docs = _build_rag_corpus()
        texts = [d["embed_text"] for d in docs]
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        _rag_cache = (model, docs, embeddings)
    except Exception:
        _rag_cache = False
    return _rag_cache


_IDENTITY_Q_RE = re.compile(
    r"^(day|cho nay|noi nay|dia diem nay|cong trinh nay|toa nha nay|ngoi nha nay"
    r"|dia diem trong anh|cong trinh trong anh|toa nha trong anh)"
    r" (la|ten la|ten goi la)( \w+){0,4} (nao|dau|gi)( vay| a| the)?$"
    r"|\bten (cua )?(cong trinh|dia danh|dia diem|noi|cho|toa nha)( nay| trong (anh|hinh))\b"
)


def is_identity_question(question: str) -> bool:
    """Câu hỏi "đây là chỗ nào / tên công trình trong ảnh" (hỏi danh tính địa danh).
    V5.21: thêm câu danh tính có mô tả ("Ngôi chùa cổ ở Tân Bình này là chùa gì?") — dùng chung
    định nghĩa với fast_qa_engine.detect_intent."""
    q = normalize_text(question)
    return bool(_IDENTITY_Q_RE.search(q)) or is_descriptive_identity(q)


def answer_via_semantic_rag(place, question: str):
    """Fallback RAG cục bộ: khi câu hỏi lệch từ ngữ so với 300 câu Q&A đã
    soạn sẵn (fast_qa_engine so khớp từ vựng nên bỏ lỡ các câu hỏi diễn đạt
    khác đi nhưng cùng ý), tìm câu trả lời gần nhất bằng embedding ngữ nghĩa
    (sentence-transformers) — CHỈ tìm trong tài liệu của đúng địa danh đã
    nhận diện, không trộn lẫn giữa các địa danh khác nhau.

    Chạy trước khi rơi xuống answer_external_landmark (tra Wikipedia bên
    ngoài) vì đây là dữ liệu do chính đề tài thu thập/kiểm chứng, nên ưu
    tiên hơn nguồn ngoài — chỉ khi không tìm được câu trả lời đủ tin cậy ở
    đây mới cần ra ngoài.

    Câu neo thực tế (PRACTICAL_ANCHOR_QUESTIONS) được so cùng lúc: nếu câu gần
    nhất là câu neo thì trả None — câu hỏi thuộc loại kho Q&A không chứa.

    Tác dụng phụ đã biết: mô hình embedding coi "Kể sơ qua về nơi này đi" gần
    "Đi đến đây bằng phương tiện gì?" (0,76), nên câu hỏi giới thiệu chung ở
    địa danh không có câu Q&A "giới thiệu" sẽ đi tra Wikipedia. Đã thử chỉ bật
    câu neo khi có từ khoá thực tế: Hit@1 tăng nhẹ nhưng tỉ lệ trả lời nhầm
    câu ngoài kho tăng từ 0,7% lên 6,7%, và câu giới thiệu chung bị trả lời
    bằng một câu Q&A chi tiết bất kỳ (sai) thay vì đoạn giới thiệu Wikipedia.
    """
    rag = _get_rag()
    if not rag:
        return None
    model, docs, embeddings = rag

    # V5.14: câu Q&A kiểu "Đây là ngôi chùa nào?" ngắn và chung chung nên vector của
    # nó gần MỌI câu hỏi có chữ "chùa" — "Địa chỉ của ngôi chùa này ở đâu?" từng
    # khớp nó. Chỉ cho các câu này tham gia khi người dùng hỏi đúng danh tính.
    allow_identity = is_identity_question(question)
    # V5.16: hỏi "năm nào / bao nhiêu / địa chỉ" thì chỉ xét câu Q&A có đáp án đúng loại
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

    q_emb = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0].astype(np.float32)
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
    return {
        "answer": doc["answer"],
        "answer_source": "semantic_rag_local",
        "matched_question": doc.get("question"),
        "rag_score": round(best_score, 4),
        "intents": doc.get("intents") or set(),
    }


def answer_known(place, question: str, route_info=None):
    return rerank_intent_answer(place, question, answer_known_fast(place, question, route_info=route_info))


# V5.37: fast_qa_engine xếp các câu Q&A CÙNG ý định chỉ bằng độ giống CHỮ, nên câu có chung cụm từ
# thắng câu cùng NGHĨA: "Vườn thú này có từ năm nào?" -> "Tên Thảo Cầm Viên có từ khi nào?" (năm đổi
# tên 1956) thay vì "... thành lập vào năm nào?" (1864); "Bác Hồ rời Bến Nhà Rồng vào ngày nào?" ->
# năm xây. Khi có từ 2 ứng viên, xếp lại bằng embedding MiniLM của RAG; chỉ đổi khi câu khác gần
# nghĩa hơn rõ rệt (>= INTENT_RERANK_MARGIN).
INTENT_RERANK_MARGIN = float(os.getenv("INTENT_RERANK_MARGIN", "0.05"))


def rerank_intent_answer(place, question: str, ans):
    if ans.get("answer_source") != "fast_intent_qa" or not ans.get("matched_question"):
        return ans
    atype = expected_answer_type(question)
    cands = [x for x in intent_candidates(place, ans.get("intent"))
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
    q_emb = model.encode([question], convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)[0].astype(np.float32)
    best = {}
    for i, s in zip(idx, embeddings[idx] @ q_emb):
        s = float(s)
        if docs[i].get("alt") and s < RAG_ALT_MIN:  # khoá phụ chỉ tính khi khớp mạnh (như RAG)
            continue
        best[docs[i]["question"]] = max(best.get(docs[i]["question"], -1.0), s)
    if not best:
        return ans
    top_q = max(best, key=best.get)
    cur_q = ans["matched_question"]
    if top_q == cur_q or best[top_q] < best.get(cur_q, -1.0) + INTENT_RERANK_MARGIN:
        return ans
    row = by_q[top_q]
    new = {**ans, "answer": row.get("answer", ""), "matched_question": top_q,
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


# V5.16: "Dịp cuối năm đến đây có gì đặc biệt?" hỏi về MỘT dịp/thời điểm, không phải giới
# thiệu chung — trả đoạn mô tả là trả lời sai câu hỏi (tập hiệu chỉnh: 40/50 địa danh).
_OVERVIEW_QUALIFIER_RE = re.compile(
    r"\b(dip|mua|buoi|sang som|ban dem|cuoi tuan|cuoi nam|dau nam|ngay le|le hoi|tet|giang sinh"
    r"|trung thu|nam nay|gan day|hom nay)\b"
)


def is_overview_question(question: str) -> bool:
    """Câu hỏi tổng quan về địa danh (giới thiệu / kể sơ qua / có gì đặc biệt)."""
    q = normalize_text(question)
    return bool(_OVERVIEW_RE.search(q)) and not _OVERVIEW_QUALIFIER_RE.search(q)


def answer_known_local(place, question: str, route_info=None):
    """Trả lời câu hỏi (không cần nhìn ảnh) về địa danh ĐÃ nhận diện, CHỈ bằng
    dữ liệu cục bộ, không gọi mạng: fast_qa_engine -> RAG ngữ nghĩa.

    Trả về (ans, external_intent). external_intent khác None nghĩa là dữ liệu
    cục bộ không đủ — analyze() sẽ tra practical_info.json/Wikipedia rồi VLM.
    Tách riêng để scripts/evaluate_qa_retrieval.py đo ĐÚNG luồng web đang chạy.
    """
    route_info = route_info or route_question(question)
    ans = answer_known(place, question, route_info=route_info)

    # V5.2: a question may be outside the hand-authored QA set while
    # still being a valid question about the recognized landmark.
    use_external, external_intent = should_external_fallback(question, ans)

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

    if not use_external:
        return ans, None

    # Verified local facts are available offline and should not need an embedding
    # lookup or Wikipedia request before being used.
    practical = answer_practical_local(place, question, intent=external_intent)
    if practical:
        return {
            **ans, **practical, "route": route_info,
            "matched_question": None, "focus_reason": "verified_practical_local",
        }, None

    # Giá vé / giờ mở cửa: kho Q&A không bao giờ chứa -> không để RAG trả lời.
    # Câu neo không đủ khi câu hỏi nhắc tên địa danh: "Mấy giờ bưu điện mở cửa?"
    # từng khớp "Bưu điện được xây dựng trong khoảng thời gian nào?" (25/9).
    if external_intent in LOCAL_KB_ABSENT_INTENTS:
        return ans, external_intent

    # Câu hỏi tổng quan ("Kể sơ qua về nơi này"): dùng mô tả soạn tay trong
    # landmarks.json. V5.8 tra Wikipedia trước (~3,7 s) nhưng câu ghép từ
    # Wikipedia hay lặp ý/rời rạc và thường không tìm được -> vẫn rơi về mô tả.
    # Phải nhận câu tổng quan bằng mẫu câu: fast_focus_summary + intent "general"
    # cũng là nhãn của "Có bãi đậu ô tô không?" (mô tả KHÔNG trả lời câu đó).
    # V5.27: xét TRƯỚC RAG — trước đây RAG chặn câu tổng quan bằng một câu Q&A khớp lỏng
    # ("Thông tin chung về địa điểm này" -> "Tháp đồng hồ.", 43/50 địa danh).
    if (ans.get("answer_source") == "fast_focus_summary" and place.get("description")
            and is_overview_question(question)):
        return {
            **ans,
            "answer": place["description"],
            "answer_source": "local_description",
            "focus_reason": "local_description",
        }, None

    # fast_qa_engine đã tìm cả ý định tương đương mà kho không có dữ kiện loại
    # này -> câu Q&A gần nhất chắc chắn trả lời câu KHÁC. 25/9: "Toà nhà cao bao
    # nhiêu tầng?" (Bitexco) từng nhận "Saigon Skydeck." Đổi lại mất 3/212 câu
    # paraphrase RAG đoán trúng (Hit@1 0,7925 -> 0,7783).
    # V5.14: trừ khi RAG khớp RẤT sát một câu Q&A (>= RAG_STRICT_MIN) — nhãn ý định của
    # fast_qa_engine rất chi tiết (deity, street, community...) nên câu Q&A cùng nội
    # dung nhưng diễn đạt khác không mang cùng nhãn: "Nơi này thờ vị thần nào là
    # chính?" (0,82 với "Vị thần được thờ chính ở hội quán là ai?") từng bị chặn.
    semantic = answer_via_semantic_rag(place, question)
    if ans.get("answer_source") == "fast_no_matching_fact":
        if not semantic or semantic.get("rag_score", 0) < RAG_STRICT_MIN:
            return ans, external_intent
        # V5.16: fast_qa_engine đã nhận ra LOẠI câu hỏi (vd height) mà kho không có -> câu
        # Q&A RAG tìm được phải cùng loại hoặc chung chung. Từng lỗi: "Nơi này cao bao nhiêu
        # mét?" (cầu Mống) -> "Cầu dài bao nhiêu mét?" 0,85; "Ai thiết kế nhà thờ?" (Đức Bà)
        # -> "Kiến trúc Roman kết hợp Gothic".
        # Chỉ áp dụng cho loại có ô đáp án cụ thể; nhãn chủ đề (alternate_name,
        # architecture_style...) quá mơ hồ — "mang tên gì dưới triều Nguyễn" đúng là câu
        # historical_use trong kho.
        sem_intents = semantic.get("intents") or set()
        if (ans.get("intent") in RAG_STRICT_INTENTS and ans.get("intent") not in sem_intents
                and sem_intents - {"general", "description"}):
            return ans, external_intent
    if semantic:
        return {
            **ans,
            "answer": semantic["answer"],
            "answer_source": semantic["answer_source"],
            "matched_question": semantic.get("matched_question"),
            "rag_score": semantic.get("rag_score"),
            "intent": external_intent,
            "focus_reason": "semantic_rag_local",
        }, None

    return ans, external_intent

def extract_ocr_text(image: Image.Image):
    if not ENABLE_OCR:
        return {"available": False, "text": "", "reason": "disabled"}

    global _ocr_cache
    try:
        import easyocr
        import torch
        if _ocr_cache is None:
            _ocr_cache = easyocr.Reader(["vi", "en"], gpu=torch.cuda.is_available())
        results = _ocr_cache.readtext(np.array(image.convert("RGB")), detail=0, paragraph=True)
        text = " ".join(str(x) for x in results).strip()
        return {"available": True, "text": text, "reason": ""}
    except Exception as exc:
        return {"available": False, "text": "", "reason": str(exc)}


def match_known_from_text(text: str):
    n = normalize_text(text)
    if not n:
        return None

    best = (0.0, None)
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


# ---------------------------------------------------------------------------
# V5.16: tên địa danh trong CÂU HỎI hỗ trợ nhận diện ảnh. Người dùng hay gõ luôn tên
# ("Nhà thờ Đức Bà xây năm nào?"). Chữ chỉ ĐỀ XUẤT, ảnh QUYẾT ĐỊNH: chỉ nhận địa danh
# vừa được nêu tên vừa nằm trong top-5 của ảnh, chọn theo thứ hạng ảnh.
_ALIASES_PATH = META_ROOT / "landmark_aliases.json"
MENTION_TOPK = int(os.getenv("MENTION_TOPK", "5"))  # số ứng viên ảnh được xét
# V5.24: số nút gợi ý "Là …?" khi ảnh bị từ chối (yêu cầu người dùng 6/10: 3 -> 5). Không vượt
# MENTION_TOPK — bấm nút là hỏi lại kèm tên, apply_question_mention chỉ nhận tên trong top-MENTION_TOPK.
SUGGESTION_COUNT = min(int(os.getenv("SUGGESTION_COUNT", "5")), MENTION_TOPK)


def _load_landmark_aliases():
    extra = {}
    if _ALIASES_PATH.exists():
        extra = json.loads(_ALIASES_PATH.read_text(encoding="utf-8")).get("aliases", {})
    out = {}
    for item in LANDMARKS:
        names = [item["landmark"], item.get("english_alias", "")] + extra.get(item["id"], [])
        out[item["id"]] = sorted({normalize_text(n) for n in names if normalize_text(n)}, key=len, reverse=True)
    return out


LANDMARK_ALIASES = _load_landmark_aliases()


def question_mentions(question: str):
    """Các địa danh được nêu tên trong câu hỏi (so khớp không dấu, theo ranh giới từ)."""
    q = f" {normalize_text(question)} "
    return [lid for lid, names in LANDMARK_ALIASES.items() if any(f" {n} " in q for n in names)]


def apply_question_mention(recognition, question: str):
    """Ảnh bị từ chối, hoặc ảnh chọn A trong khi câu hỏi nêu tên B (B trong top-5, A không
    được nêu) -> dùng địa danh được nêu có thứ hạng ảnh cao nhất. Không đổi gì nếu câu hỏi
    không nêu tên, hoặc tên được nêu không nằm trong top-5 của ảnh."""
    mentioned = question_mentions(question)
    top = [t["id"] for t in recognition.get("topk", [])[:MENTION_TOPK]]
    if not mentioned or not top:
        return recognition
    if recognition["known"] and top[0] in mentioned:
        return recognition
    cands = [lid for lid in top if lid in mentioned]
    if not cands:
        return recognition
    lid = cands[0]
    new_top = [t for t in recognition["topk"] if t["id"] == lid] + [t for t in recognition["topk"] if t["id"] != lid]
    return {
        **recognition,
        "known": True,
        "method": "question_mention",
        "score": new_top[0]["retrieval_score"] if new_top[0].get("retrieval_score") is not None else new_top[0]["score"],
        "topk": new_top,
        "image_decision": {"known": recognition["known"], "top1": top[0], "method": recognition.get("method")},
    }


def extract_gps(image: Image.Image):
    try:
        exif = image.getexif()
        if not exif:
            return None
        gps_tag = 34853  # GPSInfo is an IFD offset in Pillow's Exif object.
        gps_raw = exif.get_ifd(gps_tag) if hasattr(exif, "get_ifd") else exif.get(gps_tag)
        if not gps_raw:
            return None

        gps = {}
        for k, v in gps_raw.items():
            gps[ExifTags.GPSTAGS.get(k, k)] = v

        def rat(x):
            try:
                return float(x)
            except Exception:
                return float(x.numerator) / float(x.denominator)

        def dms(value):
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


def reverse_geocode(gps):
    if not gps or not ALLOW_EXTERNAL_LOOKUP:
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
    except Exception:
        return None


def _log_unknown(record: dict[str, Any]) -> None:
    # Web công khai (Dockerfile: LOG_UNKNOWN_UPLOADS=0): không lưu câu hỏi / toạ độ GPS trong ảnh của người dùng.
    if os.getenv("LOG_UNKNOWN_UPLOADS", "1") != "1":
        return
    try:
        UNKNOWN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(UNKNOWN_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _open_world_branch(image: Image.Image, question: str, ocr_text: str, gps):
    """Ảnh bị từ chối: địa chỉ từ GPS (nếu cho tra mạng) + VLM mô tả/đoán tên + Wikipedia."""
    geo = reverse_geocode(gps)
    try:
        upright = ImageOps.exif_transpose(image)  # V5.26: VLM cũng nhận ảnh đúng chiều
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
    vlm_data = open_world.get("vlm") or {}
    vlm = {
        "available": bool(vlm_data.get("available")),
        "caption": vlm_data.get("visual_description", ""),
        "reason": vlm_data.get("reason", ""),
        "model": vlm_data.get("model", ""),
        "mode": vlm_data.get("mode", ""),
        "candidate_name": vlm_data.get("candidate_name", ""),
        "confidence": vlm_data.get("confidence", "low"),
    }
    wiki = open_world.get("wiki")
    external = {
        "title": wiki.get("title", ""),
        "extract": wiki.get("extract", ""),
        "lang": wiki.get("lang", ""),
    } if wiki else None
    return geo, open_world, vlm, external


def _open_world_fields(open_world, external):
    """Các trường câu trả lời open-world — dùng chung cho analyze() và describe_unknown()."""
    ow = open_world or {}
    vlm_data = ow.get("vlm") or {}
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
    """V5.26: phần open-world (VLM ~3 s trên CPU) của ảnh bị từ chối, chạy SAU câu trả lời.

    Web gọi analyze(..., defer_open_world=True) -> trả lời ngay kèm 5 gợi ý, rồi gọi hàm này qua
    /api/describe để bổ sung mô tả ảnh / tên đoán được."""
    started = time.perf_counter()
    gps = extract_gps(image)
    ocr = extract_ocr_text(image)
    _, open_world, _, external = _open_world_branch(image, question, ocr.get("text", ""), gps)
    fields = _open_world_fields(open_world, external)
    fields["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return fields


def analyze(image: Image.Image, question: str, defer_open_world: bool = False) -> dict[str, Any]:
    """Ảnh + câu hỏi -> câu trả lời (luồng web).

    defer_open_world (V5.26, web): ảnh bị từ chối được trả lời NGAY (gợi ý top-5) thay vì chờ VLM
    mô tả ảnh (~3,3 s trên CPU, lần đầu ~7 s); web lấy mô tả sau qua describe_unknown().
    Mặc định False: hành vi như trước cho mọi người gọi khác.
    """
    started = time.perf_counter()
    t_cv = time.perf_counter()
    view = prepare_image(image)  # V5.26: đúng chiều EXIF, <= 768 px — dùng chung cho các mô hình ảnh
    recognition = apply_question_mention(recognize_open_set(view), question)
    cv_seconds = time.perf_counter() - t_cv

    ocr = {"available": False, "text": "", "reason": "not needed"}
    gps = extract_gps(image)
    geo = None
    vlm = {"available": False, "caption": "", "reason": "not needed"}
    external = None
    open_world = None
    open_world_pending = False

    # If model is uncertain, use more signals instead of forcing one of the known places.
    if not recognition["known"]:
        ocr = extract_ocr_text(image)
        ocr_match = match_known_from_text(ocr.get("text", ""))
        if ocr_match:
            place = ocr_match["item"]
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
            # web gọi describe_unknown() sau khi đã hiện câu trả lời — V5.32: chỉ khi mô tả có ích cho
            # người dùng (VLM mạnh trên GPU trả lời được câu hỏi). SmolVLM trên CPU chỉ cho một câu mô tả
            # tiếng Anh mà vẫn chiếm CPU ~2,5 s đúng lúc người dùng bấm gợi ý; SHOW_IMAGE_DESCRIPTION=1 để bật.
            open_world_pending = ENABLE_VLM and (vlm_can_answer_questions()
                                                 or os.getenv("SHOW_IMAGE_DESCRIPTION", "0") == "1")
        else:
            geo, open_world, vlm, external = _open_world_branch(image, question, ocr.get("text", ""), gps)

    if recognition["known"]:
        lid = recognition["topk"][0]["id"]
        place = LANDMARK_BY_ID[lid]
        t_qa = time.perf_counter()
        route_info = route_question(question)
        visual_result = answer_visual(view, question) if route_info.get("route") == "visual" else None
        if route_info.get("route") == "visual":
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
                    # Không để VLM đoán giá vé / giờ mở cửa từ ảnh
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
                    # Last fallback: the existing multimodal open-world model can
                    # attempt the natural question while being told the known place.
                    # V5.10: chỉ với VLM mạnh (GPU). SmolVLM-500M trên CPU chỉ mô tả
                    # ảnh, không trả lời được câu hỏi kiến thức -> bỏ qua (tiết kiệm
                    # ~4 s và không trả mô tả "ảnh không khớp" cho địa danh đã nhận ra).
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
                    ow_vlm = (ow_known or {}).get("vlm") or {}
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
            # V5.16: nói rõ địa danh lấy từ tên trong câu hỏi, không phải ảnh tự nhận ra
            img = recognition.get("image_decision") or {}
            if img.get("known"):
                other = LANDMARK_BY_ID.get(img.get("top1"), {}).get("landmark", "")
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
        # An outside-dataset candidate is not marked as a known project class,
        # but the UI can still show it as resolved by the open-world engine.
        fields = _open_world_fields(open_world, external)
        if open_world_pending:
            fields.update(answer=(f"Ảnh không khớp đủ chắc với địa danh nào trong {len(LANDMARKS)} địa danh của hệ thống, "
                                  "nên chưa xác định được tên."),
                          answer_source="open_world_pending")
        vlm_data = (open_world or {}).get("vlm") or {}

        # Ảnh bị từ chối vẫn thường là một trong các địa danh đã biết (Test V5.13: 25% ảnh đã
        # biết bị từ chối oan, nhưng top-5 đúng 96%) -> gợi ý, ghi rõ chưa chắc.
        suggestions = [t["landmark"] for t in (recognition.get("topk") or [])[:SUGGESTION_COUNT]]
        suggestion_text = ""
        if suggestions:
            # V5.16: web hiện các gợi ý thành nút — bấm vào thì hỏi lại kèm tên địa danh,
            # apply_question_mention nhận tên đó (nằm trong top-5 của ảnh).
            suggestion_text = ("Gợi ý (chưa đủ chắc để khẳng định): ảnh giống nhất với "
                               + ", ".join(suggestions)
                               + ". Nếu đúng là một trong các địa danh này, bấm vào tên bên dưới (hoặc gõ "
                                 "tên vào câu hỏi) để hỏi lại, hoặc thử ảnh chụp rõ mặt tiền / toàn cảnh hơn.")
        answer = fields.pop("answer") + (f"\n\n{suggestion_text}" if suggestion_text else "")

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
            "suggestion_count": SUGGESTION_COUNT,  # V5.24: số nút "Là …?" web hiện
            "suggestion_text": suggestion_text,  # V5.26: web ghép lại sau khi có mô tả VLM
            "open_world_pending": open_world_pending,  # V5.26: True -> web gọi /api/describe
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

    payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    payload["timing"] = {
        "cv_seconds": round(cv_seconds, 3),
        "qa_seconds": round(locals().get("qa_seconds", 0.0), 3),
        "total_seconds": round(time.perf_counter() - started, 3),
    }
    payload["image_index_active"] = load_image_index() is not None
    payload["ocr_available"] = bool(ocr.get("available"))
    payload["vlm_enabled"] = ENABLE_VLM
    payload["external_lookup_enabled"] = ALLOW_EXTERNAL_LOOKUP
    return payload
