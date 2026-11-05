import hashlib
import importlib
import json
import os
import re
import time
import threading
import unicodedata
from collections import OrderedDict
from difflib import SequenceMatcher
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any, Literal, cast

import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        cast(Any, _stream).reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import numpy.typing as npt
import requests
from PIL import ExifTags, Image, ImageOps

from .recognition_core import (
    decide_batch,
    load_thresholds,
    retrieval_class_scores,
)

from .fast_qa_engine import (
    answer_known_fast, route_question, expected_answer_type, answer_matches_type, ALT_QUESTIONS, detect_intent,
    is_descriptive_identity, intent_candidates, expand_focused_answer, fact_matches_question,
    asked_date, mentions_asked_date,
)
from .visual_qa import answer_visual
from .open_world_engine import run_open_world, vlm_can_answer_questions
from .general_knowledge_engine import (
    answer_external_landmark,
    answer_practical_local,
    detect_practical_intent,
    should_external_fallback,
    is_obviously_off_domain,
    is_realtime_question,
)


JsonDict = dict[str, Any]
Vector = npt.NDArray[Any]
ImageIndex = tuple[npt.NDArray[np.float32], list[JsonDict], npt.NDArray[np.int64]]
ModelPack = tuple[Any, Any, str, Any]
RagPack = tuple[Any, list[JsonDict], npt.NDArray[np.float32]]

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "vqa_dataset" / "data"
META_ROOT = DATA_ROOT / "metadata"
LANDMARKS_PATH = META_ROOT / "landmarks.json"
QA_PATH = META_ROOT / "vqa_dataset.json"
INDEX_PATH = ROOT / "artifacts" / "image_index.npz"
INDEX_META_PATH = ROOT / "artifacts" / "image_index_meta.json"
INDEX_INFO_PATH = ROOT / "artifacts" / "image_index_info.json"
BACKGROUND_ID = "__background__"
UNKNOWN_LOG_PATH = ROOT / "artifacts" / "unknown_candidates.jsonl"
CALIBRATION_PATH = ROOT / "artifacts" / "threshold_calibration.json"

CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
_DINO_FT = "artifacts/dinov2_ft"
RETRIEVAL_DINO_MODEL = os.getenv(
    "RETRIEVAL_DINO_MODEL",
    _DINO_FT if (ROOT / _DINO_FT / "config.json").exists() else "facebook/dinov2-small",
).strip()
RETRIEVAL_MODEL_ID = CLIP_MODEL + (f"+{RETRIEVAL_DINO_MODEL}" if RETRIEVAL_DINO_MODEL else "")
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

RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)


def reload_thresholds() -> tuple[dict[str, Any], dict[str, Any]]:
    global RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO
    RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)
    return RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO


for _w in RECOG_THRESHOLD_INFO["warnings"]:
    print(f"[nhận diện] CẢNH BÁO: {_w}", file=sys.stderr)

ENABLE_OCR = os.getenv("ENABLE_OCR", "1") == "1"
ENABLE_VLM = os.getenv("ENABLE_VLM", "1") == "1"
ALLOW_EXTERNAL_LOOKUP = os.getenv("ALLOW_EXTERNAL_LOOKUP", "1") == "1"

with open(LANDMARKS_PATH, "r", encoding="utf-8") as f:
    LANDMARKS: list[JsonDict] = json.load(f)

with open(QA_PATH, "r", encoding="utf-8") as f:
    QA_DATA: list[JsonDict] = json.load(f)

LANDMARK_BY_ID: dict[str, JsonDict] = {x["id"]: x for x in LANDMARKS}
LANDMARK_BY_NAME: dict[str, JsonDict] = {x["landmark"]: x for x in LANDMARKS}
LANDMARK_INDEX: dict[str, int] = {x["id"]: i for i, x in enumerate(LANDMARKS)}

_clip_cache: ModelPack | None = None
_dino_cache: ModelPack | None = None
_clip_prototypes_cache: Vector | None = None
_rag_cache: RagPack | Literal[False] | None = None
_rag_corpus_cache: list[JsonDict] | None = None
_ocr_cache: Any = None
_image_index_cache: ImageIndex | None = None

RECOGNITION_CACHE_SIZE = max(0, min(256, int(os.getenv("RECOGNITION_CACHE_SIZE", "64"))))
RECOGNITION_CACHE_TTL = max(0.0, float(os.getenv("RECOGNITION_CACHE_TTL", "300")))
_recognition_cache: OrderedDict[tuple[tuple[int, int], bytes], tuple[float, JsonDict]] = OrderedDict()
_recognition_cache_lock = threading.RLock()
_recognition_cache_index: ImageIndex | None = None
_recognition_cache_model: str | None = None
_recognition_cache_hits = 0
_recognition_cache_misses = 0


def normalize_text(s: str) -> str:
    s = (s or "").lower().strip().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def torch_load_help(exc: BaseException) -> str:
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
        "Thiếu thư viện cho CLIP. Chạy: python -m pip install -r requirements.txt. "
        "Lỗi gốc: " + msg
    )


def get_clip() -> ModelPack:
    global _clip_cache
    if _clip_cache is not None:
        return _clip_cache

    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except (ImportError, OSError) as exc:
        raise RuntimeError(torch_load_help(exc)) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor: Any = cast(Any, CLIPProcessor).from_pretrained(CLIP_MODEL)
    model: Any = cast(Any, CLIPModel).from_pretrained(CLIP_MODEL)
    model.to(device)
    model.eval()
    _clip_cache = (model, processor, device, torch)
    return _clip_cache


def prepare_image(image: Image.Image) -> Image.Image:
    try:
        img = ImageOps.exif_transpose(image)
    except Exception:
        img = image.copy()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((768, 768), Image.Resampling.LANCZOS)
    return img


INDEX_VIEWS = ()


def index_view(image: Image.Image, kind: str) -> Image.Image:
    img = prepare_image(image)
    if kind == "flip":
        return ImageOps.mirror(img)
    if kind == "crop75":
        w, h = img.size
        return img.crop((int(w * .125), int(h * .125), int(w * .875), int(h * .875)))
    raise ValueError(f"góc nhìn không hỗ trợ: {kind}")


def open_upload(fp: str | os.PathLike[str] | IO[bytes]) -> Image.Image:
    image = Image.open(fp)
    if image.format == "JPEG":
        w, h = image.size
        f = 768 / max(w, h)
        if f < 1:
            image.draft(None, (max(1, int(2 * w * f)), max(1, int(2 * h * f))))
    image.load()
    return image


def clip_image_embedding(image: Image.Image) -> Vector:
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


def get_dino() -> ModelPack | None:
    global _dino_cache
    if not RETRIEVAL_DINO_MODEL:
        return None
    if _dino_cache is not None:
        return _dino_cache
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = ROOT / RETRIEVAL_DINO_MODEL
    source = str(local) if local.is_dir() else RETRIEVAL_DINO_MODEL
    processor: Any = cast(Any, AutoImageProcessor).from_pretrained(source)
    model: Any = cast(Any, AutoModel).from_pretrained(source).to(device).eval()
    _dino_cache = (model, processor, device, torch)
    return _dino_cache


def retrieval_embedding(image: Image.Image, clip_emb: Vector | None = None) -> Vector:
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


def landmark_prompts(item: JsonDict) -> list[str]:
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


def clip_landmark_prototypes() -> Vector:
    global _clip_prototypes_cache
    if _clip_prototypes_cache is not None:
        return _clip_prototypes_cache

    model, processor, device, torch = get_clip()
    prototypes: list[Vector] = []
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


def load_image_index() -> ImageIndex | None:
    global _image_index_cache
    if _image_index_cache is not None:
        return _image_index_cache

    if not INDEX_PATH.exists() or not INDEX_META_PATH.exists():
        return None

    info: JsonDict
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
        meta: list[JsonDict] = json.load(f)

    if len(meta) != len(embeddings):
        print("[nhận diện] CẢNH BÁO: image_index.npz và image_index_meta.json lệch "
              "số dòng — chạy lại scripts/build_image_index.py.", file=sys.stderr)
        return None

    label_of: dict[str, int] = {**LANDMARK_INDEX, BACKGROUND_ID: len(LANDMARKS)}
    labels = np.array([label_of.get(cast(str, m.get("landmark_id")), -1) for m in meta], dtype=np.int64)
    keep = labels >= 0
    if not keep.all():
        embeddings = embeddings[keep]
        meta = [m for m, k in zip(meta, keep) if k]
        labels = labels[keep]
    if len(embeddings) == 0:
        return None

    _image_index_cache = (embeddings, meta, labels)
    return _image_index_cache


def recognition_features(image: Image.Image) -> JsonDict:
    img = prepare_image(image)
    emb = clip_image_embedding(img)
    z = clip_landmark_prototypes() @ emb
    idx = load_image_index()
    sims = None if idx is None else idx[0] @ retrieval_embedding(img, clip_emb=emb)
    return {"z": np.asarray(z, dtype=np.float64),
            "sims": None if sims is None else np.asarray(sims, dtype=np.float64)}


def recognize_from_features(feat: JsonDict, thresholds: Mapping[str, Any] | None = None) -> JsonDict:
    th = thresholds or RECOG_THRESHOLDS
    n = len(LANDMARKS)
    z = feat["z"]
    idx = load_image_index()
    sims = feat.get("sims")

    if sims is None or idx is None:
        r = support = None
        R = None
    else:
        labels = idx[2]
        has_bg = bool((labels == n).any())
        r, support, _ = retrieval_class_scores(sims, labels, n + 1 if has_bg else n)
        R = r[None, :]

    d = decide_batch(R, z[None, :], th)
    fused = d["fused"][0]
    pred = int(d["pred"][0])
    ref_counts = (np.bincount(idx[2], minlength=n + 1)[:n] if idx is not None
                  else np.zeros(n, dtype=int))

    topk: list[JsonDict] = []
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

    nearest_images: list[JsonDict] = []
    if sims is not None and idx is not None:
        for i in np.argsort(-sims)[:10]:
            m = idx[1][int(i)]
            nearest_images.append({
                "landmark_id": m["landmark_id"],
                "landmark": LANDMARK_BY_ID.get(m["landmark_id"], {}).get("landmark", m["landmark_id"]),
                "score": float(sims[int(i)]),
                "file": m.get("file", ""),
            })

    if r is None:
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


def recognize_open_set(image: Image.Image) -> JsonDict:
    return recognize_from_features(cached_recognition_features(image))


def clear_recognition_cache() -> None:
    global _recognition_cache_hits, _recognition_cache_misses
    with _recognition_cache_lock:
        _recognition_cache.clear()
        _recognition_cache_hits = _recognition_cache_misses = 0


def recognition_cache_info() -> dict[str, int]:
    with _recognition_cache_lock:
        return {"size": len(_recognition_cache), "limit": RECOGNITION_CACHE_SIZE,
                "hits": _recognition_cache_hits, "misses": _recognition_cache_misses}


def cached_recognition_features(image: Image.Image) -> JsonDict:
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
        if idx is _recognition_cache_index and RETRIEVAL_MODEL_ID == _recognition_cache_model:
            _recognition_cache[key] = (time.monotonic(), {
                k: v.copy() if isinstance(v, np.ndarray) else v for k, v in features.items()
            })
            _recognition_cache.move_to_end(key)
            while len(_recognition_cache) > RECOGNITION_CACHE_SIZE:
                _recognition_cache.popitem(last=False)
    return features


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
    global _rag_cache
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
    q_emb = model.encode([question], convert_to_numpy=True, normalize_embeddings=True,
                         show_progress_bar=False)[0].astype(np.float32)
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
            "intent": external_intent,
            "focus_reason": "semantic_rag_local",
        }, None

    return ans, external_intent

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
            except Exception:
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
    except Exception:
        return None


def _log_unknown(record: dict[str, Any]) -> None:
    if os.getenv("LOG_UNKNOWN_UPLOADS", "0") != "1":
        return
    try:
        UNKNOWN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(UNKNOWN_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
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
            if img.get("known"):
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

