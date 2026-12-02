import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import IO, Any, cast

import numpy as np
from PIL import Image, ImageOps

from .project_data import (
    BACKGROUND_ID, CALIBRATION_PATH, INDEX_INFO_PATH, INDEX_META_PATH, INDEX_PATH, LANDMARK_BY_ID,
    LANDMARK_INDEX, LANDMARKS, ROOT, ImageIndex, JsonDict, ModelPack, Vector,
)
from .recognition_core import decide_batch, load_thresholds, retrieval_class_scores


CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
_DINO_FT = "artifacts/dinov2_ft"
RETRIEVAL_DINO_MODEL = os.getenv(
    "RETRIEVAL_DINO_MODEL",
    _DINO_FT if (ROOT / _DINO_FT / "config.json").exists() else "facebook/dinov2-small",
).strip()
RETRIEVAL_MODEL_ID = CLIP_MODEL + (f"+{RETRIEVAL_DINO_MODEL}" if RETRIEVAL_DINO_MODEL else "")


RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)


def reload_thresholds() -> tuple[dict[str, Any], dict[str, Any]]:
    thresholds, info = load_thresholds(CALIBRATION_PATH, INDEX_META_PATH, model_id=RETRIEVAL_MODEL_ID)
    RECOG_THRESHOLDS.clear()
    RECOG_THRESHOLDS.update(thresholds)
    RECOG_THRESHOLD_INFO.clear()
    RECOG_THRESHOLD_INFO.update(info)
    return RECOG_THRESHOLDS, RECOG_THRESHOLD_INFO


for _w in RECOG_THRESHOLD_INFO["warnings"]:
    print(f"[nhận diện] CẢNH BÁO: {_w}", file=sys.stderr)


_clip_cache: ModelPack | None = None
_dino_cache: ModelPack | None = None
_clip_prototypes_cache: Vector | None = None
_image_index_cache: ImageIndex | None = None

RECOGNITION_CACHE_SIZE = max(0, min(256, int(os.getenv("RECOGNITION_CACHE_SIZE", "64"))))
RECOGNITION_CACHE_TTL = max(0.0, float(os.getenv("RECOGNITION_CACHE_TTL", "300")))
_recognition_cache: OrderedDict[tuple[tuple[int, int], bytes], tuple[float, JsonDict]] = OrderedDict()
_recognition_cache_lock = threading.RLock()
_recognition_cache_index: ImageIndex | None = None
_recognition_cache_model: str | None = None
_recognition_cache_hits = 0
_recognition_cache_misses = 0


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
    except (OSError, ValueError):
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
