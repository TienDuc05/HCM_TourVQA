"""
recog_common.py — Phần dùng chung cho calibrate_recognition_thresholds.py và
evaluate_landmark_50.py: đọc split, liệt kê ảnh unknown, trích đặc trưng CLIP
có cache, kiểm tra rò rỉ.

Cache đặc trưng (artifacts/features_<tên>.npz) lưu vector điểm THÔ của từng
ảnh (cosine với từng ảnh Reference + cosine với prompt của 50 địa danh). Nhờ
đó chạy lại calibrate/evaluate, hoặc so sánh luật cũ và mới, không phải chạy
CLIP lần nữa. Cache tự bỏ khi index, model CLIP hoặc danh sách ảnh thay đổi.
"""

import hashlib
import importlib.metadata
import inspect
import json
import marshal
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "vqa_dataset" / "data"
SPLIT_PATH = DATA / "metadata" / "split_manifest.json"
UNKNOWN_VAL = DATA / "unknown_validation"
UNKNOWN_TEST = DATA / "unknown_test"
ARTIFACTS = ROOT / "artifacts"


def ensure_utf8():
    """Windows cp1252 không in được tiếng Việt khi output bị chuyển hướng."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def split_rows(split, landmarks):
    """[(chỉ số lớp, Path ảnh)] của một tập trong split_manifest.json."""
    if not SPLIT_PATH.exists():
        return []
    data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    rows = []
    for ci, lm in enumerate(landmarks):
        c = data.get("classes", {}).get(lm["id"], {})
        for rel in c.get(split, []):
            p = ROOT / rel
            if p.is_file():
                rows.append((ci, p))
    return rows


def _file_signature(path, *, content=False):
    """Index files use their contents; large model files use nanosecond metadata."""
    path = Path(path)
    if not path.is_file():
        return (str(path.resolve()), None)
    st = path.stat()
    if content:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        token = h.hexdigest()
    else:
        token = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return (str(path.resolve()), token)


def _model_signature(model_id, root):
    """Fingerprint local weights/processors and already downloaded HF snapshots."""
    if not model_id:
        return []
    source = Path(model_id)
    local = source if source.is_absolute() else root / source
    folders = [local] if local.is_dir() else []
    if not folders:
        hub_roots = {root / ".hf_home" / "hub", Path.home() / ".cache" / "huggingface" / "hub"}
        if os.environ.get("HF_HOME"):
            hub_roots.add(Path(os.environ["HF_HOME"]) / "hub")
        if os.environ.get("HF_HUB_CACHE"):
            hub_roots.add(Path(os.environ["HF_HUB_CACHE"]))
        cache_name = "models--" + str(model_id).replace("/", "--")
        folders = [hub / cache_name for hub in sorted(hub_roots) if (hub / cache_name).is_dir()]
    signatures = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            is_ref = "refs" in path.relative_to(folder).parts
            if is_ref or path.suffix.lower() in {".json", ".safetensors", ".bin", ".pt", ".pth", ".txt", ".model"}:
                signatures.append(_file_signature(path, content=is_ref or path.suffix.lower() in {".json", ".txt", ".model"}))
    return signatures


def feature_environment_fingerprint(engine):
    """Cache identity independent of the legacy calibration/index fingerprint.

    Index contents, local model metadata, preprocessing and class prompts all
    affect the raw features. No model loading or network access is needed.
    """
    root = Path(engine.ROOT)
    source = []
    for name in ("prepare_image", "clip_image_embedding", "retrieval_embedding",
                 "landmark_prompts", "clip_landmark_prototypes", "recognition_features"):
        func = getattr(engine, name, None)
        try:
            code = inspect.getsource(func)
        except (OSError, TypeError):
            bytecode = getattr(func, "__code__", None)
            code = marshal.dumps(bytecode).hex() if bytecode is not None else None
        source.append((name, code))
    versions = {}
    for package in ("Pillow", "numpy", "torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    payload = {
        "version": 2,
        "model": engine.RETRIEVAL_MODEL_ID,
        "index": [_file_signature(getattr(engine, name), content=True)
                  for name in ("INDEX_PATH", "INDEX_META_PATH", "INDEX_INFO_PATH")],
        "weights": _model_signature(engine.CLIP_MODEL, root)
                   + _model_signature(engine.RETRIEVAL_DINO_MODEL, root),
        "landmarks": engine.LANDMARKS,
        "source": source,
        "versions": versions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _cache_key(paths, index_fp, clip_model, feature_fp=None, labels=None):
    if feature_fp is None:
        # Keep existing three-argument callers safe, including recognition-head comparisons.
        import ai_engine
        feature_fp = feature_environment_fingerprint(ai_engine)
    h = hashlib.sha1()
    h.update(f"features-v2|{index_fp}|{clip_model}|{feature_fp}".encode("utf-8"))
    if labels is not None:
        h.update(json.dumps([int(y) for y in labels]).encode("utf-8"))
    for p in paths:
        h.update(json.dumps(_file_signature(p), ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def extract_features(items, cache_name, use_cache=True, label=""):
    """items: [(nhãn, Path)] với nhãn = chỉ số lớp, hoặc -1 cho ảnh unknown.

    Trả về dict: Z (n, C), SIMS (n, N_ref) hoặc None, y (n,), files, errors.
    """
    import ai_engine
    from PIL import Image
    from recognition_core import index_fingerprint

    idx = ai_engine.load_image_index()
    index_fp = index_fingerprint(ai_engine.INDEX_META_PATH) if idx is not None else "no-index"
    paths = [p for _, p in items]
    key = _cache_key(paths, index_fp, ai_engine.RETRIEVAL_MODEL_ID,
                     feature_environment_fingerprint(ai_engine), labels=[y for y, _ in items])
    cache = ARTIFACTS / f"features_{cache_name}.npz"

    if use_cache and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as d:
                if str(d["key"]) == key:
                    print(f"  [{label}] dùng lại đặc trưng đã lưu ({len(paths)} ảnh) — {cache.name}")
                    sims = d["SIMS"] if d["SIMS"].size else None
                    return {"Z": d["Z"], "SIMS": sims, "y": d["y"],
                            "files": [str(x) for x in d["files"]], "errors": []}
        except Exception:
            pass

    n_cls = len(ai_engine.LANDMARKS)
    Z, SIMS, ys, files, errors = [], [], [], [], []
    for i, (y, p) in enumerate(items, 1):
        try:
            with Image.open(p) as im:
                f = ai_engine.recognition_features(im)
        except RuntimeError:
            raise  # lỗi nạp PyTorch/CLIP: dừng ngay, không SKIP từng ảnh
        except Exception as exc:
            errors.append({"file": str(p), "error": str(exc)})
            continue
        Z.append(f["z"])
        SIMS.append(f["sims"] if f["sims"] is not None else np.zeros(0))
        ys.append(y)
        files.append(str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/"))  # V5.39: nhận cả đường dẫn tương đối
        if i % 25 == 0 or i == len(items):
            print(f"  [{label}] {i}/{len(items)} ảnh")

    Z = np.asarray(Z, dtype=np.float64).reshape(-1, n_cls)
    has_index = idx is not None and len(SIMS) and SIMS[0].size
    SIMS_arr = np.asarray(SIMS, dtype=np.float64) if has_index else np.zeros((0,))
    y_arr = np.asarray(ys, dtype=np.int64)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, Z=Z, SIMS=SIMS_arr, y=y_arr,
                        files=np.asarray(files, dtype=str), key=np.asarray(key))
    return {"Z": Z, "SIMS": SIMS_arr if has_index else None, "y": y_arr,
            "files": files, "errors": errors}


CROSSFIT_FOLDS = 5     # V5.28: ảnh Validation nằm trong index -> chấm chéo 5 phần
CROSSFIT_DUP = 0.92    # ảnh Validation gần trùng nhau (cosine > ngưỡng) luôn cùng một phần


def crossfit_folds(sims_vv, y):
    """Chia ảnh Validation vào CROSSFIT_FOLDS phần: nhóm ảnh gần trùng (union-find trên cosine
    giữa các ảnh Validation), xếp nhóm theo (lớp, thứ tự) rồi chia xoay vòng."""
    m = len(y)
    par = list(range(m))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(m):
        for j in range(i + 1, m):
            if sims_vv[i, j] > CROSSFIT_DUP:
                par[find(i)] = find(j)
    groups = {}
    for i in range(m):
        groups.setdefault(find(i), []).append(i)
    fold = np.zeros(m, dtype=int)
    for t, g in enumerate(sorted(groups.values(), key=lambda g: (y[g[0]], g[0]))):
        fold[g] = t % CROSSFIT_FOLDS
    return fold


def retrieval_R(feats):
    """Ma trận điểm truy hồi theo lớp (n, C) từ ma trận sims đã lưu.

    V5.28: index có thể chứa cả ảnh Validation (build_image_index mặc định). Ảnh nào của `feats`
    nằm trong index thì được chấm CHÉO: bỏ các cột Validation cùng phần với nó (gồm chính nó),
    để không tự khớp với mình — ước lượng đúng cho ảnh mới. Ảnh Test / ảnh lạ không nằm trong index
    nên không đổi."""
    import ai_engine
    from recognition_core import retrieval_matrix
    idx = ai_engine.load_image_index()
    if feats["SIMS"] is None or idx is None:
        return None
    n = len(ai_engine.LANDMARKS)
    _, meta, labels = idx
    # V5.11: ảnh lớp nền mang nhãn n -> R thêm một cột cuối (xem recognition_core)
    n_cols = n + 1 if (labels == n).any() else n
    R, _, _ = retrieval_matrix(feats["SIMS"], labels, n_cols)
    # cột của ảnh GỐC (không phải góc nhìn tăng cường V5.30) -> chia phần; mọi cột của ảnh -> loại
    col_of = {m["file"]: c for c, m in enumerate(meta) if m.get("split") == "validation" and not m.get("view")}
    all_cols = {}
    for c, m in enumerate(meta):
        if m.get("split") == "validation":
            all_cols.setdefault(m["file"], []).append(c)
    rows = [i for i, f in enumerate(feats["files"]) if f in col_of]
    if not rows:
        return R
    cols = [col_of[feats["files"][i]] for i in rows]
    val_cols = np.array(sorted(col_of.values()))
    pos = {c: k for k, c in enumerate(val_cols)}
    file_at = {c: m["file"] for c, m in enumerate(meta)}
    # cosine giữa các ảnh Validation = các cột Validation (ảnh gốc) của chính các dòng này
    sims_vv = np.full((len(val_cols), len(val_cols)), -1.0)
    for i, c in zip(rows, cols):
        sims_vv[pos[c]] = feats["SIMS"][i, val_cols]
    fold = crossfit_folds(np.maximum(sims_vv, sims_vv.T), labels[val_cols])
    for i, c in zip(rows, cols):
        keep = np.ones(len(labels), dtype=bool)
        for vc in val_cols[fold == fold[pos[c]]]:
            keep[all_cols[file_at[vc]]] = False
        R[i] = retrieval_matrix(feats["SIMS"][i, keep][None], labels[keep], n_cols)[0][0]
    print(f"  [chéo {CROSSFIT_FOLDS} phần] {len(rows)} ảnh nằm trong index — mỗi ảnh chấm với index "
          f"bỏ phần Validation của nó")
    return R


def unknown_split_report():
    """In số ảnh ở hai tập unknown và kiểm tra chồng lấn địa danh."""
    from recognition_core import unknown_files, unknown_group, unknown_overlap
    v = unknown_files(UNKNOWN_VAL)
    t = unknown_files(UNKNOWN_TEST)
    overlap = unknown_overlap(UNKNOWN_VAL, UNKNOWN_TEST)
    return {
        "validation_images": len(v),
        "validation_landmarks": len({unknown_group(p) for p in v}),
        "test_images": len(t),
        "test_landmarks": len({unknown_group(p) for p in t}),
        "overlap": overlap,
    }
