"""
compare_recognition_heads.py — V5.18: thử thay HÀM ĐIỂM THEO LỚP của tầng nhận diện.

Đang dùng (V5.7–V5.17): r[c] = 0,58·max + 0,42·mean của top-5 cosine giữa ảnh hỏi và ảnh
Reference của lớp c (truy hồi kNN, recognition_core.retrieval_class_scores).
Thử: logistic regression (linear probe) học trên CHÍNH các vector của image index — 586 ảnh
Reference (50 lớp) + 283 ảnh lớp nền (lớp thứ 51) — r[c] = xác suất (hoặc log-xác suất) lớp c.
Mọi biến thể đi qua CÙNG luật quyết định và CÙNG cách dò ngưỡng (recognition_core.decide_batch
/ sweep: điểm, margin, khoảng cách với lớp nền, trọng số zero-shot), nên chỉ khác hàm điểm.

Kỷ luật đánh giá:
  - C của logistic regression chọn bằng kiểm định chéo trên ảnh REFERENCE (không nhìn Validation).
  - Chọn biến thể trên VALIDATION (131 ảnh đã biết + 95 ảnh lạ), quy tắc đặt trước: chỉ đổi khi
    điểm cân bằng Validation hơn cách đang dùng >= 0,02 VÀ AUROC margin không kém hơn.
  - Test (107 + 93) chỉ chạy khi gọi --test, sau khi đã chọn.

    python scripts/compare_recognition_heads.py          # Validation
    python scripts/compare_recognition_heads.py --test   # thêm Test (chạy MỘT lần)

Kết quả: artifacts/recognition_heads.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recog_common as rc  # noqa: E402

rc.ensure_utf8()

from recognition_core import (auroc, decide_batch, index_fingerprint, sweep, unknown_files,  # noqa: E402
                              wilson_ci)

C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
ADOPT_MIN_GAIN = 0.02
OUT = rc.ARTIFACTS / "recognition_heads.json"


def raw_embeddings(items, name, E):
    """Vector truy hồi (CLIP ⊕ DINOv2, như image index) của từng ảnh; cache theo khoá của
    recog_common (đổi index / model / ảnh thì tính lại)."""
    from PIL import Image
    paths = [p for _, p in items]
    key = rc._cache_key(paths, index_fingerprint(E.INDEX_META_PATH), E.RETRIEVAL_MODEL_ID)
    cache = rc.ARTIFACTS / f"embeddings_{name}.npz"
    if cache.exists():
        d = np.load(cache)
        if str(d["key"]) == key:
            return d["X"]
    X = []
    for i, p in enumerate(paths, 1):
        with Image.open(p) as im:
            X.append(E.retrieval_embedding(im.convert("RGB")))
        if i % 50 == 0 or i == len(paths):
            print(f"  [{name}] {i}/{len(paths)}")
    X = np.asarray(X, dtype=np.float32)
    np.savez_compressed(cache, X=X, key=np.asarray(key))
    return X


def choose_C(X, y, n_classes):
    """Kiểm định chéo 2 phần × 3 lần trên ảnh Reference + lớp nền; độ đo = top-1 trên ảnh
    địa danh (lớp nền vẫn là một lớp khi huấn luyện). Lớp ít nhất có 2 ảnh nên chỉ chia 2 phần."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    scores = {}
    for C in C_GRID:
        acc = []
        for seed in range(3):
            for tr, te in StratifiedKFold(n_splits=2, shuffle=True, random_state=seed).split(X, y):
                clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X[tr], y[tr])
                m = y[te] < n_classes
                acc.append(float((clf.predict(X[te][m]) == y[te][m]).mean()))
        scores[C] = round(float(np.mean(acc)), 4)
    best = max(C_GRID, key=lambda c: (scores[c], -c))  # hoà -> C nhỏ hơn (điều chuẩn mạnh hơn)
    return best, scores


def metrics(R, Z, y, Ru, Zu, th):
    dk = decide_batch(R, Z, th)
    du = decide_batch(Ru, Zu, th)
    nk, nu = len(y), Zu.shape[0]
    ka = int(((dk["pred"] == y) & dk["known"]).sum())
    fp = int(du["known"].sum())
    kacc, urej = ka / nk, 1 - fp / nu
    return {
        "known_acc": round(kacc, 4), "known_acc_ci": [round(v, 3) for v in wilson_ci(ka, nk)],
        "false_reject": round(float((~dk["known"]).mean()), 4),
        "wrong_class": round(float(((dk["pred"] != y) & dk["known"]).mean()), 4),
        "closed_set_top1": round(float((dk["pred"] == y).mean()), 4),
        "unknown_reject": round(urej, 4), "fpr": round(1 - urej, 4),
        "fpr_ci": [round(v, 3) for v in wilson_ci(fp, nu)],
        "balanced": round((kacc + urej) / 2, 4),
        "auroc_score": round(auroc(dk["score"], du["score"]), 4),
        "auroc_margin": round(auroc(dk["margin"], du["margin"]), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="đo thêm trên Test (sau khi đã chọn trên Validation)")
    args = ap.parse_args()

    import ai_engine as E
    from sklearn.linear_model import LogisticRegression

    n = len(E.LANDMARKS)
    emb, _, labels = E.load_image_index()
    emb = emb.astype(np.float64)
    sets = {"val": ("validation", rc.UNKNOWN_VAL)}
    if args.test:
        sets["test"] = ("test", rc.UNKNOWN_TEST)

    feats, X = {}, {}
    for s, (split, unk_dir) in sets.items():
        k_items = rc.split_rows(split, E.LANDMARKS)
        u_items = [(-1, p) for p in unknown_files(unk_dir)]
        feats[s + "_k"] = rc.extract_features(k_items, f"{split}_known", label=f"{split} đã biết")
        feats[s + "_u"] = rc.extract_features(u_items, f"{split}_unknown", label=f"{split} ảnh lạ")
        X[s + "_k"] = raw_embeddings(k_items, f"{split}_known", E).astype(np.float64)
        X[s + "_u"] = raw_embeddings(u_items, f"{split}_unknown", E).astype(np.float64)
        # kiểm tra vector mới khớp đặc trưng đã lưu (cùng model, cùng index)
        for part in ("_k", "_u"):
            gap = float(np.abs(X[s + part] @ emb.T - feats[s + part]["SIMS"]).max())
            if gap > 1e-3:
                raise SystemExit(f"Vector {s}{part} lệch đặc trưng đã lưu ({gap:.4f}) — chạy lại evaluate_landmark_50.py")

    print("Chọn C bằng kiểm định chéo trên ảnh Reference...")
    C, cv = choose_C(emb, labels, n)
    print(f"  top-1 CV: {cv} -> C = {C}")
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(emb, labels)
    assert list(clf.classes_) == list(range(n + 1)), "thiếu lớp trong index"

    def heads(s):
        P = clf.predict_proba(X[s])
        return {
            "knn (đang dùng)": rc.retrieval_R(feats[s]),
            "logreg — xác suất": P,
            "logreg — log xác suất": np.log(np.clip(P, 1e-12, 1.0)),
        }

    hk, hu = heads("val_k"), heads("val_u")
    result = {"C": C, "cv_top1": {str(k): v for k, v in cv.items()}, "variants": {}}
    for name in hk:
        best, _ = sweep(hk[name], feats["val_k"]["Z"], feats["val_k"]["y"], hu[name], feats["val_u"]["Z"])
        th = {k: best[k] for k in ("fusion_weight", "accept_score", "accept_margin", "require_agreement",
                                    "background_margin")}
        result["variants"][name] = {"thresholds": th, "validation": metrics(
            hk[name], feats["val_k"]["Z"], feats["val_k"]["y"], hu[name], feats["val_u"]["Z"], th)}

    base = result["variants"]["knn (đang dùng)"]["validation"]
    cands = [(v["validation"]["balanced"], name) for name, v in result["variants"].items()
             if name != "knn (đang dùng)"
             and v["validation"]["balanced"] >= base["balanced"] + ADOPT_MIN_GAIN
             and v["validation"]["auroc_margin"] >= base["auroc_margin"]]
    result["chosen_on_validation"] = max(cands)[1] if cands else "knn (đang dùng)"
    result["rule"] = (f"đổi khi cân bằng Validation hơn >= {ADOPT_MIN_GAIN} và AUROC margin không kém; "
                      "nếu nhiều biến thể đạt thì lấy cân bằng cao nhất")

    if args.test:
        tk, tu = heads("test_k"), heads("test_u")
        for name, v in result["variants"].items():
            v["test"] = metrics(tk[name], feats["test_k"]["Z"], feats["test_k"]["y"],
                                tu[name], feats["test_u"]["Z"], v["thresholds"])

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["known_acc", "false_reject", "wrong_class", "closed_set_top1", "fpr", "balanced",
            "auroc_score", "auroc_margin"]
    for part in (["validation", "test"] if args.test else ["validation"]):
        print(f"\n== {part} ==")
        print(f"{'biến thể':24}" + "".join(f"{c[:12]:>13}" for c in cols))
        for name, v in result["variants"].items():
            print(f"{name:24}" + "".join(f"{v[part][c]:>13.4f}" for c in cols))
    print(f"\nChọn trên Validation: {result['chosen_on_validation']}  ({result['rule']})")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
