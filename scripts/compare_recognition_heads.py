import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recog_common as rc

rc.ensure_utf8()

from hcm_tourvqa.recognition_core import (auroc, decide_batch, index_fingerprint, sweep, unknown_files,
                              wilson_ci)

C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
ADOPT_MIN_GAIN = 0.02
OUT = rc.ARTIFACTS / "recognition_heads.json"


def raw_embeddings(items, name, E):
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
    best = max(C_GRID, key=lambda c: (scores[c], -c))
    return best, scores


def _round(v, nd):
    return None if v is None else round(v, nd)


def metrics(R, Z, y, Ru, Zu, th):
    dk = decide_batch(R, Z, th)
    du = decide_batch(Ru, Zu, th)
    nk, nu = len(y), Zu.shape[0]
    ka = int(((dk["pred"] == y) & dk["known"]).sum())
    fp = int(du["known"].sum())
    kacc, urej = ka / nk, 1 - fp / nu
    return {
        "known_acc": round(kacc, 4), "known_acc_ci": [_round(v, 3) for v in wilson_ci(ka, nk)],
        "false_reject": round(float((~dk["known"]).mean()), 4),
        "wrong_class": round(float(((dk["pred"] != y) & dk["known"]).mean()), 4),
        "closed_set_top1": round(float((dk["pred"] == y).mean()), 4),
        "unknown_reject": round(urej, 4), "fpr": round(1 - urej, 4),
        "fpr_ci": [_round(v, 3) for v in wilson_ci(fp, nu)],
        "balanced": round((kacc + urej) / 2, 4),
        "auroc_score": _round(auroc(dk["score"], du["score"]), 4),
        "auroc_margin": _round(auroc(dk["margin"], du["margin"]), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="đo thêm trên Test (sau khi đã chọn trên Validation)")
    args = ap.parse_args()

    from hcm_tourvqa import ai_engine as E
    from sklearn.linear_model import LogisticRegression

    n = len(E.LANDMARKS)
    index = E.load_image_index()
    if index is None:
        raise SystemExit("Chưa có image index - chạy python scripts/build_image_index.py trước.")
    emb, _, labels = index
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

