"""
ablation_open_set.py — Đóng góp của lớp nền và zero-shot vào nhận diện tập mở (V5.11).

Dùng đặc trưng đã lưu của prepare_experiment.py (artifacts/features_*.npz, cột
cosine với TỪNG ảnh trong image index — gồm cả ảnh lớp nền), nên không chạy lại
mô hình. Với mỗi biến thể: bỏ cột lớp nền và/hoặc cố định w = 0, HIỆU CHỈNH LẠI
trên Validation bằng recognition_core.sweep, rồi đo trên Test — đúng quy trình
của pipeline chính, chỉ khác phần bị bỏ.

    python scripts/prepare_experiment.py --skip-unknown-download   (trước)
    python scripts/ablation_open_set.py
"""

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recog_common as rc  # noqa: E402
from recognition_core import FUSION_WEIGHT_GRID, decide_batch, retrieval_matrix, sweep, unknown_files  # noqa: E402

rc.ensure_utf8()


def main():
    import ai_engine
    L = ai_engine.LANDMARKS
    C = len(L)
    idx = ai_engine.load_image_index()
    labels = idx[2]
    has_bg = bool((labels == C).any())
    if not has_bg:
        print("Index không có lớp nền — chạy prepare_experiment.py sau khi có ảnh lớp nền.")
        return 1

    feats = {
        "val_k": rc.extract_features(rc.split_rows("validation", L), "validation_known", label="val đã biết"),
        "val_u": rc.extract_features([(-1, p) for p in unknown_files(rc.UNKNOWN_VAL)], "validation_unknown",
                                     label="val ảnh lạ"),
        "test_k": rc.extract_features(rc.split_rows("test", L), "test_known", label="test đã biết"),
        "test_u": rc.extract_features([(-1, p) for p in unknown_files(rc.UNKNOWN_TEST)], "test_unknown",
                                      label="test ảnh lạ"),
    }

    def R_of(f, use_bg):
        if use_bg:
            return retrieval_matrix(f["SIMS"], labels, C + 1)[0]
        keep = labels < C
        return retrieval_matrix(f["SIMS"][:, keep], labels[keep], C)[0]

    variants = [
        ("Đầy đủ (lớp nền + zero-shot)", True, FUSION_WEIGHT_GRID),
        ("Bỏ lớp nền", False, FUSION_WEIGHT_GRID),
        ("Bỏ zero-shot (w = 0)", True, (0.0,)),
        ("Bỏ cả hai (= luật V5.10)", False, (0.0,)),
    ]
    rows = []
    for name, use_bg, weights in variants:
        Rvk, Rvu = R_of(feats["val_k"], use_bg), R_of(feats["val_u"], use_bg)
        best, _ = sweep(Rvk, feats["val_k"]["Z"], feats["val_k"]["y"], Rvu, feats["val_u"]["Z"], weights=weights)
        th = {k: best[k] for k in ("fusion_weight", "require_agreement", "accept_score",
                                   "accept_margin", "background_margin")}
        yk = feats["test_k"]["y"]
        dk = decide_batch(R_of(feats["test_k"], use_bg), feats["test_k"]["Z"], th)
        du = decide_batch(R_of(feats["test_u"], use_bg), feats["test_u"]["Z"], th)
        correct = dk["known"] & (dk["pred"] == yk)
        r = {
            "variant": name, "thresholds": th, "val_balanced": best["balanced"],
            "known_acc": float(correct.mean()), "false_reject": float((~dk["known"]).mean()),
            "wrong_class": float((dk["known"] & (dk["pred"] != yk)).mean()),
            "unknown_reject": float((~du["known"]).mean()), "fpr": float(du["known"].mean()),
        }
        r["balanced"] = (r["known_acc"] + r["unknown_reject"]) / 2
        rows.append(r)

    n_k, n_u = len(feats["test_k"]["y"]), len(feats["test_u"]["Z"])
    print(f"\nTest: {n_k} ảnh đã biết + {n_u} ảnh lạ · ngưỡng mỗi biến thể hiệu chỉnh lại trên Validation")
    print(f"{'Biến thể':<30}{'cb.Val':>8}{'nhận đúng':>11}{'từ chối oan':>13}{'sai lớp':>9}"
          f"{'từ chối lạ':>12}{'FPR':>7}{'cân bằng':>10}")
    for r in rows:
        print(f"{r['variant']:<30}{r['val_balanced']:>8.3f}{r['known_acc']:>11.3f}{r['false_reject']:>13.3f}"
              f"{r['wrong_class']:>9.3f}{r['unknown_reject']:>12.3f}{r['fpr']:>7.3f}{r['balanced']:>10.3f}")
    out = ROOT / "artifacts" / "ablation_open_set.json"
    out.write_text(json.dumps({"test_known": n_k, "test_unknown": n_u, "variants": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
