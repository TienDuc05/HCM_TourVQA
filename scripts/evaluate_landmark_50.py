import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recog_common as rc

rc.ensure_utf8()

from hcm_tourvqa.recognition_core import (
    CALIBRATION_VERSION,
    auroc,
    decide_batch,
    legacy_v56_decide,
    unknown_files,
    wilson_ci,
)


def summarize(pred_k, known_k, top5_k, y, known_u):
    n, m = len(y), len(known_u)
    correct = (pred_k == y)
    acc_open = int((correct & known_k).sum())
    rej_u = int((~known_u).sum()) if m else 0
    top5 = int(sum(int(y[i]) in top5_k[i] for i in range(n)))
    out = {
        "known_test_images": int(n),
        "closed_set_top1": float(correct.mean()) if n else None,
        "top1_known_accuracy": acc_open / n if n else None,
        "top1_known_accuracy_ci95": wilson_ci(acc_open, n),
        "top5_recall": top5 / n if n else None,
        "known_rejected_rate": float((~known_k).mean()) if n else None,
        "known_misidentified_rate": float((known_k & ~correct).mean()) if n else None,
        "unknown_test_images": int(m),
        "unknown_detection_recall": rej_u / m if m else None,
        "unknown_false_positive_rate": (m - rej_u) / m if m else None,
        "unknown_false_positive_rate_ci95": wilson_ci(m - rej_u, m) if m else (None, None),
    }
    if m and n:
        out["balanced"] = (out["top1_known_accuracy"] + out["unknown_detection_recall"]) / 2
    for k in (3, 5):
        hit = [bool(known_k[i] and correct[i]) or (not known_k[i] and int(y[i]) in top5_k[i][:k])
               for i in range(n)]
        out[f"auto_or_suggest_top{k}"] = float(np.mean(hit)) if n else None
    return out


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def creator_disjoint(fk, dk, th, idx, n_cls):
    from collect_commons_category import creator_tokens, same_creator
    from hcm_tourvqa.recognition_core import retrieval_matrix

    creators = {}
    for line in (rc.DATA / "metadata" / "image_sources.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            creators[str(r.get("local_file", "")).replace("\\", "/")] = str(r.get("creator") or "")

    def key(f):
        s = creators.get(f, "").strip()
        return creator_tokens(s) or (frozenset({s.lower()}) if s else frozenset())

    _, meta, labels = idx
    n_cols = n_cls + 1 if (labels == n_cls).any() else n_cls
    col_keys = [key(m["file"]) for m in meta]
    y = fk["y"]
    same = np.array([[bool(k) and same_creator(key(f), [k]) for k in col_keys] for f in fk["files"]], dtype=bool)
    out: dict[str, Any] = {"images": int(len(y)), "images_without_creator": int(sum(not key(f) for f in fk["files"]))}
    for mode, drop_all in (("drop_same_creator", same),
                           ("drop_same_creator_same_landmark", same & (labels[None, :] == y[:, None]))):
        R = np.stack([retrieval_matrix(fk["SIMS"][i, ~drop_all[i]][None], labels[~drop_all[i]], n_cols)[0][0]
                      for i in range(len(y))])
        d = decide_batch(R, fk["Z"], th)
        s = summarize(d["pred"], d["known"], [list(o[:5]) for o in d["order"]], y, np.zeros(0, dtype=bool))
        out[mode] = {**{k: v for k, v in s.items() if not k.startswith("unknown")},
                     "images_affected": int(drop_all.any(axis=1).sum()),
                     "index_entries_dropped_median": float(np.median(drop_all.sum(axis=1)))}
    fresh = ~same.any(axis=1)
    if fresh.any():
        s = summarize(dk["pred"][fresh], dk["known"][fresh], [list(dk["order"][i][:5]) for i in np.where(fresh)[0]],
                      y[fresh], np.zeros(0, dtype=bool))
        out["creator_not_in_index"] = {k: v for k, v in s.items() if not k.startswith("unknown")}
    return out


def test_coverage(L):
    data = json.loads(rc.SPLIT_PATH.read_text(encoding="utf-8"))["classes"]
    counts = {x["id"]: len(data.get(x["id"], {}).get("test", [])) for x in L}
    present = sorted(v for v in counts.values() if v)
    return {"landmarks_with_test": len(present), "landmarks_without_test": sorted(k for k, v in counts.items() if not v),
            "test_per_landmark_min": present[0] if present else 0, "test_per_landmark_max": present[-1] if present else 0,
            "test_per_landmark_median": float(np.median(present)) if present else 0.0}


def main():
    ap = argparse.ArgumentParser(description="Benchmark nhận diện trên tập Test.")
    ap.add_argument("--no-cache", action="store_true", help="Bỏ qua cache đặc trưng, chạy lại CLIP.")
    args = ap.parse_args()

    from hcm_tourvqa import ai_engine

    th, info = ai_engine.RECOG_THRESHOLDS, ai_engine.RECOG_THRESHOLD_INFO
    L = ai_engine.LANDMARKS
    n_cls = len(L)

    print("=" * 78)
    print(f"LANDMARK RECOGNITION BENCHMARK V{CALIBRATION_VERSION} • HELD-OUT TEST")
    print("=" * 78)

    rows = rc.split_rows("test", L)
    if not rows:
        print("Không có ảnh Test. Chạy scripts/split_dataset.py trước.")
        return 2
    idx = ai_engine.load_image_index()
    if idx is None:
        print("[DỪNG] Chưa có image index. Chạy scripts/build_image_index.py trước.")
        return 2

    un = rc.unknown_split_report()
    if un["overlap"]:
        print(f"[DỪNG] Rò rỉ: địa danh có ảnh ở cả unknown_validation/ và unknown_test/: {un['overlap']}")
        print("Chạy lại: python scripts/collect_unknown_test.py")
        return 2
    indexed = {m["file"] for m in idx[1] if m.get("file")}
    test_rel = {str(p.relative_to(rc.ROOT)).replace("\\", "/") for _, p in rows}
    leaked = sorted(indexed & test_rel)
    if leaked:
        print(f"[DỪNG] {len(leaked)} ảnh Test đang nằm trong image index (vd {leaked[0]}).")
        print("Chạy lại scripts/build_image_index.py sau scripts/split_dataset.py.")
        return 2

    print(f"Ngưỡng V5.7: nguồn = {info['source']}"
          + (f" (hiệu chỉnh lúc {info.get('calibrated_at')})" if info["source"] == "calibrated" else ""))
    print(f"  w={th['fusion_weight']}  T={th['accept_score']:.4f}  M={th['accept_margin']:.4f}  "
          f"đồng thuận={'có' if th['require_agreement'] else 'không'}  "
          f"B={'tắt' if th.get('background_margin') is None else round(th['background_margin'], 4)}")
    for w in info["warnings"]:
        print(f"  [CẢNH BÁO] {w}")
    if info["env_overrides"]:
        print(f"  [CẢNH BÁO] Đang bị biến môi trường ghi đè: {info['env_overrides']}")
    if info["source"] != "calibrated":
        print("  [CẢNH BÁO] Chưa hiệu chỉnh -> số liệu V5.7 dưới đây CHƯA đưa vào báo cáo được.")

    print(f"\nẢnh Test đã biết: {len(rows)} | ảnh Test ngoài phạm vi: {un['test_images']} "
          f"({un['test_landmarks']} địa danh)")
    print("Trích đặc trưng CLIP...")
    fk = rc.extract_features(rows, "test_known", use_cache=not args.no_cache, label="đã biết")
    unk_items = [(-1, p) for p in unknown_files(rc.UNKNOWN_TEST)]
    fu = rc.extract_features(unk_items, "test_unknown", use_cache=not args.no_cache,
                             label="ngoài phạm vi") if unk_items else None
    errors = fk["errors"] + (fu["errors"] if fu else [])
    for e in errors:
        print(f"  BỎ QUA {e['file']}: {e['error']}")

    y = fk["y"]
    Rk = rc.retrieval_R(fk)
    Ru = rc.retrieval_R(fu) if fu else None

    dk = decide_batch(Rk, fk["Z"], th)
    du = decide_batch(Ru, fu["Z"], th) if fu else None
    known_u = du["known"] if du else np.zeros(0, dtype=bool)
    new = summarize(dk["pred"], dk["known"], [list(o[:5]) for o in dk["order"]], y, known_u)
    new["auroc_score"] = auroc(dk["score"], du["score"]) if du else None
    new["auroc_margin"] = auroc(dk["margin"], du["margin"]) if du else None
    new["reject_reasons_unknown"] = dict(Counter(du["reason"].tolist())) if du else {}
    new["reject_reasons_known"] = dict(Counter(dk["reason"].tolist()))

    spec = rc.ROOT / "vqa_dataset" / "data" / "metadata" / "new_landmarks_v534.json"
    new_ids = {x["id"] for x in json.loads(spec.read_text(encoding="utf-8"))["landmarks"]} if spec.exists() else set()
    by_group = {}
    for name, want_new in (("old_50", False), ("new_v534", True)):
        mask = np.array([(L[int(c)]["id"] in new_ids) == want_new for c in y], dtype=bool)
        if mask.any():
            s = summarize(dk["pred"][mask], dk["known"][mask], [list(dk["order"][i][:5]) for i in np.where(mask)[0]],
                          y[mask], np.zeros(0, dtype=bool))
            by_group[name] = {k: v for k, v in s.items() if not k.startswith("unknown")}

    disjoint = creator_disjoint(fk, dk, th, idx, n_cls)
    coverage = test_coverage(L)

    known_ref = idx[2] < n_cls
    labels = idx[2][known_ref]
    ids = [x["id"] for x in L]
    old_k = [legacy_v56_decide(fk["SIMS"][i][known_ref], fk["Z"][i], labels, n_cls, class_ids=ids)
             for i in range(len(y))]
    old_u = [legacy_v56_decide(fu["SIMS"][i][known_ref], fu["Z"][i], labels, n_cls, class_ids=ids)
             for i in range(len(fu["Z"]))] if fu else []
    old = summarize(np.array([o[0] for o in old_k]), np.array([o[1] for o in old_k], dtype=bool),
                    [o[2] for o in old_k], y, np.array([o[1] for o in old_u], dtype=bool))

    per_class = {}
    for cls in sorted(set(y.tolist())):
        mask = y == cls
        ok = int(((dk["pred"] == cls) & dk["known"] & mask).sum())
        per_class[L[cls]["id"]] = {"landmark": L[cls]["landmark"], "correct": ok,
                                  "total": int(mask.sum()), "accuracy": ok / int(mask.sum())}
    confusions = Counter()
    for i in range(len(y)):
        if dk["known"][i] and dk["pred"][i] != y[i]:
            confusions[(L[y[i]]["id"], L[int(dk["pred"][i])]["id"])] += 1
    fp_targets = Counter(L[int(dk["pred"][i])]["id"] for i in range(len(known_u)) if known_u[i])

    out = rc.ARTIFACTS / "benchmark_landmark_50.json"
    if out.exists():
        try:
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("version") != CALIBRATION_VERSION:
                shutil.copy2(out, out.with_name("benchmark_landmark_50.v56_backup.json"))
        except Exception:
            pass

    report = {
        "version": CALIBRATION_VERSION,
        **new,
        "thresholds": th,
        "thresholds_source": info["source"],
        "thresholds_warnings": info["warnings"],
        "legacy_v56": old,
        "unknown_sets": un,
        "errors": errors,
        "per_class": per_class,
        "by_group": by_group,
        "creator_disjoint": disjoint,
        "test_coverage": coverage,
        "top_confusions": [{"true": a, "pred": b, "count": c} for (a, b), c in confusions.most_common(10)],
        "unknown_mapped_to": dict(fp_targets.most_common()),
    }
    rc.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    def ci(t):
        return "" if not t or t[0] is None else f" [{t[0]:.2f}–{t[1]:.2f}]"

    print("\n" + "-" * 78)
    print(f"{'Chỉ số (trên Test)':<34}{'V5.6 cũ':>14}{'V5.7 mới':>14}")
    print("-" * 78)
    rows_out = [
        ("Top-1 closed-set (bỏ qua từ chối)", "closed_set_top1"),
        ("Top-1 known accuracy", "top1_known_accuracy"),
        ("Top-5 recall", "top5_recall"),
        ("Ảnh đã biết bị từ chối oan", "known_rejected_rate"),
        ("Ảnh đã biết bị nhận SAI lớp", "known_misidentified_rate"),
        ("Unknown detection recall", "unknown_detection_recall"),
        ("Unknown false-positive rate", "unknown_false_positive_rate"),
        ("Điểm cân bằng", "balanced"),
        ("Tự nhận đúng / đúng trong 3 gợi ý", "auto_or_suggest_top3"),
        ("Tự nhận đúng / đúng trong 5 gợi ý", "auto_or_suggest_top5"),
    ]
    for name, k in rows_out:
        print(f"{name:<34}{fmt(old.get(k)):>14}{fmt(new.get(k)):>14}")
    print("-" * 78)
    print(f"Khoảng tin cậy 95% (V5.7): Top-1{ci(new['top1_known_accuracy_ci95'])}, "
          f"FPR{ci(new['unknown_false_positive_rate_ci95'])}")
    if new["auroc_score"] is not None:
        print(f"AUROC V5.7 (không phụ thuộc ngưỡng): điểm {new['auroc_score']:.4f} | "
              f"margin {new['auroc_margin']:.4f}")
    for name, g in by_group.items():
        print(f"[{name}] {g['known_test_images']} ảnh: tự nhận đúng {fmt(g['top1_known_accuracy'])}"
              f"{ci(g['top1_known_accuracy_ci95'])}, nhận sai lớp {fmt(g['known_misidentified_rate'])}, "
              f"top-5 {fmt(g['top5_recall'])}, tự nhận/5 gợi ý {fmt(g['auto_or_suggest_top5'])}")
    if fp_targets:
        print("Ảnh lạ bị nhận nhầm thành:", ", ".join(f"{k}×{v}" for k, v in fp_targets.most_common(5)))
    print("\nĐộc lập theo tác giả (giữ ngưỡng, chỉ đổi index khi chấm từng ảnh Test):")
    for mode, name in (("drop_same_creator", "bỏ mọi ảnh cùng tác giả"),
                       ("drop_same_creator_same_landmark", "bỏ ảnh cùng tác giả + cùng địa danh")):
        g = disjoint[mode]
        print(f"  {name}: {g['images_affected']}/{disjoint['images']} ảnh bị ảnh hưởng -> tự nhận đúng "
              f"{fmt(g['top1_known_accuracy'])}{ci(g['top1_known_accuracy_ci95'])}, "
              f"nhận sai lớp {fmt(g['known_misidentified_rate'])}, top-5 {fmt(g['top5_recall'])}")
    g = disjoint.get("creator_not_in_index")
    if g:
        print(f"  chỉ ảnh có tác giả không xuất hiện trong index: {g['known_test_images']} ảnh -> tự nhận đúng "
              f"{fmt(g['top1_known_accuracy'])}{ci(g['top1_known_accuracy_ci95'])}")
    print(f"Phủ Test: {coverage['landmarks_with_test']}/{len(L)} địa danh có ảnh Test "
          f"({coverage['test_per_landmark_min']}–{coverage['test_per_landmark_max']} ảnh, trung vị "
          f"{coverage['test_per_landmark_median']:g}); không có Test: {', '.join(coverage['landmarks_without_test'])}")
    print(f"\nKiểm tra tái lập: Top-1 V5.6 tính lại = {fmt(old['top1_known_accuracy'])} "
          f"trên {len(y)} ảnh. Nếu split và index giữ nguyên như lần chạy 15/9 (47 ảnh Test) "
          "thì số này phải đúng bằng 0.5106.")
    print("Report:", out)
    if info["source"] != "calibrated":
        print("[CẢNH BÁO] Cột V5.7 đang dùng ngưỡng MẶC ĐỊNH — chạy calibrate trước khi lấy số liệu.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

