import argparse
import io
import json
import sys
from datetime import datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_duplicates import VALID, dhash
from hcm_tourvqa import ai_engine as E
from hcm_tourvqa.recognition_core import wilson_ci

NEW_TEST = ROOT / "vqa_dataset" / "data" / "new_test"
UNKNOWN_DIR = "_unknown"
OUT = ROOT / "artifacts" / "benchmark_new_test.json"
DUP_HAMMING = 4
DATASET_DIRS = [ROOT / "vqa_dataset" / "data" / d for d in ("images", "background", "unknown_validation", "unknown_test")]


def images_in(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID)


def rel(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")


def dataset_hashes():
    hashes = []
    for folder in DATASET_DIRS:
        for p in images_in(folder):
            try:
                hashes.append((dhash(p), p))
            except OSError:
                continue
    return hashes


def nearest_duplicate(h, hashes):
    best = min(hashes, key=lambda item: bin(h ^ item[0]).count("1"), default=None)
    if best is None or bin(h ^ best[0]).count("1") > DUP_HAMMING:
        return None
    return rel(best[1])


def rate(k, n):
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [None if lo is None else round(lo, 4), None if hi is None else round(hi, 4)]}


def collect(folder):
    items, skipped = [], []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        if sub.name == UNKNOWN_DIR:
            label = None
        elif sub.name in E.LANDMARK_BY_ID:
            label = sub.name
        else:
            skipped.append(sub.name)
            continue
        items += [(p, label) for p in images_in(sub)]
    return items, skipped


def main():
    ap = argparse.ArgumentParser(description="Đo nhận diện trên tập Test mới (ảnh ngoài dataset, chưa dùng khi phát triển).")
    ap.add_argument("--folder", type=Path, default=NEW_TEST)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if not args.folder.is_dir():
        args.folder.mkdir(parents=True)
    items, skipped = collect(args.folder)
    if skipped:
        print(f"Bỏ qua thư mục không khớp mã địa danh: {', '.join(skipped)}")
    if not items:
        raise SystemExit(f"Chưa có ảnh trong {args.folder}. Tạo thư mục con theo mã địa danh (vd chobenthanh/) "
                         f"và {UNKNOWN_DIR}/ cho công trình ngoài danh sách - xem README mục \"Tập Test mới\".")

    print(f"Đang tính dHash {len(DATASET_DIRS)} thư mục dữ liệu để loại ảnh trùng ...")
    hashes = dataset_hashes()
    rows = []
    for i, (path, label) in enumerate(items, 1):
        dup = nearest_duplicate(dhash(path), hashes)
        rec = E.recognize_open_set(E.open_upload(str(path)))
        top5 = [t["id"] for t in rec["topk"]]
        rows.append({"file": rel(path) if path.is_relative_to(ROOT) else str(path), "label": label,
                     "known": rec["known"], "pred": top5[0] if top5 else None, "top5": top5,
                     "score": round(rec["fused_score"], 4), "margin": round(rec["margin"], 4),
                     "duplicate_of": dup})
        print(f"  [{i}/{len(items)}] {path.parent.name}/{path.name}: "
              f"{'nhận ' + str(top5[0]) if rec['known'] else 'từ chối'}{' (trùng ảnh dataset)' if dup else ''}")

    clean = [r for r in rows if not r["duplicate_of"]]
    known = [r for r in clean if r["label"]]
    unknown = [r for r in clean if not r["label"]]
    auto = sum(r["known"] and r["pred"] == r["label"] for r in known)
    wrong = sum(r["known"] and r["pred"] != r["label"] for r in known)
    rejected = sum(not r["known"] for r in known)
    in_suggestions = sum(not r["known"] and r["label"] in r["top5"] for r in known)
    top5 = sum(r["label"] in r["top5"] for r in known)
    false_accept = sum(r["known"] for r in unknown)

    per_class = {}
    for r in known:
        c = per_class.setdefault(r["label"], {"landmark": E.LANDMARK_BY_ID[r["label"]]["landmark"], "n": 0, "auto_correct": 0})
        c["n"] += 1
        c["auto_correct"] += int(r["known"] and r["pred"] == r["label"])
    missing = [p["id"] for p in E.LANDMARKS if p["id"] not in per_class]
    by_source = {}
    for r in known:
        name = Path(r["file"]).name
        src = "openverse_flickr" if name.startswith("ov_") else "official_site" if name.startswith("os_") else "other"
        by_source.setdefault(src, []).append(r)
    by_source = {src: {"auto_correct": rate(sum(r["known"] and r["pred"] == r["label"] for r in sub), len(sub)),
                       "wrong_landmark": rate(sum(r["known"] and r["pred"] != r["label"] for r in sub), len(sub))}
                 for src, sub in sorted(by_source.items())}

    summary = {
        "version": (ROOT / "VERSION").read_text(encoding="utf-8").strip() if (ROOT / "VERSION").exists() else None,
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "folder": str(args.folder),
        "thresholds_source": E.RECOG_THRESHOLD_INFO.get("source"),
        "images": len(rows), "excluded_duplicates": len(rows) - len(clean),
        "known_images": len(known), "known_classes": len(per_class), "unknown_images": len(unknown),
        "auto_correct": rate(auto, len(known)),
        "wrong_landmark": rate(wrong, len(known)),
        "rejected": rate(rejected, len(known)),
        "auto_or_in_5_suggestions": rate(auto + in_suggestions, len(known)),
        "top5": rate(top5, len(known)),
        "unknown_false_accept": rate(false_accept, len(unknown)),
        "by_source": by_source,
        "per_class": per_class,
        "classes_without_images": missing,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def show(name, r):
        if r["n"]:
            print(f"  {name:38s} {r['rate']:.3f}  [{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}]  ({r['k']}/{r['n']})")
        else:
            print(f"  {name:38s} -")
    print(f"\nTập Test mới: {len(known)} ảnh của {len(per_class)}/{len(E.LANDMARKS)} địa danh, {len(unknown)} ảnh ngoài danh sách"
          f", loại {len(rows) - len(clean)} ảnh trùng dataset")
    show("Tự nhận đúng", summary["auto_correct"])
    show("Nhận sai địa danh", summary["wrong_landmark"])
    show("Từ chối", summary["rejected"])
    show("Tự nhận đúng hoặc đúng trong 5 gợi ý", summary["auto_or_in_5_suggestions"])
    show("Top-5", summary["top5"])
    show("Ảnh ngoài danh sách bị nhận nhầm", summary["unknown_false_accept"])
    for src, r in by_source.items():
        show(f"Tự nhận đúng - {src}", r["auto_correct"])
    if missing:
        print(f"  Chưa có ảnh: {len(missing)} địa danh")
    print(f"-> {rel(args.out) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
