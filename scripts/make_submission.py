"""
make_submission.py — đóng gói BẢN NỘP gọn (V5.37, 11/10/2026).

    python scripts/make_submission.py                      # cập nhật ZIP gốc bên cạnh thư mục dự án
    python scripts/make_submission.py --out <thư mục>
    python scripts/make_submission.py --dry-run
    python scripts/make_submission.py --output <đường dẫn>.zip
    python scripts/make_submission.py --mode source --dry-run

Gồm: mã nguồn, dữ liệu (ảnh + metadata + bộ ảnh lạ + lớp nền), index, ngưỡng, DINOv2 đã fine-tune,
kết quả đo nhỏ, tài liệu. KHÔNG gồm:
  - 58 ảnh báo chí giấy phép "research-only" (chỉ nghiên cứu nội bộ, không được phân phối lại) —
    danh sách ghi ở vqa_dataset/data/metadata/research_only_excluded.json;
  - .hf_home (mô hình Hugging Face — web tự tải lần đầu), .venv_gpu, vqa_model/checkpoints (BLIP
    giai đoạn 1, số baseline đã lưu), artifacts/archive, artifacts/backbones (đặc trưng so sánh
    backbone), archive/, log, cache đặc trưng, artifacts/_qa_* (đo nháp), dữ liệu nháp
    vqa_dataset/data/_* , __pycache__.
Không thêm file hướng dẫn riêng: cách chạy bản nộp ở README.md (mục "Chạy từ bản nộp (ZIP)").
Ghi xong thì mở lại zip để kiểm tra (CRC, file bắt buộc, ảnh bị loại, thư mục cấm).
--dry-run chỉ thống kê, không tạo thư mục/ZIP hay sửa metadata. Mặc định cập nhật ZIP gốc cùng tên
thư mục dự án (ghi tạm, kiểm tra đạt mới thay), không tạo thư mục ban_nop.
"""

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "vqa_dataset" / "data" / "metadata"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

TOP_DIRS = ["web", "docs", "scripts", "tests", "vqa_dataset", "vqa_model", "artifacts"]
TOP_FILES = ["*.py", "VERSION", "README.md", "requirements*.txt", ".gitignore"]
SKIP_PREFIXES = ["vqa_model/checkpoints/", "artifacts/archive/", "artifacts/backbones/",
                 "artifacts/pipeline_logs/", "artifacts/_qa_"]
STORED = {".jpg", ".jpeg", ".png", ".webp", ".npz", ".safetensors", ".zip"}  # đã nén sẵn


def research_only_files():
    rows = []
    for line in (META / "image_sources.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        if "research" in str(r.get("license", "")).lower():
            rows.append({k: r.get(k) for k in ("local_file", "landmark_id", "source_url", "license")})
    return rows


def skip(rel, mode="runtime"):
    parts = rel.split("/")
    if any(p in {"__pycache__", ".venv", ".venv_gpu", ".hf_home", ".git", "archive"} for p in parts):
        return True
    if rel.endswith((".pyc", ".pyo", ".log", ".zip", ".tmp")):
        return True
    if rel.startswith("vqa_dataset/data/") and any(p.startswith("_") for p in parts[2:]):
        return True  # _staging, _quarantine, _label_sheets, _unknown_sheets, background/_sheets, ...
    if any(rel.startswith(p) for p in SKIP_PREFIXES):
        return True
    if rel.startswith("artifacts/"):
        if len(parts) > 2:
            return parts[1] != "dinov2_ft" or mode == "source"
        name = parts[-1]
        if name in {"wiki_cache.json", "unknown_candidates.jsonl"} or "backup" in name or name.startswith("_"):
            return True
        if name.endswith(".npz"):
            return name != "image_index.npz" or mode == "source"
    if mode == "source" and rel.startswith("vqa_dataset/data/"):
        if rel.rstrip("/") in {"vqa_dataset/data", "vqa_dataset/data/metadata"}:
            return False
        return not rel.startswith("vqa_dataset/data/metadata/")
    return False


def collect(excluded, mode="runtime"):
    files = []
    for pat in TOP_FILES:
        files += [p for p in ROOT.glob(pat) if p.is_file()]
    for d in TOP_DIRS:
        folder = ROOT / d
        if not folder.exists():
            continue
        for current, dirs, names in os.walk(folder, followlinks=False):
            base = Path(current)
            dirs[:] = [name for name in dirs
                       if not (base / name).is_symlink()
                       and not skip((base / name).relative_to(ROOT).as_posix() + "/", mode)]
            files.extend(base / name for name in names if not (base / name).is_symlink())
    out = {}
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if not skip(rel, mode) and rel not in excluded:
            out[rel] = p
    # artifacts/ (index) ghi CUỐI: công cụ giải nén không giữ giờ sửa tệp thì index vẫn mới hơn ảnh,
    # start_ai.py không tưởng index cũ mà dựng lại (thiếu ảnh research-only -> khác bản đã đo).
    return dict(sorted(out.items(), key=lambda kv: (kv[0].startswith("artifacts/"), kv[0])))


def main():
    ap = argparse.ArgumentParser(description="Đóng gói bản nộp gọn.")
    ap.add_argument("--out", default=str(ROOT.parent), help="thư mục chứa ZIP; mặc định cạnh thư mục dự án")
    ap.add_argument("--output", type=Path, help="đường dẫn ZIP khác mặc định")
    ap.add_argument("--dry-run", action="store_true", help="chỉ kiểm tra thành phần/kích thước, không ghi file")
    ap.add_argument("--mode", choices=("runtime", "source"), default="runtime",
                    help="runtime: gồm ảnh/index/DINOv2; source: mã, metadata và kết quả nhỏ")
    ap.add_argument("--max-size-mib", type=float, default=1536,
                    help="dừng nếu tổng tệp trước nén vượt mức này; mặc định 1536 MiB")
    args = ap.parse_args()

    ro = research_only_files()
    excluded_report = json.dumps({
        "note": "Ảnh báo chí giấy phép research-only: dùng nội bộ để huấn luyện/đo, KHÔNG phân phối lại "
                "nên không có trong bản nộp. Index/kết quả đo đã gồm đặc trưng của chúng.",
        "count": len(ro), "files": ro}, ensure_ascii=False, indent=1)
    excluded = {str(r["local_file"]).replace("\\", "/") for r in ro}

    files = collect(excluded, args.mode)
    # Báo cáo giấy phép được tạo trong ZIP, không sửa dữ liệu của dự án khi đóng gói.
    report_rel = "vqa_dataset/data/metadata/research_only_excluded.json"
    files.pop(report_rel, None)
    name = f"HCM_TourVQA_{VERSION}"
    default_name = ROOT.name if args.mode == "runtime" else f"{ROOT.name}_source"
    zpath = (args.output or Path(args.out) / f"{default_name}.zip").resolve()
    if zpath.suffix.lower() != ".zip":
        raise SystemExit("[DỪNG] --output phải là đường dẫn .zip.")
    must = ["VERSION", "web_app.py", "web/index.html", "web/style.css", "web/app.js", "vqa_dataset/data/metadata/vqa_dataset.json"]
    if args.mode == "runtime":
        must += ["artifacts/image_index.npz", "artifacts/image_index_info.json", "artifacts/image_index_meta.json",
                 "artifacts/threshold_calibration.json", "artifacts/dinov2_ft/model.safetensors",
                 "artifacts/dinov2_ft/config.json", "artifacts/dinov2_ft/preprocessor_config.json"]
    missing = [m for m in must if m not in files]
    if missing:
        raise SystemExit(f"[DỪNG] Thiếu tệp bắt buộc: {missing}")
    sizes = {rel: p.stat().st_size for rel, p in files.items()}
    total = sum(sizes.values()) + len(excluded_report.encode("utf-8"))
    print(f"Chế độ {args.mode}: {len(files) + 1} tệp, {total / 2**20:.1f} MiB trước nén; "
          f"loại {len(excluded)} ảnh research-only.")
    groups = {}
    for rel, size in sizes.items():
        group = "/".join(rel.split("/")[:3]) if rel.startswith("vqa_dataset/") else rel.split("/")[0]
        groups[group] = groups.get(group, 0) + size
    for group, size in sorted(groups.items(), key=lambda row: row[1], reverse=True)[:8]:
        print(f"  {group}: {size / 2**20:.1f} MiB")
    print(f"Đích: {zpath}")
    if args.max_size_mib <= 0 or total > args.max_size_mib * 2**20:
        raise SystemExit("[DỪNG] Vượt giới hạn dung lượng hoặc giới hạn không hợp lệ. "
                         "Dùng --mode source hoặc tăng --max-size-mib sau khi xem thống kê.")
    if args.dry_run:
        print("Dry-run xong: chưa tạo ZIP/thư mục, metadata giữ nguyên.")
        return
    zpath.parent.mkdir(parents=True, exist_ok=True)
    # Ghi ra file tạm, kiểm tra đạt mới thay vào zpath: lỗi giữa chừng thì bản nộp đang có vẫn nguyên.
    tmp = zpath.with_name(zpath.name + ".tmp")

    print(f"Đóng gói {name}: {len(files)} tệp, loại {len(excluded)} ảnh research-only ...")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, p in files.items():
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            z.write(p, f"{name}/{rel}", compress_type=ctype)
        z.writestr(f"{name}/{report_rel}", excluded_report)

    # Kiểm tra lại zip vừa ghi.
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        names = z.namelist()
    leaked = [n for n in names if n.split("/", 1)[1] in excluded]
    forbidden = [n for n in names if any(s in n for s in ("/.hf_home/", "/.venv_gpu/", "__pycache__", "/_quarantine/",
                                                          "/_staging", "/checkpoints/", "/archive/", "/pipeline_logs/"))]
    must += [report_rel, "README.md"]
    missing = [m for m in must if f"{name}/{m}" not in names]
    print(f"   testzip: {'OK' if bad is None else 'LỖI ' + bad} · ảnh research-only lọt vào: {len(leaked)} · "
          f"thư mục cấm: {len(forbidden)} · thiếu tệp bắt buộc: {missing or 'không'}")
    if bad is not None or leaked or forbidden or missing:
        tmp.unlink()
        raise SystemExit("[LỖI] Bản nộp không đạt kiểm tra — xem dòng trên; zip đang có giữ nguyên.")
    os.replace(tmp, zpath)
    print(f"-> {zpath} ({zpath.stat().st_size / 2**30:.2f} GB, {len(names)} mục)")


if __name__ == "__main__":
    main()
