import io
import json
import os
import subprocess
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

HF_HOME = ROOT / ".hf_home"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME / "hub"))
os.environ.setdefault("HF_XET_CACHE", str(HF_HOME / "xet"))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_HOME / "datasets"))
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
if (HF_HOME / "hub" / "models--openai--clip-vit-base-patch32").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
IMAGES = ROOT / "vqa_dataset" / "data" / "images"
INDEX = ROOT / "artifacts" / "image_index.npz"
INDEX_META = ROOT / "artifacts" / "image_index_meta.json"
SPLIT = ROOT / "vqa_dataset" / "data" / "metadata" / "split_manifest.json"
VALID = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_files() -> list[Path]:
    return [p for p in IMAGES.rglob("*") if p.is_file() and p.suffix.lower() in VALID]


def index_is_stale(files: list[Path]) -> bool:
    if not files:
        return False
    if not (INDEX.exists() and INDEX_META.exists()):
        return True
    try:
        indexed = {m.get("file") for m in json.loads(INDEX_META.read_text(encoding="utf-8"))}
        classes = json.loads(SPLIT.read_text(encoding="utf-8"))["classes"] if SPLIT.exists() else None
    except (OSError, ValueError, KeyError):
        return True
    wanted: list[Path]
    if classes is None:
        wanted = files
    else:
        wanted = [ROOT / f for c in classes.values() for sp in ("reference", "validation") for f in c.get(sp, [])]
    return any(p.is_file() and p.relative_to(ROOT).as_posix() not in indexed for p in wanted)


def main() -> int:
    files = image_files()
    print(f"Ảnh thật trong dataset: {len(files)}")

    if os.getenv("AUTO_BUILD_INDEX", "1") == "1" and index_is_stale(files):
        print("Image index chưa có hoặc đã cũ -> tự build index...")
        code = subprocess.call([sys.executable, str(ROOT / "scripts" / "build_image_index.py")])
        if code != 0:
            print("Build index chưa thành công; web vẫn có thể chạy bằng CLIP zero-shot.")

    print("\nKhởi động web...")
    return subprocess.call([sys.executable, "-m", "hcm_tourvqa.web_app"], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

