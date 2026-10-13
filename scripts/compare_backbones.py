"""
compare_backbones.py — So sánh backbone trích đặc trưng cho truy hồi ảnh (V5.10).

CHỈ dùng Reference + Validation (+ ảnh lạ của Validation). Không đọc tập Test:
backbone được chọn ở đây, Test chỉ chạy một lần sau đó bằng prepare_experiment.

Với mỗi backbone: trích embedding (có cache trong artifacts/backbones/), tính
điểm lớp bằng recognition_core.retrieval_matrix, dò ngưỡng bằng
recognition_core.sweep (chỉ truy hồi ảnh, w = 0) và in:
closed-set top-1, known acc / từ chối ảnh lạ / điểm cân bằng tại ngưỡng tốt
nhất, AUROC (điểm, margin) và thời gian trích đặc trưng mỗi ảnh trên máy này.

    python scripts/compare_backbones.py                   # tất cả
    python scripts/compare_backbones.py --only dinov2-small,clip-b32
    python scripts/compare_backbones.py --only clip-b32,dinov2-small,clip-b32+dinov2-small
Tổ hợp "a+b" ghép vector của a và b (phải có a, b đứng trước trong --only).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recog_common as rc  # noqa: E402
from recognition_core import auroc, decide_batch, retrieval_matrix, sweep, unknown_files  # noqa: E402

rc.ensure_utf8()
CACHE = ROOT / "artifacts" / "backbones"

# tên -> (họ mô hình, id HuggingFace, cách lấy vector)
BACKBONES = {
    "clip-b32": ("clip", "openai/clip-vit-base-patch32", "proj"),
    "clip-b32-flip": ("clip", "openai/clip-vit-base-patch32", "proj+flip"),
    "clip-b16": ("clip", "openai/clip-vit-base-patch16", "proj"),
    "dinov2-small": ("dino", "facebook/dinov2-small", "cls"),
    "dinov2-small-gem": ("dino", "facebook/dinov2-small", "cls+gem"),
    "dinov2-base": ("dino", "facebook/dinov2-base", "cls"),
    "dinov2-base-gem": ("dino", "facebook/dinov2-base", "cls+gem"),
    # V5.16: bộ xử lý ảnh chỉ lấy Ô VUÔNG GIỮA (cạnh ngắn 224 rồi cắt giữa) -> ảnh ngang mất
    # hai bên. "3crop": trung bình 3 ô vuông trái/giữa/phải (trên/giữa/dưới nếu ảnh dọc);
    # "pad": thêm viền thành hình vuông để thấy toàn bộ ảnh.
    "clip-b32-3crop": ("clip", "openai/clip-vit-base-patch32", "proj+3crop"),
    "clip-b32-pad": ("clip", "openai/clip-vit-base-patch32", "proj+pad"),
    "dinov2-small-3crop": ("dino", "facebook/dinov2-small", "cls+3crop"),
    "dinov2-small-pad": ("dino", "facebook/dinov2-small", "cls+pad"),
}

COMBOS = ["clip-b32+dinov2-small", "clip-b32+dinov2-small-gem",
          "clip-b32-3crop+dinov2-small-3crop", "clip-b32-pad+dinov2-small-pad"]


def three_crops(img):
    w, h = img.size
    s = min(w, h)
    offs = [0, (max(w, h) - s) // 2, max(w, h) - s]
    return [img.crop((o, 0, o + s, s)) if w >= h else img.crop((0, o, s, o + s)) for o in offs]


def pad_square(img):
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (124, 116, 104))  # màu trung bình ảnh, tránh viền đen
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


class Embedder:
    def __init__(self, family, model_id):
        import torch
        self.torch = torch
        self.family = family
        if family == "clip":
            from transformers import CLIPModel, CLIPProcessor
            self.proc = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id).eval()
        else:
            from transformers import AutoImageProcessor, AutoModel
            self.proc = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id).eval()

    def __call__(self, images, mode):
        if mode.endswith("+3crop"):
            base = mode[: -len("+3crop")]
            f = self([c for im in images for c in three_crops(im)], base).reshape(len(images), 3, -1).mean(1)
            return (f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float32)
        if mode.endswith("+pad"):
            return self([pad_square(im) for im in images], mode[: -len("+pad")])
        torch = self.torch
        with torch.inference_mode():
            if self.family == "clip":
                x = self.proc(images=images, return_tensors="pt")["pixel_values"]
                f = self.model.get_image_features(pixel_values=x)
                f = getattr(f, "pooler_output", f)
                if "flip" in mode:
                    g = self.model.get_image_features(pixel_values=torch.flip(x, dims=[3]))
                    f = f + getattr(g, "pooler_output", g)
            else:
                x = self.proc(images=images, return_tensors="pt")["pixel_values"]
                h = self.model(pixel_values=x).last_hidden_state
                cls = h[:, 0]
                if mode == "cls+gem":
                    p = h[:, 1:].clamp(min=1e-6).pow(3).mean(dim=1).pow(1 / 3)
                    cls = torch.cat([torch.nn.functional.normalize(cls, dim=-1),
                                     torch.nn.functional.normalize(p, dim=-1)], dim=-1)
                f = cls
            f = torch.nn.functional.normalize(f, dim=-1)
        return f.cpu().numpy().astype(np.float32)


def load_image(p):
    with Image.open(p) as im:
        img = im.convert("RGB")
    img.thumbnail((768, 768), Image.Resampling.LANCZOS)  # giống ai_engine.clip_image_embedding
    return img


def embed_set(name, split, paths, emb, mode, batch=16):
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{name}_{split}.npz"
    key = "|".join(str(p) for p in paths)
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if str(d["key"]) == key:
            return d["E"], float(d["sec_per_img"])
    out, t0 = [], time.perf_counter()
    for i in range(0, len(paths), batch):
        out.append(emb([load_image(p) for p in paths[i:i + batch]], mode))
    E = np.concatenate(out) if out else np.zeros((0, 1), np.float32)
    sec = (time.perf_counter() - t0) / max(1, len(paths))
    np.savez_compressed(cache, E=E, key=np.asarray(key), sec_per_img=np.asarray(sec))
    return E, sec


def single_image_latency(emb, mode, paths, n=8):
    """Thời gian 1 ảnh/lần như web (gồm cả đọc + thu nhỏ ảnh)."""
    emb([load_image(paths[0])], mode)  # làm nóng
    t0 = time.perf_counter()
    for p in paths[:n]:
        emb([load_image(p)], mode)
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser(description="So sánh backbone truy hồi ảnh trên Validation.")
    ap.add_argument("--only", default="", help="Danh sách tên, cách nhau dấu phẩy")
    args = ap.parse_args()
    names = [n for n in (args.only.split(",") if args.only else [*BACKBONES, *COMBOS]) if n]

    import ai_engine
    L = ai_engine.LANDMARKS
    C = len(L)
    ref = rc.split_rows("reference", L)
    val = rc.split_rows("validation", L)
    unk = unknown_files(rc.UNKNOWN_VAL)
    ref_y = np.array([y for y, _ in ref])
    val_y = np.array([y for y, _ in val])
    print(f"Reference {len(ref)} · Validation {len(val)} đã biết + {len(unk)} ảnh lạ (Test KHÔNG dùng)\n")

    results = {}
    loaded = {}
    embs = {}
    for name in names:
        if "+" in name:  # tổ hợp: ghép vector (đã chuẩn hoá) của các backbone đã chạy
            parts = name.split("+")
            Er, Ev, Eu = (np.concatenate([embs[p][i] for p in parts], 1) / np.sqrt(len(parts))
                          for i in range(3))
            lat = sum(results[p]["sec_per_image"] for p in parts)
            family, model_id, mode = "ensemble", name, "concat"
        else:
            family, model_id, mode = BACKBONES[name]
            if (family, model_id) not in loaded:
                loaded.clear()
                print(f"[{name}] nạp {model_id} ...")
                loaded[(family, model_id)] = Embedder(family, model_id)
            emb = loaded[(family, model_id)]
            Er, _ = embed_set(name, "reference", [p for _, p in ref], emb, mode)
            Ev, _ = embed_set(name, "validation", [p for _, p in val], emb, mode)
            Eu, _ = embed_set(name, "unknown_validation", unk, emb, mode)
            lat = single_image_latency(emb, mode, [p for _, p in val])
            embs[name] = (Er, Ev, Eu)

        Rk, _, _ = retrieval_matrix(Ev @ Er.T, ref_y, C)
        Ru, _, _ = retrieval_matrix(Eu @ Er.T, ref_y, C)
        Zk, Zu = np.zeros((len(val), C)), np.zeros((len(unk), C))
        best, _ = sweep(Rk, Zk, val_y, Ru, Zu, weights=(0.0,))
        th = {"fusion_weight": 0.0, "require_agreement": False,
              "accept_score": best["accept_score"], "accept_margin": best["accept_margin"]}
        dk, du = decide_batch(Rk, Zk, th), decide_batch(Ru, Zu, th)
        closed = float((dk["order"][:, 0] == val_y).mean())
        top5 = float(np.mean([y in o[:5] for y, o in zip(val_y, dk["order"])]))
        results[name] = {
            "model": model_id, "mode": mode, "dim": int(Er.shape[1]),
            "closed_top1": closed, "top5": top5,
            "known_acc": best["known_acc"], "unknown_reject": best["unknown_reject"],
            "balanced": best["balanced"], "T": best["accept_score"], "M": best["accept_margin"],
            "auroc_score": auroc(dk["score"], du["score"]), "auroc_margin": auroc(dk["margin"], du["margin"]),
            "sec_per_image": lat,
        }
        r = results[name]
        print(f"[{name}] closed {r['closed_top1']:.3f} · top5 {r['top5']:.3f} · known {r['known_acc']:.3f} · "
              f"từ chối lạ {r['unknown_reject']:.3f} · cân bằng {r['balanced']:.3f} · "
              f"AUROC {r['auroc_score']:.3f}/{r['auroc_margin']:.3f} · {r['sec_per_image']*1000:.0f} ms/ảnh")

    print("\n" + "=" * 100)
    print(f"{'backbone':<18}{'closed':>8}{'top5':>7}{'known':>8}{'từ chối':>9}{'cân bằng':>10}"
          f"{'AUROC s':>9}{'AUROC m':>9}{'ms/ảnh':>8}")
    for n, r in results.items():
        print(f"{n:<18}{r['closed_top1']:>8.3f}{r['top5']:>7.3f}{r['known_acc']:>8.3f}{r['unknown_reject']:>9.3f}"
              f"{r['balanced']:>10.3f}{r['auroc_score']:>9.3f}{r['auroc_margin']:>9.3f}{r['sec_per_image']*1000:>8.0f}")
    out = ROOT / "artifacts" / "backbone_comparison.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    old.update(results)
    out.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()
