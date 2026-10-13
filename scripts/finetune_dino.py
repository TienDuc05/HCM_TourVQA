"""
finetune_dino.py — V5.19: fine-tune DINOv2-small (phần DINO của vector truy hồi) trên GPU.

Vì sao: lỗi lớn nhất còn lại là ẢNH ĐÃ BIẾT BỊ TỪ CHỐI OAN, tập trung ở các chùa/hội quán giống
nhau — top-1 đúng nhưng margin (lớp 1 – lớp 2) nhỏ (README, V5.18). Mọi thử nghiệm trước đều
dùng đặc trưng ĐÓNG BĂNG (đổi backbone, TTA, logistic regression). Ở đây học lại 4 khối cuối của
DINOv2-small để kéo các địa danh giống nhau ra xa nhau.

Thiết kế CỐ ĐỊNH TỪ TRƯỚC (không dò, không chọn epoch theo Validation):
  - Dữ liệu huấn luyện: ĐÚNG các ảnh trong image index — ảnh Reference (50 lớp) + ảnh lớp nền
    (lớp thứ 51). Không dùng ảnh Validation/Test hay ảnh lạ.
  - Mở 4/12 khối cuối + layernorm cuối; CosFace (s = 20, m = 0,2) trên 51 lớp; lấy mẫu cân bằng
    (lớp nền nặng bằng 3 lớp địa danh); cắt ngẫu nhiên 40–100% + đổi màu nhẹ, không lật;
    AdamW lr 1e-5 (backbone) / 1e-3 (đầu phân loại), 15 epoch × 1.200 mẫu, lô 32.
  - Đánh giá MÔ HÌNH CUỐI: vector truy hồi = [CLIP B/32 (giữ nguyên) ⊕ DINOv2 mới] / √2, đúng như
    ai_engine.retrieval_embedding; dò ngưỡng bằng recognition_core.sweep (cả trọng số zero-shot và
    lớp nền) trên Validation, so với DINOv2 gốc qua CÙNG quy trình.
  - Quy tắc đổi: cân bằng Validation hơn >= 0,02 VÀ AUROC margin không kém. Khi đó mới dựng lại
    index + hiệu chỉnh + đo Test (prepare_experiment) với RETRIEVAL_DINO_MODEL = thư mục mô hình.

    .venv_gpu\\Scripts\\python.exe scripts\\finetune_dino.py

Kết quả: artifacts/dinov2_ft/ (mô hình), artifacts/dino_finetune.json (so sánh Validation).

V5.26 — bản v2, so với mô hình ĐANG DÙNG (v1) dưới mục tiêu hiện hành (FPR Validation <= 0,10):

    python scripts/finetune_dino.py --unfreeze 8 --epochs 25 --baseline artifacts/dinov2_ft \
        --max-fpr 0.10 --out artifacts/dinov2_ft_v2

  Quy tắc đổi (đặt trước): nhận đúng Validation tại FPR <= 0,10 hơn mốc >= 0,02. Phần CLIP của
  Validation được tính lại tại chỗ (bộ ảnh lạ Validation đã tăng 95 -> 170 ở V5.22).
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402

from recognition_core import (auroc, decide_batch, retrieval_matrix, sweep, unknown_files,  # noqa: E402
                              wilson_ci)

BASE = "facebook/dinov2-small"
CFG = dict(unfreeze_blocks=4, scale=20.0, margin=0.2, bg_weight=3.0, lr_backbone=1e-5, lr_head=1e-3,
           epochs=15, samples_per_epoch=1200, batch=32, crop_scale=(0.4, 1.0), seed=0)
ADOPT_MIN_GAIN = 0.02


def landmarks():
    return json.loads((ROOT / "vqa_dataset/data/metadata/landmarks.json").read_text(encoding="utf-8"))


def load_thumb(rel, side=768):
    """Giống ai_engine.retrieval_embedding: thu nhỏ về 768 px rồi để processor cắt 224."""
    with Image.open(ROOT / rel) as im:
        img = im.convert("RGB")
    img.thumbnail((side, side), Image.Resampling.LANCZOS)
    return img


@torch.no_grad()
def dino_embed(model, proc, images, dev, bs=32):
    out = []
    model.eval()
    for i in range(0, len(images), bs):
        x = proc(images=images[i:i + bs], return_tensors="pt")["pixel_values"].to(dev)
        cls = model(pixel_values=x).last_hidden_state[:, 0]
        out.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def resolve(name):
    """Thư mục mô hình trong dự án (vd artifacts/dinov2_ft) hoặc tên trên Hugging Face."""
    local = ROOT / name
    return str(local) if local.is_dir() else name


def evaluate(dino_parts, clip_parts, labels_idx, val_y, Zk, Zu, n, max_fpr=None):
    """Vector truy hồi như ai_engine, rồi luật quyết định + dò ngưỡng như calibrate."""
    E_idx, E_k, E_u = ((np.concatenate([c, d], 1) / np.sqrt(2)) for c, d in zip(clip_parts, dino_parts))
    Rk, _, _ = retrieval_matrix(E_k @ E_idx.T, labels_idx, n + 1)
    Ru, _, _ = retrieval_matrix(E_u @ E_idx.T, labels_idx, n + 1)
    best, _ = sweep(Rk, Zk, val_y, Ru, Zu, max_fpr=max_fpr)
    th = {k: best[k] for k in ("fusion_weight", "accept_score", "accept_margin", "require_agreement",
                                "background_margin")}
    dk, du = decide_batch(Rk, Zk, th), decide_batch(Ru, Zu, th)
    ka = int(((dk["pred"] == val_y) & dk["known"]).sum())
    fp = int(du["known"].sum())
    return {
        "thresholds": th,
        "known_acc": round(ka / len(val_y), 4), "known_acc_ci": [round(v, 3) for v in wilson_ci(ka, len(val_y))],
        "false_reject": round(float((~dk["known"]).mean()), 4),
        "closed_set_top1": round(float((dk["pred"] == val_y).mean()), 4),
        "fpr": round(fp / len(Zu), 4),
        "balanced": round((ka / len(val_y) + 1 - fp / len(Zu)) / 2, 4),
        "auroc_score": round(auroc(dk["score"], du["score"]), 4),
        "auroc_margin": round(auroc(dk["margin"], du["margin"]), 4),
    }


class CosFace(torch.nn.Module):
    def __init__(self, dim, n_cls, s, m):
        super().__init__()
        self.W = torch.nn.Parameter(torch.randn(n_cls, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, f, y):
        cos = F.normalize(f, dim=-1) @ F.normalize(self.W, dim=-1).T
        return self.s * (cos - self.m * F.one_hot(y, cos.shape[1]))


class _Tee:
    """Ghi đồng thời ra màn hình và file log (UTF-8)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno... như màn hình
        return getattr(self.streams[0], name)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune DINOv2-small cho vector truy hồi, so trên Validation.")
    ap.add_argument("--unfreeze", type=int, default=CFG["unfreeze_blocks"], help="số khối cuối được học (mặc định 4)")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"], help="số epoch (mặc định 15)")
    ap.add_argument("--baseline", default=BASE,
                    help="mô hình DINO làm mốc (mặc định DINOv2 gốc như V5.19; v2: artifacts/dinov2_ft)")
    ap.add_argument("--max-fpr", type=float, default=None,
                    help="tối đa nhận đúng với FPR Validation <= giá trị này (bỏ trống = điểm cân bằng như V5.19)")
    ap.add_argument("--out", default="artifacts/dinov2_ft", help="thư mục lưu mô hình mới")
    ap.add_argument("--overwrite", action="store_true", help="cho ghi đè thư mục --out đã có mô hình")
    # V5.26: lần chạy v2 đầu tiên mất ở epoch 13/25 vì máy ngủ -> lưu checkpoint sau mỗi epoch
    ap.add_argument("--resume", action="store_true",
                    help="tiếp tục từ checkpoint artifacts/_ckpt_<tên out>.pt nếu có (chạy lại đúng lệnh cũ)")
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: không cho máy TỰ ngủ khi đang chạy (không chặn được gập máy)")
    ap.add_argument("--log", default=None, help="ghi thêm mọi thông báo vào file này (UTF-8, nối thêm)")
    args = ap.parse_args()
    if args.log:
        log_file = open(ROOT / args.log, "a", encoding="utf-8")
        sys.stdout, sys.stderr = _Tee(sys.stdout, log_file), _Tee(sys.stderr, log_file)
    if args.keep_awake and sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # tự hết khi tiến trình kết thúc
    CFG.update(unfreeze_blocks=args.unfreeze, epochs=args.epochs)
    out_dir = ROOT / args.out
    report_path = ROOT / ("artifacts/dino_finetune.json" if args.out == "artifacts/dinov2_ft"
                          else f"artifacts/dino_finetune_{out_dir.name}.json")
    # artifacts/dinov2_ft là mô hình web ĐANG DÙNG (V5.20) — không ghi đè nhầm sau 1 giờ huấn luyện
    if (out_dir / "config.json").exists() and not args.overwrite:
        raise SystemExit(f"[DỪNG] {args.out} đã có mô hình. Chọn --out khác hoặc thêm --overwrite.")
    ckpt_path = ROOT / "artifacts" / f"_ckpt_{out_dir.name}.pt"
    ckpt = None
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["cfg"] != CFG or ckpt["baseline"] != args.baseline or ckpt["max_fpr"] != args.max_fpr:
            raise SystemExit(f"[DỪNG] {ckpt_path.name} được tạo với cấu hình khác — xoá nó hoặc dùng --out khác.")
        print(f"Tiếp tục từ {ckpt_path.name}: đã xong {ckpt['epoch']}/{CFG['epochs']} epoch")
    elif ckpt_path.exists():
        raise SystemExit(f"[DỪNG] Có checkpoint {ckpt_path.name} của lần chạy dở — thêm --resume để chạy tiếp "
                         "hoặc xoá file để chạy lại từ đầu.")

    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = landmarks()
    n = len(L)
    cls_of = {x["id"]: i for i, x in enumerate(L)}
    cls_of["__background__"] = n

    # --- dữ liệu: đúng các ảnh của image index (Reference + lớp nền) ---
    meta = json.loads((ROOT / "artifacts/image_index_meta.json").read_text(encoding="utf-8"))
    idx_emb = np.load(ROOT / "artifacts/image_index.npz")["embeddings"].astype(np.float64)
    # V5.28: index có thể chứa cả ảnh Validation -> huấn luyện và so sánh CHỈ trên Reference + lớp nền
    keep_cols = [i for i, m in enumerate(meta) if m.get("split") != "validation" and not m.get("view")]
    meta, idx_emb = [meta[i] for i in keep_cols], idx_emb[keep_cols]
    idx_files = [m["file"] for m in meta]
    idx_y = np.array([cls_of[m["landmark_id"]] for m in meta])
    clip_idx = idx_emb[:, :512] * np.sqrt(2)          # phần CLIP (đã chuẩn hoá) của index hiện tại
    split = json.loads((ROOT / "vqa_dataset/data/metadata/split_manifest.json").read_text(encoding="utf-8"))["classes"]
    val_files = [(cls_of[lid], f) for lid, c in split.items() for f in c["validation"]]
    val_files.sort(key=lambda t: (t[0], t[1]))
    unk_files = [str(p.relative_to(ROOT)).replace("\\", "/") for p in unknown_files(ROOT / "vqa_dataset/data/unknown_validation")]

    # Zero-shot của Validation lấy từ cache đặc trưng của recog_common (cùng thứ tự ảnh). Phần CLIP
    # tính lại tại chỗ bằng ai_engine (V5.26: cache embeddings_* cũ chỉ có 95 ảnh lạ, nay là 170).
    fk = np.load(ROOT / "artifacts/features_validation_known.npz")
    fu = np.load(ROOT / "artifacts/features_validation_unknown.npz")
    val_y = fk["y"].astype(int)
    val_order = [str(x) for x in fk["files"]]
    unk_order = [str(x) for x in fu["files"]]
    assert sorted(val_order) == sorted(f for _, f in val_files) and sorted(unk_order) == sorted(unk_files)
    Zk, Zu = fk["Z"], fu["Z"]
    print(f"Index {len(idx_files)} ảnh (Reference + lớp nền) · Validation {len(val_order)} + {len(unk_order)} ảnh lạ")

    print("Nạp ảnh...")
    imgs = {f: load_thumb(f) for f in idx_files + val_order + unk_order}
    import ai_engine
    clip_k = np.stack([ai_engine.clip_image_embedding(imgs[f]) for f in val_order]).astype(np.float64)
    clip_u = np.stack([ai_engine.clip_image_embedding(imgs[f]) for f in unk_order]).astype(np.float64)

    proc = AutoImageProcessor.from_pretrained(BASE)

    def dino_parts(m):
        return (dino_embed(m, proc, [imgs[f] for f in idx_files], dev),
                dino_embed(m, proc, [imgs[f] for f in val_order], dev),
                dino_embed(m, proc, [imgs[f] for f in unk_order], dev))

    # --- mốc so sánh (DINOv2 gốc ở V5.19, mô hình đang dùng ở V5.26), cùng quy trình ---
    if ckpt is not None:
        base_res = ckpt["base_res"]
    else:
        d0 = dino_parts(AutoModel.from_pretrained(resolve(args.baseline)).to(dev))
        gap = float(np.abs(d0[0] - idx_emb[:, 512:] * np.sqrt(2)).max())
        E_idx0, E_k0 = ((np.concatenate([c, d], 1) / np.sqrt(2)) for c, d in ((clip_idx, d0[0]), (clip_k, d0[1])))
        sims_gap = float(np.abs(E_k0 @ E_idx0.T - fk["SIMS"][:, keep_cols]).max())
        print(f"Kiểm tra mốc {args.baseline} ({dev.type}): lệch phần DINO của index {gap:.4f} · lệch cosine "
              f"Validation so với cache {sims_gap:.4f} (~0 khi mốc là mô hình đã dựng index)")
        base_res = evaluate(d0, (clip_idx, clip_k, clip_u), idx_y, val_y, Zk, Zu, n, args.max_fpr)
    print(f"Mốc         — Validation: cân bằng {base_res['balanced']} · nhận đúng {base_res['known_acc']} · "
          f"FPR {base_res['fpr']} · AUROC margin {base_res['auroc_margin']}")

    # --- fine-tune (luôn khởi đầu từ DINOv2 gốc) ---
    model = AutoModel.from_pretrained(BASE).to(dev)
    for p in model.parameters():
        p.requires_grad = False
    blocks = model.encoder.layer[-CFG["unfreeze_blocks"]:]
    train_mods = list(blocks) + [model.layernorm]
    for m in train_mods:
        for p in m.parameters():
            p.requires_grad = True
    head = CosFace(model.config.hidden_size, n + 1, CFG["scale"], CFG["margin"]).to(dev)
    opt = torch.optim.AdamW([
        {"params": [p for m in train_mods for p in m.parameters()], "lr": CFG["lr_backbone"]},
        {"params": head.parameters(), "lr": CFG["lr_head"]}], weight_decay=0.05)
    steps = CFG["epochs"] * (CFG["samples_per_epoch"] // CFG["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CFG["lr_backbone"], CFG["lr_head"]],
                                                total_steps=steps, pct_start=0.1)
    mean, std = proc.image_mean, proc.image_std
    aug = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=CFG["crop_scale"], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    counts = np.bincount(idx_y, minlength=n + 1)
    w = np.array([(CFG["bg_weight"] if y == n else 1.0) / counts[y] for y in idx_y])
    w = w / w.sum()

    log, start_ep, done_s = [], 1, 0.0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["head"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        random.setstate(ckpt["rng"][0]); np.random.set_state(ckpt["rng"][1]); torch.set_rng_state(ckpt["rng"][2])
        log, start_ep, done_s = ckpt["log"], ckpt["epoch"] + 1, ckpt["train_seconds"]
        del ckpt
    t0 = time.time() - done_s
    for ep in range(start_ep, CFG["epochs"] + 1):
        model.train()
        losses, correct = [], 0
        for _ in range(CFG["samples_per_epoch"] // CFG["batch"]):
            pick = np.random.choice(len(idx_files), CFG["batch"], p=w)
            x = torch.stack([aug(imgs[idx_files[i]]) for i in pick]).to(dev)
            y = torch.as_tensor(idx_y[pick], device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                f = model(pixel_values=x).last_hidden_state[:, 0]
            logits = head(f.float(), y)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += int((logits.argmax(1) == y).sum())
        log.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4),
                    "train_acc": round(correct / CFG["samples_per_epoch"], 4)})
        print(f"  epoch {ep}/{CFG['epochs']} loss {log[-1]['loss']:.4f} train_acc {log[-1]['train_acc']:.3f} "
              f"({time.time() - t0:.0f}s)")
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"epoch": ep, "cfg": CFG, "baseline": args.baseline, "max_fpr": args.max_fpr,
                    "model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "log": log, "base_res": base_res,
                    "train_seconds": time.time() - t0,
                    "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state())}, tmp)
        os.replace(tmp, ckpt_path)  # ghi xong mới thay -> bị ngắt giữa chừng vẫn còn checkpoint cũ

    ft_res = evaluate(dino_parts(model), (clip_idx, clip_k, clip_u), idx_y, val_y, Zk, Zu, n, args.max_fpr)
    print(f"Fine-tune   — Validation: cân bằng {ft_res['balanced']} · nhận đúng {ft_res['known_acc']} · "
          f"FPR {ft_res['fpr']} · AUROC margin {ft_res['auroc_margin']}")

    if args.max_fpr is None:  # V5.19
        adopt = (ft_res["balanced"] >= base_res["balanced"] + ADOPT_MIN_GAIN
                 and ft_res["auroc_margin"] >= base_res["auroc_margin"])
        rule = f"đổi khi cân bằng Validation hơn >= {ADOPT_MIN_GAIN} và AUROC margin không kém"
    else:  # V5.26: mục tiêu hiện hành của người dùng
        adopt = (ft_res["known_acc"] >= base_res["known_acc"] + ADOPT_MIN_GAIN - 1e-9
                 and ft_res["fpr"] <= args.max_fpr + 1e-9)
        rule = f"đổi khi nhận đúng Validation (FPR <= {args.max_fpr}) hơn mốc >= {ADOPT_MIN_GAIN}"
    model.save_pretrained(out_dir)
    proc.save_pretrained(out_dir)
    report_path.write_text(json.dumps({
        "args": vars(args), "config": CFG, "train_log": log, "train_minutes": round((time.time() - t0) / 60, 1),
        "validation": {f"mốc: {args.baseline}": base_res, f"fine-tune: {args.out}": ft_res},
        "rule": rule, "adopt": adopt, "model_dir": args.out,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    ckpt_path.unlink(missing_ok=True)
    print(f"\n{'ĐỔI' if adopt else 'KHÔNG đổi'} theo quy tắc đặt trước. Mô hình: {out_dir} · báo cáo: {report_path}")


if __name__ == "__main__":
    main()
