"""
train_blip_vqa.py — fine-tune baseline BLIP (Salesforce/blip-vqa-base) end-to-end:
ảnh + câu hỏi -> câu trả lời, trên ảnh Reference của 50 địa danh và kho Q&A.

Chọn checkpoint theo độ chính xác trên DEV (ảnh Validation × 212 câu diễn đạt lại,
xem eval_common.py), KHÔNG nhìn tập Test. Đo Test bằng evaluate.py.

Chạy (môi trường GPU riêng, xem vqa_model/README.md):
    .venv_gpu\\Scripts\\python.exe vqa_model\\scripts\\train_blip_vqa.py

Siêu tham số cố định từ trước (không dò): 10 epoch, lô 8, Adafactor lr 5e-5 (giá trị mặc
định của bản cũ), khởi động 10% rồi giảm tuyến tính, sinh câu tham lam (greedy).
Adafactor thay AdamW vì AdamW cần 6,2 GiB trên GPU 4 GB.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import blip_utils as B  # đặt HF_HOME + UTF-8 trước khi nạp transformers
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from transformers.optimization import Adafactor

from dataset import ImageCache, TrainSet, make_collate
from eval_common import DEV_QUESTIONS, ROOT, Grader, build_pairs, image_split, load_kb, summarize


def evaluate_dev(model, processor, cache, pairs, grader, batch_size):
    preds = B.predict_pairs(model, processor, cache, pairs, batch_size=batch_size)
    rows = [{**p, "prediction": pred, **grader.grade(pred, p["gold_qa_ids"])} for p, pred in zip(pairs, preds)]
    return rows, summarize(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default=str(ROOT / "vqa_model" / "checkpoints"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--max_steps", type=int, default=0, help="chỉ để chạy thử (0 = chạy đủ)")
    ap.add_argument("--resume", action="store_true",
                    help="chạy tiếp từ output_dir/last_model (lưu sau mỗi epoch) nếu có")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = B.device()
    if dev.type != "cuda":
        print("CẢNH BÁO: không thấy GPU — huấn luyện trên CPU sẽ mất nhiều giờ. "
              "Dùng .venv_gpu (torch bản CUDA), xem vqa_model/README.md.")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kb = load_kb()
    classes = image_split()
    grader = Grader(kb)
    dev_pairs = build_pairs("validation", DEV_QUESTIONS)
    if args.max_steps:
        dev_pairs = dev_pairs[:64]

    print("Nạp ảnh Reference + Validation vào RAM...")
    cache = ImageCache()
    cache.preload([img for c in classes.values() for img in c.get("reference", []) + c.get("validation", [])])

    last_dir = out_dir / "last_model"
    state_path = last_dir / "train_state.pt"
    resume = None
    if args.resume and state_path.exists():
        resume = torch.load(state_path, map_location="cpu", weights_only=False)
        print(f"Chạy tiếp từ sau epoch {resume['epoch']} ({last_dir})")
    elif args.resume:
        print("Không có last_model/train_state.pt — chạy từ đầu.")
    model, processor = B.load(str(last_dir) if resume else B.MODEL_NAME, dev)
    trainable = B.freeze_for_baseline(model)
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Tham số huấn luyện: {n_train/1e6:.1f}M / {n_all/1e6:.1f}M")

    train_ds = TrainSet(kb, classes, cache, seed=args.seed)
    collate = make_collate(processor, model.decoder_start_token_id)
    steps_per_epoch = (len(train_ds) + args.batch_size - 1) // args.batch_size
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    opt = Adafactor(trainable, lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    print(f"Mẫu/epoch: {len(train_ds)} | bước/epoch: {steps_per_epoch} | tổng bước: {total_steps} | "
          f"dev: {len(dev_pairs)} cặp (ảnh Validation × câu diễn đạt lại)")

    log = {"args": vars(args), "model": B.MODEL_NAME, "trainable_params": n_train, "total_params": n_all,
           "train_samples_per_epoch": len(train_ds), "dev_pairs": len(dev_pairs),
           "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "epochs": []}
    best, step, done_epochs, prev_minutes = -1.0, 0, 0, 0.0
    if resume:
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        best, step, done_epochs = resume["best"], resume["step"], resume["epoch"]
        log, prev_minutes = resume["log"], resume["log"].get("total_minutes", 0.0)
        log.setdefault("resumed_after_epochs", []).append(done_epochs)
        random.setstate(resume["rng"]["python"])
        np.random.set_state(resume["rng"]["numpy"])
        torch.set_rng_state(resume["rng"]["torch"])
        if dev.type == "cuda" and resume["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(resume["rng"]["cuda"])
    t_start = time.time()
    for epoch in range(done_epochs + 1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                            num_workers=0, generator=torch.Generator().manual_seed(args.seed + epoch))
        model.train()
        t0, losses = time.time(), []
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            batch["pixel_values"] = batch["pixel_values"].to(next(model.vision_model.parameters()).dtype)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(**batch).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                print(f"  epoch {epoch} bước {step}/{total_steps} loss {np.mean(losses[-100:]):.4f} "
                      f"({(time.time() - t0) / len(losses):.2f} s/bước)")
            if args.max_steps and step >= args.max_steps:
                break
        train_loss = float(np.mean(losses))
        train_sec = time.time() - t0

        t0 = time.time()
        rows, dev_sum = evaluate_dev(model, processor, cache, dev_pairs, grader, args.eval_batch_size)
        entry = {"epoch": epoch, "train_loss": round(train_loss, 4), "train_seconds": round(train_sec, 1),
                 "dev": dev_sum, "dev_seconds": round(time.time() - t0, 1)}
        if dev.type == "cuda":
            entry["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print(f"[epoch {epoch}/{args.epochs}] loss {train_loss:.4f} | dev đúng (gần nhất) "
              f"{dev_sum['nearest_correct']:.4f} · chứa nguyên văn {dev_sum['contains_gold']:.4f} · "
              f"F1 {dev_sum['token_f1']:.4f} | {train_sec:.0f}s + {entry['dev_seconds']:.0f}s")
        if dev_sum["nearest_correct"] > best:
            best = dev_sum["nearest_correct"]
            entry["saved"] = True
            B.save(model, processor, out_dir / "best_model")
            (out_dir / "dev_predictions_best.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  -> lưu checkpoint tốt nhất (dev {best:.4f}) vào {out_dir / 'best_model'}")
        log["epochs"].append(entry)
        log["best_epoch"] = max(log["epochs"], key=lambda e: e["dev"]["nearest_correct"])["epoch"]
        log["total_minutes"] = round(prev_minutes + (time.time() - t_start) / 60, 1)
        (out_dir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.max_steps and step >= args.max_steps:
            break
        if epoch < args.epochs:
            # Điểm chạy tiếp (--resume): máy ngủ / tác vụ bị dừng thì chỉ mất tối đa một epoch.
            B.save(model, processor, last_dir)
            torch.save({"epoch": epoch, "step": step, "best": best, "log": log,
                        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                "torch": torch.get_rng_state(),
                                "cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}},
                       state_path)

    if last_dir.exists() and not args.max_steps:
        shutil.rmtree(last_dir)  # chỉ cần khi đang huấn luyện; best_model là checkpoint dùng để đo
    print(f"\nXong sau {log['total_minutes']} phút. Epoch tốt nhất trên dev: {log['best_epoch']} "
          f"(đúng {best:.4f}). Đo Test: python vqa_model/scripts/evaluate.py")


if __name__ == "__main__":
    main()
