"""
blip_utils.py — nạp / đóng băng / sinh câu trả lời cho baseline BLIP, dùng chung cho
train_blip_vqa.py, evaluate.py và infer.py.

Chạy bằng môi trường GPU riêng `.venv_gpu` (torch bản CUDA). Python hệ thống giữ torch
bản CPU cho web: nếu web thấy CUDA, open_world_engine.py sẽ chuyển sang Qwen3-VL — thay
đổi hành vi của hệ thống chính, nên hai môi trường được tách riêng.
"""

import os
import sys

from eval_common import ROOT

for _stream in (sys.stdout, sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("HF_HOME", str(ROOT / ".hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from transformers import BlipForQuestionAnswering, BlipProcessor  # noqa: E402

from eval_common import landmark_mentions  # noqa: E402,F401  (tiện cho evaluate.py)
from dataset import MAX_ANSWER_TOKENS, MAX_QUESTION_TOKENS  # noqa: E402

MODEL_NAME = "Salesforce/blip-vqa-base"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(model_dir=MODEL_NAME, dev=None):
    dev = dev or device()
    processor = BlipProcessor.from_pretrained(model_dir)
    model = BlipForQuestionAnswering.from_pretrained(model_dir, dtype=torch.float32)
    if dev.type == "cuda":
        # bộ mã hoá ảnh bị đóng băng -> giữ bf16 cho nhẹ (tính bằng autocast bf16)
        model.vision_model.to(torch.bfloat16)
    return model.to(dev), processor


def freeze_for_baseline(model):
    """Đóng băng TOÀN BỘ bộ mã hoá ảnh (ViT-B/16) và lớp embedding từ; huấn luyện phần
    hợp nhất ảnh-câu hỏi (text encoder có cross-attention) và bộ sinh câu trả lời.
    Lý do: GPU 4 GB — để 3 lớp ViT cuối huấn luyện được (thiết kế cũ freeze_ratio=0.8)
    cần 3,96 GiB, tràn sang RAM, chậm 3,5 lần (3,5 so với 12,3 mẫu/giây)."""
    for p in model.vision_model.parameters():
        p.requires_grad = False
    for emb in (model.text_encoder.embeddings, model.text_decoder.bert.embeddings):
        for p in emb.parameters():
            p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    return trainable


def save(model, processor, path):
    """Lưu checkpoint đầy đủ ở fp32 (bộ mã hoá ảnh tạm đưa về fp32)."""
    vdtype = next(model.vision_model.parameters()).dtype
    model.vision_model.float()
    model.save_pretrained(path)
    processor.save_pretrained(path)
    model.vision_model.to(vdtype)


@torch.no_grad()
def generate_answers(model, processor, images, questions, max_new_tokens=MAX_ANSWER_TOKENS, num_beams=1):
    """Sinh câu trả lời cho một lô (ảnh, câu hỏi). Giống BlipForQuestionAnswering.generate
    nhưng bộ sinh câu chỉ nhìn các token THẬT của câu hỏi (bản gốc cho cross-attention
    nhìn cả phần đệm khi chạy theo lô — lệch với lúc huấn luyện)."""
    dev = next(model.parameters()).device
    tok = processor.tokenizer
    vdtype = next(model.vision_model.parameters()).dtype
    px = processor.image_processor(images=list(images), return_tensors="pt")["pixel_values"].to(dev, vdtype)
    q = tok(list(questions), padding=True, truncation=True, max_length=MAX_QUESTION_TOKENS,
            return_tensors="pt").to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        image_embeds = model.vision_model(pixel_values=px)[0]
        image_mask = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=dev)
        q_embeds = model.text_encoder(input_ids=q.input_ids, attention_mask=q.attention_mask,
                                      encoder_hidden_states=image_embeds,
                                      encoder_attention_mask=image_mask, return_dict=False)[0]
        bos = torch.full((q_embeds.shape[0], 1), model.decoder_start_token_id, device=dev, dtype=torch.long)
        out = model.text_decoder.generate(
            input_ids=bos,
            eos_token_id=model.config.text_config.sep_token_id,
            pad_token_id=model.config.text_config.pad_token_id,
            encoder_hidden_states=q_embeds,
            encoder_attention_mask=q.attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
        )
    # bỏ token [DEC] đầu câu (không có trong từ điển của tokenizer)
    return [s.strip() for s in tok.batch_decode(out[:, 1:], skip_special_tokens=True)]


def predict_pairs(model, processor, cache, pairs, batch_size=32, num_beams=1, log=None):
    """Chạy generate_answers cho danh sách cặp {image, question}; trả về list câu trả lời."""
    model.eval()
    preds = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        preds += generate_answers(model, processor, [cache.get(p["image"]) for p in chunk],
                                  [p["question"] for p in chunk], num_beams=num_beams)
        if log and (i // batch_size) % 10 == 9:
            log(f"    {min(i + batch_size, len(pairs))}/{len(pairs)}")
    return preds
