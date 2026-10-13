"""
infer.py — chạy thử baseline BLIP đã fine-tune với 1 ảnh + 1 câu hỏi.

    .venv_gpu\\Scripts\\python.exe vqa_model\\scripts\\infer.py ^
        --image vqa_dataset\\data\\images\\dinhdoclap\\0019_commcat_4718df4de2.jpg ^
        --question "Dinh thuộc quận mấy vậy?"

Câu trả lời KHÔNG có dấu: tokenizer của BLIP (BERT tiếng Anh, chữ thường) bỏ dấu tiếng Việt.
"""

import argparse

import blip_utils as B  # đặt HF_HOME + UTF-8 trước khi nạp transformers
from PIL import Image

from eval_common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(ROOT / "vqa_model" / "checkpoints" / "best_model"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", required=True)
    args = ap.parse_args()

    model, processor = B.load(args.model_dir)
    model.eval()
    image = Image.open(args.image).convert("RGB")
    answer = B.generate_answers(model, processor, [image], [args.question])[0]
    print(f"Câu hỏi : {args.question}")
    print(f"Trả lời : {answer}")


if __name__ == "__main__":
    main()
