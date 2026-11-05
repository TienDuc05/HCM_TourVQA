import argparse

import blip_utils as B
from PIL import Image

from eval_common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(ROOT / "baseline_blip" / "checkpoints" / "best_model"))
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

