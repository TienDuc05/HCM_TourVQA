"""
dataset.py — dữ liệu huấn luyện baseline BLIP (V5.17).

Mỗi epoch: MỖI ảnh Reference ghép với MỌI câu Q&A của địa danh đó; câu hỏi được chọn
ngẫu nhiên trong (câu gốc + các cách hỏi khác ở qa_alt_questions.json), đáp án là đáp
án trong kho. ~586 ảnh × ~6 câu ≈ 3.550 mẫu/epoch. Ảnh được tăng cường (cắt ngẫu nhiên,
đổi màu nhẹ); KHÔNG lật ngang (chữ trên biển hiệu, công trình bất đối xứng — lật ảnh
cũng làm nhận diện kém đi ở V5.10).

Bản cũ (đến V5.16, chưa từng chạy) có 3 lỗi khiến kết quả không dùng được:
  - mỗi câu Q&A chỉ gắn MỘT tên ảnh `image_file` (vd "dinhdoclap.jpg") không tồn tại
    trong dataset hiện tại (ảnh nằm trong images/<id>/);
  - đáp án bị cắt ở 16 token, trong khi trung vị là 19 token, dài nhất 70;
  - nhãn không che phần đệm (-100) và token đầu là [CLS] thay vì [DEC] — lúc sinh câu
    BLIP bắt đầu bằng [DEC], nên huấn luyện và suy luận lệch nhau.
"""

import random
from collections import defaultdict

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from eval_common import ROOT

IMAGE_SIZE = 384   # kích thước ảnh của Salesforce/blip-vqa-base
CACHE_SIDE = 576   # ảnh được thu nhỏ MỘT lần khi nạp (đủ để cắt ngẫu nhiên ra 384)
MAX_QUESTION_TOKENS = 32
MAX_ANSWER_TOKENS = 72


class ImageCache:
    """Giữ ảnh đã thu nhỏ trong RAM — ảnh gốc Commons tới 4000 px, giải mã mỗi bước sẽ
    chậm hơn cả GPU. draft() cho JPEG giải mã thẳng ở độ phân giải thấp."""

    def __init__(self, side=CACHE_SIDE):
        self.side = side
        self._cache = {}

    def get(self, rel_path):
        img = self._cache.get(rel_path)
        if img is None:
            with Image.open(ROOT / rel_path) as im:
                im.draft("RGB", (self.side, self.side))
                img = im.convert("RGB")
            img.thumbnail((self.side, self.side), Image.BICUBIC)
            self._cache[rel_path] = img
        return img

    def preload(self, paths, log=print):
        paths = sorted(set(paths))
        for i, p in enumerate(paths, 1):
            self.get(p)
            if i % 200 == 0 or i == len(paths):
                log(f"  nạp ảnh {i}/{len(paths)}")


class TrainSet(Dataset):
    def __init__(self, kb, classes, cache, seed=42, augment=True):
        self.by_lid = defaultdict(list)
        for qa in kb.values():
            self.by_lid[qa["landmark_id"]].append(qa)
        self.images = [(lid, img) for lid, c in classes.items() for img in c.get("reference", [])]
        self.cache = cache
        self.seed = seed
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3),
                                         interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]) if augment else None
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = random.Random(self.seed * 1000 + epoch)
        self.samples = [(img, rng.choice(qa["variants"]), qa["answer"])
                        for lid, img in self.images for qa in self.by_lid[lid]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, question, answer = self.samples[idx]
        image = self.cache.get(img_path)
        if self.augment is not None:
            image = self.augment(image)
        return image, question, answer


def make_collate(processor, bos_token_id):
    tok = processor.tokenizer

    def collate(batch):
        images, questions, answers = zip(*batch)
        pixel_values = processor.image_processor(images=list(images), return_tensors="pt")["pixel_values"]
        q = tok(list(questions), padding=True, truncation=True, max_length=MAX_QUESTION_TOKENS, return_tensors="pt")
        a = tok(list(answers), padding=True, truncation=True, max_length=MAX_ANSWER_TOKENS, return_tensors="pt")
        decoder_input_ids = a.input_ids.clone()
        decoder_input_ids[:, 0] = bos_token_id          # [CLS] -> [DEC], giống lúc sinh câu
        labels = decoder_input_ids.masked_fill(a.attention_mask == 0, -100)
        return {
            "pixel_values": pixel_values,
            "input_ids": q.input_ids,
            "attention_mask": q.attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": a.attention_mask,
            "labels": labels,
        }

    return collate
