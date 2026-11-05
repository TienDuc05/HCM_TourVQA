import io as _io
import io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    if isinstance(_stream, _io.TextIOWrapper):
        try:
            if isinstance(_stream, io.TextIOWrapper):
                _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import importlib
import json
import os
import time
from typing import Any, cast

Landmark = dict[str, Any]
QAItem = dict[str, Any]

METADATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "metadata", "landmarks.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "metadata", "vqa_dataset.json")

MODEL = "claude-sonnet-4-6"
QA_PER_CATEGORY = 2

SYSTEM_PROMPT = """\
Bạn là trợ lý tạo dữ liệu huấn luyện cho bài toán Visual Question Answering (VQA)
tiếng Việt trong lĩnh vực du lịch tại TP. Hồ Chí Minh. Với thông tin về MỘT địa
danh được cung cấp,
hãy sinh các cặp câu hỏi - câu trả lời NGẮN GỌN, tự nhiên, như một du khách
đang hỏi về bức ảnh của địa danh đó.

Sinh đúng 3 nhóm câu hỏi, mỗi nhóm đúng {n} câu:
1. "nhan_dien": hỏi về việc nhận diện địa danh/công trình trong ảnh.
2. "mo_ta": hỏi về đặc điểm trực quan có thể thấy trong ảnh (kiến trúc, màu sắc, quang cảnh...).
3. "kien_thuc_nen": hỏi về thông tin nền liên quan (lịch sử, ý nghĩa, thời điểm xây dựng...).

Câu trả lời phải ngắn gọn (1 câu, tối đa ~20 từ), chính xác theo thông tin được cung cấp,
KHÔNG bịa thêm chi tiết không có trong metadata.

CHỈ trả về JSON hợp lệ theo đúng format sau, không thêm bất kỳ văn bản nào khác:
{{
  "qa_pairs": [
    {{"category": "nhan_dien", "question": "...", "answer": "..."}},
    ...
  ]
}}
""".format(n=QA_PER_CATEGORY)


def make_client() -> Any:
    try:
        anthropic: Any = importlib.import_module("anthropic")
    except ModuleNotFoundError:
        raise SystemExit("Chưa cài thư viện anthropic. Chạy: pip install anthropic") from None
    return anthropic.Anthropic()


def build_user_prompt(landmark: Landmark) -> str:
    return (
        f"Địa danh: {landmark['landmark']}\n"
        f"Khu vực: {landmark['district']}, TP. Hồ Chí Minh\n"
        f"Nhóm loại hình: {landmark['category_group']}\n"
        f"Loại công trình: {landmark['type']}\n"
        f"Mô tả: {landmark['description']}\n"
    )


def generate_for_landmark(client: Any, landmark: Landmark) -> list[QAItem]:
    user_prompt = build_user_prompt(landmark)
    resp: Any = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw_text = "".join(block.text for block in resp.content if block.type == "text")
    raw_text = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed: Any = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, dict):
        print(f"    [!] Không parse được JSON cho '{landmark['landmark']}', bỏ qua.")
        return []
    qa_pairs: list[Any] = cast(dict[str, Any], parsed).get("qa_pairs") or []

    enriched: list[QAItem] = []
    for raw_qa in qa_pairs:
        if not isinstance(raw_qa, dict):
            continue
        qa = cast(dict[str, Any], raw_qa)
        enriched.append({
            "id": f"{landmark['id']}_{qa.get('category', 'unk')}_{len(enriched)+1}",
            "landmark": landmark["landmark"],
            "image_file": landmark["image_file"],
            "category": qa.get("category"),
            "question": qa.get("question"),
            "answer": qa.get("answer"),
        })
    return enriched


def main():
    if not os.path.exists(METADATA_PATH):
        raise SystemExit(f"Không tìm thấy {METADATA_PATH}. Hãy chạy collect_metadata.py trước.")

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        landmarks: list[Landmark] = json.load(f)

    client = make_client()
    all_qa: list[QAItem] = []

    for landmark in landmarks:
        if not landmark.get("image_file"):
            print(f"[!] Bỏ qua '{landmark['landmark']}' vì không có ảnh.")
            continue
        print(f"[+] Sinh Q&A cho: {landmark['landmark']}")
        qa_pairs = generate_for_landmark(client, landmark)
        all_qa.extend(qa_pairs)
        time.sleep(0.3)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_qa, f, ensure_ascii=False, indent=2)

    print(f"\nHoàn tất. Đã sinh {len(all_qa)} cặp Q&A, lưu tại {OUT_PATH}")


if __name__ == "__main__":
    if os.environ.get("HCM_ALLOW_DATA_REWRITE") != "1":
        print("[DỪNG] Script này ghi đè vqa_dataset.json (kho Q&A hiện hành, đã sửa tay sau khi\n"
              "script được viết). Sao lưu trước, rồi đặt HCM_ALLOW_DATA_REWRITE=1 nếu thật sự muốn chạy.")
        raise SystemExit(2)
    main()

