# VQA Du lịch — Baseline giai đoạn 1 (fine-tune BLIP end-to-end)

> **Vai trò trong đề tài:** mốc so sánh cho hệ thống chính (thư mục gốc, `ai_engine.py`).
> Baseline là MỘT mô hình học thẳng ảnh + câu hỏi → câu trả lời (`Salesforce/blip-vqa-base`
> fine-tune trên kho Q&A tự soạn). Hệ thống chính tách thành nhận diện tập mở (CLIP + DINOv2,
> có từ chối ảnh lạ) + hỏi đáp trên kho (từ vựng + RAG ngữ nghĩa) + tra cứu/VLM dự phòng.
> Đến V5.16 baseline chỉ có code, CHƯA từng chạy; V5.17 (2/10/2026) chạy thật trên GPU của
> máy và đo hai hệ thống trên CÙNG các cặp (ảnh, câu hỏi) — kết quả ở mục "Kết quả".

## Thiết kế thực nghiệm (V5.17)

| | Baseline BLIP | Hệ thống chính |
|---|---|---|
| Ảnh "đã học" | ảnh Reference (586 ảnh, 50 địa danh) | cùng ảnh Reference (image index) |
| Kiến thức | 303 câu Q&A + 598 cách hỏi khác (`qa_alt_questions.json`) | cùng kho + cùng cách hỏi khác (khoá phụ) |
| Chọn mô hình / ngưỡng | dev: ảnh Validation × 212 câu diễn đạt lại (`qa_eval_paraphrase.json`) | ngưỡng nhận diện hiệu chỉnh trên ảnh Validation; luật hỏi đáp sửa theo tập 212 câu |
| Báo cáo | ảnh Test × 100 câu giữ riêng (`qa_eval_heldout_v516.json`) = **214 cặp**, chạy một lần | cùng 214 cặp |

Chia ảnh dùng chung `vqa_dataset/data/metadata/split_manifest.json` của hệ thống chính, nên
không ảnh Test nào được dùng để huấn luyện hay chọn mô hình ở cả hai bên.

**Vì sao bỏ thiết kế cũ** (bản đến V5.16, chưa từng chạy được):
- `split_dataset.py` chia train/test **theo địa danh**: địa danh ở tập test chưa từng được học,
  trong khi câu hỏi là kiến thức riêng của từng nơi ("Chợ Bến Thành xây năm nào?") → độ chính
  xác ≈ 0 do cách chia. Nay dùng chung split ẢNH với hệ thống chính (file cũ giữ lại, không dùng).
- Mỗi câu Q&A chỉ trỏ tới một tên ảnh `image_file` không còn tồn tại; nay mỗi ảnh Reference
  ghép với mọi câu Q&A của địa danh, câu hỏi chọn ngẫu nhiên trong câu gốc + cách hỏi khác.
- Đáp án bị cắt ở 16 token (trung vị 19, dài nhất 70) → nay 72.
- Nhãn không che phần đệm, token đầu là `[CLS]` trong khi lúc sinh câu BLIP bắt đầu bằng `[DEC]`
  → nay che bằng -100 và đổi token đầu thành `[DEC]`. Khi sinh theo lô, bộ sinh câu chỉ nhìn
  token thật của câu hỏi (bản gốc của transformers cho nhìn cả phần đệm).
- Chấm "khớp chính xác" cả câu → nay chấm như mục dưới.

**Huấn luyện** (`scripts/train_blip_vqa.py`, siêu tham số cố định từ trước, không dò): đóng băng
toàn bộ bộ mã hoá ảnh ViT-B/16 và lớp embedding từ, huấn luyện text encoder (hợp nhất ảnh-câu
hỏi) + bộ sinh câu (227,5M/361,2M tham số); Adafactor lr 5e-5, khởi động 10% rồi giảm tuyến
tính, lô 8, 10 epoch × 3.564 mẫu, ảnh tăng cường (cắt ngẫu nhiên 50–100%, đổi màu nhẹ, không
lật), bf16 autocast; giữ checkpoint có độ đúng (đáp án gần nhất) cao nhất trên dev. Lý do đóng
băng toàn bộ ảnh: GPU 4 GB — AdamW cần 6,2 GiB; để 3 lớp ViT cuối huấn luyện được (thiết kế
cũ) cần 3,96 GiB, tràn sang RAM, chậm 3,5 lần (3,5 so với 12,3 mẫu/giây).

**Chấm điểm** (`scripts/eval_common.py`, dùng chung cho cả hai hệ thống; so sánh không dấu vì
tokenizer BERT tiếng Anh của BLIP bỏ dấu tiếng Việt — "Đây là Dinh Độc Lập" thành "đay la dinh
đoc lap"):
- **Đúng — chứa nguyên văn đáp án** (độ đo chung, chặt): câu trả lời chứa nguyên văn đáp án gold.
- **Đúng — đáp án gần nhất** (chỉ cho BLIP, dễ dãi): quy câu sinh ra về đáp án gần nhất trong
  303 đáp án của kho (token-F1); đúng nếu đó là đáp án gold. Không áp dụng cho hệ thống chính vì
  nó trả đáp án trong kho KÈM ngữ cảnh (trung vị 41 từ), làm đáp án "gần nhất" lệch sang câu
  khác trùng phần ngữ cảnh.
- Token-F1, ROUGE-L với đáp án gold (mềm, phạt câu trả lời dài — chỉ để tham khảo).
- Ảnh lạ (`unknown_test/`, 93 ảnh × 3 câu hỏi chung) và 14 câu hỏi thực tế ngoài kho (vé, giờ,
  gửi xe… × ảnh Test đầu tiên của mỗi địa danh): hành vi đúng là KHÔNG trả lời bằng kho.

## Kết quả (V5.17, 2/10/2026)

Huấn luyện: 10 epoch, 60 phút trên RTX 3050 Laptop 4 GB (đỉnh 2,8 GiB). Dev (đáp án gần nhất)
theo epoch: 0,035 · 0,193 · 0,265 · 0,306 · 0,373 · 0,397 · **0,415** · 0,385 · 0,388 · 0,404 →
giữ epoch 7. (Lượt đầu bị ngắt sau epoch 7 vì máy ngủ; chạy lại từ đầu, các epoch trùng khớp
từng chữ số với lượt đầu; từ đó script lưu điểm chạy tiếp `--resume` sau mỗi epoch.)

**Test — 214 cặp (107 ảnh Test × 2 câu hỏi giữ riêng của địa danh), hai hệ thống trên CÙNG cặp:**

| Chỉ số | BLIP gốc | BLIP fine-tune | Hệ thống chính |
|---|---|---|---|
| Đúng — chứa nguyên văn đáp án (chung, chặt) | 0,000 | 0,271 | **0,659** |
| Đúng — đáp án gần nhất (dễ dãi, chỉ BLIP) | 0,000 | 0,467 | – |
| Trả lời SAI (theo tiêu chí chặt) | 1,000 | 0,729 | **0,131** |
| Không trả lời (từ chối ảnh / cần tra ngoài) | 0 | 0 | 0,210 |
| Token-F1 / ROUGE-L với đáp án | 0 / 0 | 0,465 / 0,464 | 0,363 / 0,360 |

- Theo nhóm câu hỏi (chặt) — nhận diện / mô tả / kiến thức nền: BLIP 0,222 / 0,295 / 0,297;
  hệ thống chính 0,514 / 0,718 / 0,750.
- Kiểm định McNemar trên từng cặp: cùng tiêu chí chặt — 94 cặp chỉ hệ thống chính đúng, 11 cặp
  chỉ BLIP đúng, p < 10⁻⁶; so sánh BẢO THỦ (hệ thống chính chấm chặt, BLIP chấm dễ dãi) — 64 so
  với 23, p = 1,3·10⁻⁵. Các cặp không hoàn toàn độc lập (mỗi ảnh 2 câu hỏi), nên p chỉ mang tính
  tham khảo; chênh lệch 39 điểm vẫn lớn hơn nhiều so với sai số.
- Token-F1 của BLIP CAO hơn: hệ thống chính trả đáp án kèm ngữ cảnh (trung vị 41 từ) nên bị
  phạt độ dài; F1 không phản ánh đúng/sai ở đây.
- BLIP gốc trả lời kiểu VQAv2 tiếng Anh ("4", "no", "chinese") → 0.

**Ảnh lạ** (93 ảnh, 21 địa danh ngoài phạm vi × 3 câu hỏi chung = 279 cặp): BLIP trả lời 100%;
với "Đây là địa danh nào?" nó khẳng định là một trong 50 địa danh ở 52% số ảnh (vd ảnh Bệnh viện
Từ Dũ → "đây là Bến Nhà Rồng", "… Chợ Bình Tây", "Bitexco Financial Tower"); 89% câu trả lời
trùng ≥ 50% từ với một đáp án trong kho, tức trả lời như thể đã biết nơi này. Hệ thống chính: trả
lời 6,8%, nhận là địa danh đã biết 7,5% (ảnh còn lại bị từ chối, chuyển sang mô tả VLM + gợi ý).

**Câu hỏi thực tế ngoài kho** (14 câu vé/giờ/gửi xe/quy định × 45 ảnh = 630 cặp): BLIP trả lời
100%, 76% bằng một đáp án trong kho — chắc chắn sai (vd "Có bãi đậu ô tô gần cổng không?" →
"… Phụ nữ Nam Bộ, thành lập ngày 29 tháng 4 năm 1985"). Hệ thống chính trả lời bằng kho 0,6%
(4/630); 402 cặp chuyển đúng sang `practical_info.json`/Wikipedia, 224 cặp ảnh bị từ chối.

**Hạn chế quan sát được của baseline** (đưa vào báo cáo):
1. Không có cơ chế từ chối: ảnh lạ và câu hỏi ngoài kho đều nhận một câu trả lời tự tin.
2. Tokenizer BERT tiếng Anh: câu trả lời mất dấu, và bộ sinh câu lẫn token tiếng Anh vào giữa
   câu ("… gán nhầm cho **hostel**", "**afbay** là Bến Nhà Rồng" thay cho "đây là"). Lớp
   embedding từ (dùng chung với đầu ra) bị đóng băng do giới hạn 4 GB VRAM có thể làm lỗi này
   nặng hơn.
3. Nhận diện địa danh yếu khi chỉ học từ 586 ảnh với bộ mã hoá ảnh đóng băng: trong 35 câu trả
   lời có nêu tên địa danh, chỉ 57% đúng nơi.
4. Thuộc lòng đáp án: khi đúng là chép lại nguyên câu trong kho; không có cách cập nhật kiến
   thức (giá vé, giờ mở cửa) ngoài huấn luyện lại.

Giới hạn của chính phép đo: một lần chạy (seed 42), sinh câu tham lam, siêu tham số không dò;
GPU lớn hơn (mở băng ViT, AdamW) có thể cho baseline mạnh hơn — nhưng hạn chế 1 và 2 nằm ở kiến
trúc, không phải ở siêu tham số. Tập giữ riêng `qa_eval_heldout_v516.json` được dùng lần thứ 5
(lần đầu đo đầu-cuối), không chỉnh gì theo kết quả.

## Cách chạy

GPU riêng cho baseline (Python của web giữ torch bản CPU — nếu thấy CUDA, `open_world_engine.py`
chuyển sang Qwen3-VL và thay đổi hành vi web). Lưu ý: từ 5/10/2026 Smart App Control của Windows
chặn DLL của torch bản CUDA trong `.venv_gpu` ("An Application Control policy has blocked this
file") — muốn chạy lại trên GPU phải tắt tính năng này trong Windows Security; kết quả bên trên
đo trước thời điểm đó.

```powershell
python -m venv --system-site-packages .venv_gpu
.venv_gpu\Scripts\python.exe -m pip install --no-cache-dir torch==2.14.0+cu126 torchvision==0.29.0+cu126 --index-url https://download.pytorch.org/whl/cu126

$env:HF_HUB_OFFLINE = "1"   # sau khi đã tải Salesforce/blip-vqa-base vào .hf_home
.venv_gpu\Scripts\python.exe baseline_blip\scripts\train_blip_vqa.py   # ~1 giờ trên RTX 3050 Laptop 4 GB
.venv_gpu\Scripts\python.exe baseline_blip\scripts\evaluate.py         # Test: ~5 phút
python scripts\evaluate_end_to_end.py                              # hệ thống chính, cùng cặp + bảng so sánh
.venv_gpu\Scripts\python.exe baseline_blip\scripts\infer.py --image <ảnh> --question "<câu hỏi>"
```

Kết quả: `checkpoints/train_log.json` (loss + dev từng epoch), `checkpoints/best_model/`
(1,45 GB), `artifacts/benchmark_blip_baseline.json`, `artifacts/benchmark_end_to_end.json`,
dự đoán từng cặp `artifacts/predictions_{blip,stage2}_{test,unknown,out_of_kb}.jsonl`.

## Cấu trúc

```
baseline_blip/
├── requirements.txt
└── scripts/
    ├── eval_common.py     # cặp (ảnh, câu hỏi) + cách chấm dùng chung với hệ thống chính
    ├── dataset.py         # dữ liệu huấn luyện, tăng cường ảnh, ghép lô
    ├── blip_utils.py      # nạp / đóng băng / lưu / sinh câu trả lời
    ├── train_blip_vqa.py  # fine-tune + chọn checkpoint trên dev
    ├── evaluate.py        # đo Test (đã biết, ảnh lạ, câu hỏi ngoài kho)
    ├── infer.py           # thử 1 ảnh + 1 câu hỏi
    └── split_dataset.py   # (không dùng từ V5.17 — chia theo địa danh)
```
