# HCM TourVQA — hỏi đáp trực quan về địa danh du lịch TP. Hồ Chí Minh

Gửi ảnh một địa danh kèm câu hỏi tiếng Việt (hoặc tiếng Anh): hệ thống nhận ra nơi đó trong 68 địa danh và trả lời
về lịch sử, kiến trúc, giờ mở cửa, giá vé từ kho 829 cặp hỏi–đáp trích Wikipedia tiếng Việt. Ảnh không thuộc phạm vi
thì hệ thống từ chối hoặc đưa 5 gợi ý thay vì đoán bừa. Đồ án môn Dự án Công nghệ thông tin, Khoa Công nghệ thông
tin, Trường Đại học Tôn Đức Thắng (2026).

- **Dùng thử:** https://hcm-tourvqa.koreacentral.cloudapp.azure.com (chỉ truy cập được khi máy chủ Azure đang bật).
- **Phiên bản V5.50**, trên 161 ảnh Test: tự nhận đúng 76,4%, đúng hoặc nằm trong 5 gợi ý 97,5%, ảnh lạ bị nhận nhầm
  11,8%; ảnh + câu hỏi tiếng Việt trả lời đúng 72,9% (BLIP-VQA fine-tune trên cùng 214 cặp, đo ở V5.17: 27,1%).
  Mức ngưỡng được chọn sau khi đã xem số Test — chi tiết ở mục "Kết quả đã đo".

## Cài đặt và chạy

Mô hình DINOv2 đã fine-tune (`artifacts/dinov2_ft/model.safetensors`, 331 MB) lưu bằng Git LFS:

```bash
git lfs install
git clone https://github.com/TienDuc05/HCM_TourVQA.git
```

Đã clone mà chưa có Git LFS thì chạy `git lfs pull`; nếu không, tệp mô hình chỉ là con trỏ khoảng 134 byte và web
không nhận diện được ảnh. Repo không kèm ảnh dataset; web vẫn chạy vì image index đã chứa đặc trưng của ảnh mẫu.

```bash
python -m venv .venv                                   # Python 3.12, Windows, không cần GPU
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe start_ai.py                   # hoặc: .venv\Scripts\python.exe -m hcm_tourvqa.web_app
```

Mở `http://127.0.0.1:5000` (web nạp mô hình khi khởi động, khoảng 15–25 giây), hoặc bấm đúp mở thẳng
**`web/index.html`** — giao diện nằm riêng trong thư mục `web/` (`index.html`, `style.css`, `app.js`); mở từ ổ đĩa
thì trang hiện ô "Máy chủ AI" (mặc định `http://127.0.0.1:5000`, đổi được khi máy chủ chạy ở máy khác). Nhận diện ảnh và trả lời vẫn chạy ở
máy chủ Python (`hcm_tourvqa/web_app.py`) — HTML không tự chạy được mô hình. Lần chạy đầu cần mạng
để tải mô hình vào `.hf_home/` (bản ZIP không kèm thư mục này); các lần sau chạy không cần mạng.
Cho điện thoại hoặc máy khác cùng Wi-Fi dùng: đặt `WEB_HOST=0.0.0.0` rồi chạy `start_ai.py`
(màn hình máy chủ in địa chỉ để mở).

- `requirements-lock.txt`: các phiên bản thư viện đã dùng khi đo số liệu.
- `requirements.txt`: phiên bản tối thiểu. `requirements-ocr.txt`: tuỳ chọn đọc chữ trên biển hiệu.

## Chạy công khai trên mạng (link https cho người khác)

Máy chủ AI cần Python + PyTorch (~2 GB RAM) nên không chạy được trên GitHub Pages; Hugging Face Spaces loại Docker
từ 10/2026 cần gói PRO.

**Đang dùng: máy ảo Azure** (từ 15/11, cập nhật V5.50 ngày 2/12; Azure for Students, Standard_B2ls_v2 2 vCPU / 4 GB,
Ubuntu 24.04, vùng koreacentral). Máy ảo build `Dockerfile` của repo và chạy container `hcm-web`
(`docker run -d --name hcm-web --restart unless-stopped --network host -e WEB_HOST=127.0.0.1 hcm-tourvqa`); phía
trước là Caddy cấp HTTPS tự động và chuyển IP người dùng qua header `CF-Connecting-IP` để giới hạn tần suất theo
từng người:

```
hcm-tourvqa.koreacentral.cloudapp.azure.com {
	encode gzip
	request_body {
		max_size 25MB
	}
	reverse_proxy 127.0.0.1:7860 {
		header_up CF-Connecting-IP {remote_host}
	}
}
```

Cập nhật bản mới: đưa mã lên máy ảo, `docker build -t hcm-tourvqa .`, chạy lại container `hcm-web`; bản trước giữ ở
một tag riêng để quay lui. Máy ảo tốn khoảng 1,3 USD/ngày khi bật nên chỉ bật khi cần
(`az vm start` / `az vm deallocate -g hcm-tourvqa-rg -n hcm-tourvqa`).

**Cách miễn phí:** chạy web trên máy này rồi mở đường hầm Cloudflare:

```powershell
$env:ALLOW_FILE_ORIGIN = "0"; python start_ai.py            # cửa sổ 1: máy chủ (công khai: tắt quyền cho trang mở từ file)
cloudflared tunnel --url http://127.0.0.1:5000               # cửa sổ 2: in ra link https://<ngẫu nhiên>.trycloudflare.com
```

**Bảo mật (22/10).** Máy chủ mặc định: không ghi câu hỏi / toạ độ GPS của khách, không gửi toạ độ cho bên thứ ba,
mã ảnh ngẫu nhiên, header bảo mật + CSP cho trang. Các giới hạn chỉnh bằng biến môi trường:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `RATE_ANSWER_PER_MIN` / `RATE_DESCRIBE_PER_MIN` / `RATE_FEEDBACK_PER_10MIN` | 30 / 10 / 5 | số yêu cầu tối đa của một người dùng (qua Cloudflare tính theo `CF-Connecting-IP`); quá thì trả 429 |
| `MAX_CONCURRENT_INFERENCE`, `INFERENCE_WAIT_SECONDS` | 2, 20 | số lượt nhận diện chạy cùng lúc; chờ quá lâu thì trả 503 "đang bận" |
| `MAX_IMAGE_PIXELS` | 64 000 000 | số điểm ảnh tối đa khi giải mã (chống ảnh "bom giải nén"); vẫn nhận ảnh điện thoại 48–50 MP |
| `ALLOW_FILE_ORIGIN` | 1 | cho trang `web/index.html` mở thẳng từ ổ đĩa gọi API; đặt 0 khi chạy công khai (Dockerfile đặt sẵn) |
| `LOG_UNKNOWN_UPLOADS`, `REVERSE_GEOCODE` | 0, 0 | bật lưu ảnh lạ để nghiên cứu / gửi GPS cho OpenStreetMap tra địa chỉ — chỉ khi thật cần |
| `FEEDBACK_ENABLED` | 1 | nhận góp ý (chỉ chữ, không ảnh) vào `artifacts/user_feedback.jsonl` |

Link chỉ sống khi máy bật và cả hai cửa sổ đang chạy; mỗi lần chạy lại `cloudflared` link đổi (muốn link cố định cần
tài khoản Cloudflare + tên miền). Cài `cloudflared`: `winget install Cloudflare.cloudflared`. Có máy chủ / gói trả phí
thì dùng `Dockerfile` (cổng 7860, không cần ảnh dataset): `docker build -t hcm-tourvqa . && docker run -p 7860:7860 hcm-tourvqa`.

## Chạy từ bản nộp (ZIP)

ZIP tạo bằng `scripts/make_submission.py`: bản nộp khoa `../52300187_52300236.zip` (`--khoa 52300187_52300236`:
`baocao.docx`, `baocao.pdf`, `readme.txt` và mã ở `source_code/Source/`), hoặc mặc định
`../project_WEB_50_LANDMARKS_V5_6_FIXED.zip` giải nén ra thư mục `HCM_TourVQA_<VERSION>/`. Phiên bản ghi ở file
`VERSION` và `/api/health`. Cài và chạy như mục trên, khác ở mấy điểm:

- Không kèm `.hf_home`: lần chạy đầu cần mạng để tải CLIP ViT-B/32, MiniLM đa ngôn ngữ (và SmolVLM-500M khi
  mô tả ảnh lạ), khoảng 1–2 GB; các lần sau chạy offline. DINOv2 đã fine-tune có sẵn ở `artifacts/dinov2_ft/`.
- Không kèm 58 ảnh báo chí giấy phép "chỉ nghiên cứu nội bộ" (danh sách kèm nguồn:
  `vqa_dataset/data/metadata/research_only_excluded.json`). Index đã chứa đặc trưng của chúng nên web chạy như
  bản đã đo. `start_ai.py`, `split_dataset.py`, `build_image_index.py` và `run_pipeline.py` tự nhận ra bản
  nộp thiếu các ảnh này và GIỮ NGUYÊN split/index thay vì dựng lại (dựng lại sẽ mất chúng và đổi số liệu).
- Xem số liệu: `python run_pipeline.py --summary-only`; bộ độc lập: `artifacts/independent_qa_eval.json`,
  `artifacts/independent_qa_results.csv`. Chạy lại toàn bộ `run_pipeline.py` cần đủ ảnh — thiếu thì script
  dừng và giải thích thay vì âm thầm chia lại tập.
- Cũng không kèm: `.venv_gpu`, checkpoint BLIP giai đoạn 1 (số baseline lưu ở
  `artifacts/benchmark_blip_baseline.json`), `archive/`, log, cache đặc trưng, dữ liệu nháp
  `vqa_dataset/data/_*`. Chế độ `--mode source` chỉ có mã, metadata và kết quả nhỏ — muốn chạy web cần
  thêm ảnh, index và DINOv2 từ bản `runtime` (mặc định).

## Hệ thống gồm gì

Dữ liệu hiện tại: **V5.49** (27/11/2026) = V5.46 (V5.45 + 244 ảnh Reference từ Wikimedia Commons) sau khi rà nhãn
(V5.48) và bổ sung ảnh Test cho địa danh chưa có (V5.49): **68 địa danh, 1.874 ảnh (Reference 1.530 / Validation 183 /
Test 161), 829 cặp hỏi–đáp** (trích nguyên văn vi.wikipedia) — mục "Kết quả đã đo", phần V5.49, V5.48 và V5.46.
V5.45 (20/11) cân bằng
hỏi–đáp: số địa danh chỉ có 6 câu giảm từ 23 xuống 4 (bốn nơi không có bài vi.wikipedia). Người dùng
từng yêu cầu 70 địa danh, nhưng chỉ 4 nơi có đủ ảnh theo quy tắc đặt trước (≥ 12 ảnh, ≥ 3 tác giả) — phần V5.44.
Mã giữ như V5.40.

Mã hiện tại: **V5.50** = V5.49 + DINOv2-base fine-tune thay DINOv2-small, ngưỡng hiệu chỉnh với FPR Validation ≤ 0,10
(mục "Kết quả đã đo", phần V5.50). V5.48 = V5.47 + phép đo Test độc lập theo tác giả (V5.49 chỉ đổi dữ liệu). V5.47 =
V5.40 + hỏi đáp bằng tiếng Anh (`hcm_tourvqa/english_qa.py`: câu hỏi tiếng Anh được trả
lời bằng tiếng Anh từ kho đã dịch; nhánh tiếng Việt không đổi — mục "Kết quả đã đo", phần V5.47).
V5.40 = V5.39 (ngưỡng nhận diện nới ra, FPR Validation ≤ 0,20) + kiểm chứng chéo cho hỏi đáp
(tầng tìm kiếm ngữ nghĩa chỉ trả lời khi từ khoá của câu hỏi xác nhận; ngưỡng hiệu chỉnh bằng leave-one-out trên
kho) + tách `ai_engine.py` thành bốn module. Toàn bộ pipeline đo lại trên V5.40 ngày 13/11/2026: nhận diện trùng
từng số với V5.39, hỏi–đáp và đầu-cuối đổi theo luật mới (mục "Kiểm chứng chéo cho hỏi đáp"). Kiểm thử và giới
hạn của V5.38: `docs/TOI_UU_V5_38.md`.

| Tầng | Cách làm |
|---|---|
| Địa danh | 68 địa danh TP.HCM (V5.34 thêm 12: Đền Trần Hưng Đạo, Tao Đàn, chùa Giác Viên, Lê Thị Riêng, chùa Phụng Sơn, Continental, Rex, Hội quán Nhị Phủ, Ga Sài Gòn, Caravelle, kênh Nhiêu Lộc – Thị Nghè, Rừng Sác Cần Giờ; V5.42 thêm 2: Tuyến Metro số 1, Phố đi bộ Bùi Viện; V5.44 thêm 4: Bảo tàng Chiến dịch Hồ Chí Minh, Tòa nhà Saigon Times Square, Trường THPT Lê Quý Đôn, Khách sạn Grand Sài Gòn) |
| Nhận diện ảnh (tập mở) | CLIP ViT-B/32 + DINOv2-base đã fine-tune (V5.50; trước đó DINOv2-small), so kNN với 1.954 ảnh mẫu (gồm lớp nền 241 ảnh công trình khác) + điểm zero-shot; ngưỡng hiệu chỉnh trên Validation để từ chối ảnh lạ |
| Tên trong câu hỏi | Câu hỏi nêu tên địa danh (hoặc bấm nút gợi ý) giúp nhận ra ảnh chưa đủ rõ |
| Hỏi đáp | Luật theo ý định câu hỏi → thông tin thực tế đã xác minh (giờ mở cửa, giá vé) → tìm kiếm ngữ nghĩa (MiniLM) trên 829 cặp hỏi–đáp, chỉ trả lời khi qua được bước kiểm chứng chéo bằng từ khoá (V5.40) → Wikipedia tiếng Việt khi bật mạng. Câu hỏi tiếng Anh (V5.47): tìm trong 829 cặp + 598 câu thay thế đã dịch (MiniLM + khớp từ khoá tiếng Anh), cổng kiểm chứng hiệu chỉnh theo cùng luật V5.40; không tra Wikipedia. Câu "Đây là đâu?" (tiếng Việt, 30/11) trả lời bằng câu mở đầu bài vi.wikipedia đã lưu, trích nguyên văn (bỏ ngoặc chữ Hán / tên nước ngoài), trường `wiki_lead` trong `landmarks.json` cho 63/68 địa danh, dựng bằng `python scripts/fetch_wiki_sources.py --leads --write` |
| Ảnh chưa nhận ra | Trả lời ngay kèm 5 gợi ý "Có phải … ?"; mô tả ảnh bằng VLM chỉ bật khi có GPU |
| Web | Giao diện tiếng Việt (hỏi bằng tiếng Anh thì câu trả lời bằng tiếng Anh, V5.47), dùng được trên điện thoại (chụp ảnh trực tiếp), hỏi nhiều câu về cùng một ảnh; 8 ảnh mẫu ở hai cột hai bên phần hỏi đáp (màn hình hẹp hơn 1.200 px thì xuống dưới), bấm để nạp ảnh rồi tự đặt câu hỏi (ảnh tập Test, giấy phép mở — tác giả và giấy phép hiện khi rê chuột lên ảnh) |

Baseline giai đoạn 1: BLIP-VQA fine-tune (`baseline_blip/`, xem `baseline_blip/README.md`).

### Bộ dữ liệu (ảnh, câu hỏi, đáp án) tiếng Việt và tiếng Anh

Kho hỏi–đáp `vqa_dataset.json` gắn câu hỏi với địa danh. Hai tệp dưới đây gắn mỗi câu hỏi với một ảnh cụ thể, dựng
bằng `python scripts/build_image_qa_dataset.py` (25/11/2026, dựng lại 27/11):

| Tệp | Số mục | Nội dung |
|---|---|---|
| `vqa_image_qa_vi.json` | 1.029 (338 ảnh, 63 địa danh) | 837 câu tri thức lấy nguyên văn từ kho (nhận diện 279 · mô tả 296 · kiến thức nền 262) + 192 câu về nội dung nhìn thấy (màu sắc, số lượng, chữ trên biển, ngày/đêm, trong/ngoài, có/không…) |
| `vqa_image_qa_en.json` | 575 (223 ảnh, 63 địa danh) | Bản tiếng Anh song song của 383 câu tri thức (168 · 130 · 85) + 192 câu nhìn thấy; mỗi mục trỏ về mục tiếng Việt qua `parallel_id` |

- Ảnh: Test (3 câu tri thức/ảnh) và Validation (2 câu/ảnh) theo `split_manifest.json`; Cầu Ánh Sao không có ảnh
  Validation/Test nên dùng ảnh Reference. Không dùng ảnh research-only, nên 5 địa danh chỉ có ảnh research-only (Phố
  lồng đèn, Công viên bờ sông Thủ Thiêm, Bảo tàng Áo dài, Chùa Nam Thiên Nhất Trụ, Nhà thờ Thủ Đức — ảnh Commons duy
  nhất của nơi này hoá ra là nhà thờ khác, đã cách ly ở V5.49) không có trong bộ này.
- Câu hỏi tri thức được xoay vòng giữa các ảnh của cùng địa danh, ưu tiên câu không nêu tên địa danh; trường
  `question_names_landmark` đánh dấu câu có nêu tên.
- Câu hỏi nhìn thấy (`visual_questions.json`): mỗi địa danh một ảnh, 2 câu mở + 1 câu có/không, do Claude soạn
  khi xem từng ảnh; câu có/không cân bằng 48 "Có" / 50 "Không" (V5.48–V5.49).
- Bản tiếng Anh (`qa_translations_en.json`): do AI (Claude) dịch từ tiếng Việt — 369 cặp ngày 25/11 cho bộ này, đủ 829
  cặp và 598 câu hỏi thay thế ngày 26/11 cho nhánh hỏi đáp tiếng Anh của web; mọi con số trong đáp án tiếng Việt được
  kiểm tự động là có mặt trong bản tiếng Anh. Câu nhìn thấy và bản dịch chưa được người soát lại.
- Câu hỏi tri thức có sẵn trong kho của hệ thống chính, nên đây là bộ dữ liệu (huấn luyện hoặc đánh giá mô hình khác),
  không phải tập đánh giá độc lập cho hệ thống này.

## Kết quả đã đo

**V5.50 (28/11/2026) — DINOv2-base fine-tune, FPR Validation ≤ 0,10.** DINOv2-base (86M tham số, fine-tune trên GPU
cùng công thức với bản small) qua cổng Validation đặt trước (nhận đúng 0,710 → 0,765) nhưng ở ngưỡng FPR ≤ 0,20 thì
ảnh lạ bị nhận nhầm trên Test 0,258 nên chưa dùng (đoạn "Thử sau V5.49" bên dưới). Sau đó, theo yêu cầu tăng chỉ số,
đo đúng 3 mức FPR Validation ghi trước (0,10 / 0,15 / 0,20) và người dùng chọn **0,10** — mức duy nhất có FPR Test
≤ 0,20. **Đây là lựa chọn sau khi đã xem số Test của mô hình này**, nên số Test của V5.50 lạc quan hơn một lần đo mù;
Test ảnh web (79 ảnh) không dùng để chọn và gần như không đổi.

| Chỉ số | V5.49 | Mức 0,10 (V5.50) | Mức 0,15 | Mức 0,20 |
|---|---|---|---|---|
| Test: tự nhận đúng | 0,752 | **0,764** [0,69–0,82] | 0,807 | 0,826 |
| Test: bỏ mọi ảnh cùng tác giả | 0,689 | **0,708** | 0,733 | 0,739 |
| Test: nhận sai địa danh | 0,031 | **0,012** | 0,031 | 0,037 |
| Test: tự nhận hoặc đúng trong 5 gợi ý | 0,950 | **0,975** | 0,957 | 0,957 |
| Test: ảnh lạ bị nhận nhầm | 0,161 | **0,118** | 0,204 | 0,258 |
| Test ảnh web: tự nhận đúng / nhận sai | 50 / 5 | 49 / 3 | 50 / 4 | 53 / 4 |
| Câu hỏi nêu đúng tên → nhận đúng | 0,981 | 0,988 | | |
| Đầu-cuối tiếng Việt 214 cặp: đúng / sai / không trả lời | 0,734 / 0,089 / 0,178 | 0,729 / 0,089 / 0,182 | | |
| Đầu-cuối tiếng Anh 214 cặp | 0,622 / 0,075 / 0,304 | 0,631 / 0,056 / 0,313 | | |
| Ảnh lạ + câu hỏi chung bị trả lời (tiếng Việt / tiếng Anh) | 0,129 / 0,158 | 0,086 / 0,108 | | |

Đổi lại: trích đặc trưng trên CPU 192 → 387 ms/ảnh, mô hình 85 → 331 MB (đưa lên GitHub cần Git LFS). Bản small V5.49
lưu ở `artifacts/archive/dinov2_small_ft_v549/`; số của từng mức ở `artifacts/archive/dinov2_base_v550/`.

**V5.49 (27/11/2026) — bổ sung ảnh Test cho địa danh chưa có.** Quy tắc ghi trong nhật ký trước khi chọn ảnh (H1–H4):
chỉ chuyển Reference → Test, trọn nhóm tác giả (tác giả Commons, hoặc tên báo / trang web) không còn ảnh nào khác ở
Reference / Validation của địa danh đó, đến khoảng 10% số ảnh, và địa danh phải còn ≥ 4 ảnh Reference; không chọn theo
kết quả nhận diện. Kết quả: thêm 4 ảnh Test — Đền Trần Hưng Đạo 2, Công viên Lê Thị Riêng 1, Nam Thiên Nhất Trụ 1
(ảnh research-only, không có trong ZIP). Địa danh chưa có Test: 7 → 3. Cầu Ánh Sao có 2 ảnh; Công viên bờ sông Thủ
Thiêm và Bảo tàng Áo dài thì ảnh chỉ đến từ 1–2 tờ báo, chuyển đi sẽ còn dưới 4 ảnh Reference. Khi rà lại, ảnh Commons
của Nhà thờ Thủ Đức hoá ra là Nhà thờ Giáo xứ Châu Bình (phường Tam Phú) nên đã cách ly, và nơi này cũng không đủ ảnh
để có Test. Còn 1.874 ảnh; index 1.954 vectơ (bỏ 5); ngưỡng hiệu chỉnh lại gần như không đổi (Validation nhận đúng
0,727, FPR 0,182). Đo lại toàn bộ sau khi tắt Smart App Control (theo yêu cầu người dùng, 27/11); đặc trưng 157 ảnh
Test cũ trích lại khớp hoàn toàn với bộ đệm đã lọc lúc SAC chặn (Z lệch 0, độ tương đồng lệch ≤ 1e-15).

| Chỉ số | V5.47 | V5.49 |
|---|---|---|
| Tự nhận đúng trên Test (index đầy đủ) | 0,753 (119/158) | **0,752** (121/161) [0,68–0,81] |
| Tự nhận đúng, bỏ mọi ảnh cùng tác giả khỏi index | — | **0,689** [0,61–0,76] |
| Tự nhận đúng, chỉ ảnh có tác giả không có trong index | — | 0,526 (19 ảnh) [0,32–0,73] |
| Nhận sai lớp / top-5 / tự nhận hoặc đúng trong 5 gợi ý | 0,038 / 0,981 / 0,943 | 0,031 / 0,981 / 0,950 |
| Ảnh lạ bị nhận nhầm (FPR) | 0,161 | 0,161 |
| Câu hỏi nêu đúng tên địa danh → nhận đúng | 0,981 | 0,981 (158/161) |
| Đầu-cuối tiếng Việt 214 cặp: đúng / sai / không trả lời | 0,729 / 0,093 / 0,178 | 0,734 / 0,089 / 0,178 |
| Đầu-cuối tiếng Anh 214 cặp: đúng / sai / không trả lời | 0,617 / 0,079 / 0,304 | 0,622 / 0,075 / 0,304 |
| Hỏi đáp tiếng Anh giữ riêng 100 câu | 0,76 / 0,08 / 0,16 | 0,76 / 0,08 / 0,16 |
| Test ảnh web 79 ảnh: tự nhận đúng / nhận sai | 0,633 / 0,063 | 0,633 / 0,063 (không đổi) |

4 ảnh Test mới: Nam Thiên Nhất Trụ 1/1 và Lê Thị Riêng 1/1 nhận đúng, Đền Trần Hưng Đạo 0/2 bị từ chối (không nhận
nhầm). Phủ Test 64/68 địa danh; mỗi nơi mới chỉ 1–2 ảnh nên số theo từng nơi chỉ để tham khảo.

Thử sau V5.49 (không dùng): DINOv2-base fine-tune trên GPU thay cho DINOv2-small, quy tắc I1–I4 ghi trước. Validation
nhận đúng 0,727 → 0,781 (FPR 0,182) và Test tự nhận đúng 0,752 → 0,826, độc lập theo tác giả 0,689 → 0,739, nhưng ảnh
lạ bị nhận nhầm trên Test 0,161 → 0,258, vượt giới hạn 0,20 → giữ V5.49. Chi tiết: nhật ký, mục "Thử tăng nhận diện
bằng GPU". V5.50 sau đó dùng chính mô hình này ở ngưỡng chặt hơn (FPR Validation ≤ 0,10, phần V5.50 ở trên).

**V5.48 (27/11/2026) — sửa theo nhận xét: nhãn sai, Test không độc lập theo tác giả, câu có/không lệch.** Cả ba ý
nhận xét đều đúng khi kiểm lại. Quy tắc ghi trong nhật ký trước khi sửa (G1–G3):

- Nhãn: rà 343 ảnh Validation/Test và quét chữ nguồn của cả 1.882 ảnh. Đổi nhãn 1 ảnh Test (tiêu đề Commons ghi Cha
  Tam nhưng địa chỉ và hình là Nhà thờ Huyện Sỹ), cách ly 7 ảnh (1 ảnh Test hỏng, 2 ảnh Validation và 4 ảnh Reference
  có hai địa danh hoặc nhãn mâu thuẫn). Còn 1.875 ảnh: Reference 1.535 / Validation 183 / Test 157.
- Index (1.959 vectơ) = index V5.46 bỏ 6 vectơ của ảnh cách ly; ngưỡng hiệu chỉnh lại trên Validation (FPR ≤ 0,20).
  Smart App Control đang chặn scipy nên không nạp được mô hình; vì đặc trưng đã lưu là tích vô hướng với từng vectơ
  index, bỏ vectơ cho kết quả giống hệt trích lại (`image_index_info.json`, trường `derived_from`).
- Độc lập theo tác giả (`scripts/evaluate_landmark_50.py`, mục `creator_disjoint`): 140/157 ảnh Test có cùng tác
  giả với ảnh trong index. Khi chấm từng ảnh Test, bỏ khỏi index mọi ảnh cùng tác giả, giữ nguyên ngưỡng.

| Chỉ số trên Test | V5.47 | V5.48 |
|---|---|---|
| Tự nhận đúng (index đầy đủ) | 0,753 (158 ảnh) | 0,758 (157 ảnh) [0,69–0,82] |
| Tự nhận đúng, bỏ mọi ảnh cùng tác giả khỏi index | — | **0,694** [0,62–0,76] |
| Tự nhận đúng, chỉ bỏ ảnh cùng tác giả + cùng địa danh | — | 0,675 [0,60–0,74] |
| Tự nhận đúng, 17 ảnh có tác giả không có trong index | — | 0,529 [0,31–0,74] |
| Nhận sai lớp / top-5 (index đầy đủ) | 0,038 / 0,981 | 0,032 / 0,981 |
| Ảnh lạ bị nhận nhầm (FPR) | 0,161 | 0,161 |

Con số 0,758 cao hơn thực tế khoảng 6–8 điểm vì ảnh cùng tác giả; số độc lập theo tác giả là 0,69. Phủ Test: 61/68
địa danh có ảnh Test (1–9 ảnh, trung vị 2); 7 nơi không có Test (Cầu Ánh Sao, Nhà thờ Thủ Đức, Công viên bờ sông
Thủ Thiêm, Bảo tàng Áo dài, Nam Thiên Nhất Trụ, Công viên Lê Thị Riêng, Đền Trần Hưng Đạo); cách chia tập giữ nguyên
để so được với các bản trước. Câu hỏi nhìn ảnh: thêm 67 câu (mỗi ảnh một câu có/không, và ảnh mới cho Nhà thờ Cha
Tam), câu có/không 33 Có / 1 Không → 49 / 50. Đầu-cuối, hỏi đáp tiếng Anh và Test ảnh web đo lại ở V5.49 (bảng trên).
Câu nhìn ảnh và bản dịch tiếng Anh chưa được người soát lại; việc này chỉ người làm đồ án làm được.

**V5.47 (26/11/2026) — hỏi đáp bằng tiếng Anh.** Trước đó bộ tiếng Anh chỉ là tệp dữ liệu: web từ chối mọi câu tiếng
Anh. Quy tắc ghi trong nhật ký trước khi viết mã: (F1) nhánh tiếng Việt không đổi; (F3) bộ đánh giá tiếng Anh là bản
dịch các bộ tiếng Việt đã có, dịch và khoá trước khi hiệu chỉnh (`qa_dev_en.json` 134 câu, `qa_eval_heldout_en.json`
100, `qa_out_of_kb_en.json` 26 + 14); (F4) ngưỡng chọn theo đúng luật V5.40 — độ phủ cao nhất trên bộ phát triển với tỉ
lệ trả lời bịa ≤ 0,25 (leave-one-out trên kho tiếng Anh và 26 câu ngoài kho, áp riêng từng nguồn). Cách làm: nhận câu
tiếng Anh (0/2.281 câu tiếng Việt kể cả không dấu bị nhận nhầm); hỏi tên → câu nhận diện đã dịch; giá vé / giờ mở cửa /
tiện ích → "chưa có nguồn"; tìm trong kho tiếng Anh của địa danh đã nhận ra bằng MiniLM + khớp từ khoá, rồi qua cổng
kiểm chứng (`scripts/calibrate_english_qa.py`: điểm ≥ 0,9, margin 0,2, khớp khoá 0,75). Bộ phát triển: đúng 0,716 /
sai 0,067. Đo một lần trên bộ giữ riêng (`scripts/evaluate_english_qa.py`):

| Chỉ số | Tiếng Anh (V5.47) | Tiếng Việt (V5.46, không đổi) |
|---|---|---|
| Hỏi đáp giữ riêng 100 câu (biết địa danh): đúng / sai / không trả lời | 0,76 / 0,08 / 0,16 | 0,86 (đúng) |
| Câu ngoài kho bị trả lời bằng kho | 0,003 (14 câu × 68 địa danh) | 0,001 |
| Đầu-cuối 214 cặp ảnh Test: đúng / sai / không trả lời | 0,617 / 0,079 / 0,304 | 0,729 / 0,093 / 0,178 |
| Ảnh lạ + câu hỏi chung bị trả lời | 0,158 | 0,129 |
| Câu nguyên văn trong kho tiếng Anh | 0,989 | — |

Các bộ tiếng Việt (giữ riêng, phát triển, 212 câu, đầu-cuối) chạy lại trùng từng số với V5.46. Giới hạn: bản dịch và
bộ đánh giá tiếng Anh do AI dịch, chưa có người soát, nên số tiếng Anh là số tham khảo; câu hỏi tiếng Anh không tra
Wikipedia và không có thông tin giá vé / giờ mở cửa.

**V5.46 (26/11/2026) — bộ dữ liệu 1.638 → 1.882 ảnh.** Người dùng yêu cầu 1.800–2.000 ảnh (mục tiêu là kích thước,
không phải độ chính xác). Quy tắc ghi trong nhật ký trước khi tải: (E1) chỉ Reference tăng, Validation/Test giữ
nguyên; (E2) chỉ Wikimedia Commons, `collect --target 45` rồi `--target 55` (lượt 45 chỉ được 103 ảnh — địa danh
nhỏ đã hết ảnh hoặc chỉ còn ảnh cùng tác giả với Validation/Test), `--skip-validation-creators`; (E3) xem từng lưới,
loại ảnh có đặc trưng CLIP + DINOv2 gần ảnh Validation / Test / Test ảnh web / ảnh lạ (cosin > 0,92), ảnh cùng tác
giả hoặc dHash gần tập Test ảnh web; (E4) Validation không kém quá 2 ảnh, FPR ≤ 0,20; (E5) Test một lần: tự nhận
đúng ≥ 116/158, ảnh lạ bị nhận nhầm ≤ 15/93. Xem 305 ảnh mới + 106 ảnh đã xem từ trước, nhận 244 ảnh (E3 loại 2
ảnh Nhà thờ), Reference 1.295 → 1.539, `audit_duplicates` 0 nhóm rò rỉ. Ảnh thêm vào các địa danh lớn (số ảnh mỗi
địa danh: thấp nhất 2, trung vị 21, cao nhất 40 → 55). E4: 134 → 134/185, FPR 0,188 → 0,182 — đạt. E5: 119/158,
15/93 — đạt (ảnh lạ đúng ở mức biên).

| Chỉ số | V5.45 | V5.46 |
|---|---|---|
| Ảnh (Reference / Validation / Test) | 1.638 (1.295 / 185 / 158) | **1.882** (1.539 / 185 / 158) |
| Tự nhận đúng (Test) | 0,753 (119/158) | 0,753 (119/158) |
| Ảnh lạ bị nhận nhầm (93 ảnh) | 0,140 (13) | 0,161 (15) |
| Nhận sai địa danh / từ chối oan | 0,032 / 0,215 | 0,038 / 0,209 |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý / top-5 | 0,943 / 0,975 | 0,943 / 0,981 |
| AUROC điểm / margin | 0,817 / 0,879 | 0,822 / 0,873 |
| Câu hỏi nêu đúng tên → nhận đúng | 0,975 | 0,981 |
| Ảnh lạ + câu hỏi nêu tên ngẫu nhiên → nhận nhầm | 0,215 | 0,237 |
| Đầu-cuối 214 cặp: đúng / sai / không trả lời | 0,720 / 0,089 / 0,192 | 0,729 / 0,093 / 0,178 |
| Ảnh lạ bị trả lời (đầu-cuối) | 0,111 | 0,129 |
| Tập Test ảnh web (79 ảnh, lần đo thứ ba, tham khảo): tự nhận đúng / nhận sai | 0,620 (49) / 0,101 | 0,633 (50) / 0,063 |

Không có số nào tăng rõ: thêm ảnh Commons cho địa danh lớn giữ nguyên độ chính xác, ảnh lạ bị nhận nhầm tăng 2 ảnh.
Trước đó cùng ngày đã thử bốn cách tăng tự nhận đúng (fine-tune lại DINOv2, kiểm chứng hình học SIFT, thêm ảnh
Commons cho 15 địa danh hay lẫn, thêm ảnh bài báo / trang du lịch) — không cách nào qua quy tắc đặt trước; chi tiết
trong nhật ký.

**V5.45 (20/11/2026) — cân bằng hỏi–đáp: 752 → 829 cặp.** Trước đó 23/68 địa danh chỉ có 6 câu trong khi nhiều nơi
có 11–26 câu. Quy tắc ghi vào `new_landmarks_v545.json` trước khi viết câu: (Q1) chỉ trích nguyên văn bài
vi.wikipedia đã lưu (`wiki_sources_v545/`, có revid), số trong câu trả lời phải có trong trích dẫn; (Q2) tập giữ riêng,
tập phát triển, 212 câu, câu ngoài kho và đầu-cuối không được kém đi so với V5.44, so từng câu — câu mới nào cướp
câu cũ thì viết lại hoặc bỏ câu mới; (Q3) nơi không có bài vi.wikipedia giữ nguyên. Viết 78 câu cho 20 địa danh (19
bài đã lưu từ V5.43 + bài Chùa Nam Thiên Nhất Trụ). Lần đo đầu Q2 không đạt: tập giữ riêng 0,86 → 0,84 (đầu-cuối
0,720 → 0,701) do 2 câu mới chen vào câu cũ — viết lại câu Hồ Bán Nguyệt ("Các cao ốc quanh hồ được nối với nhau
thế nào?" → "Ở khu Hồ Bán Nguyệt có lối đi trên cao không?"); câu Bảo tàng Mỹ thuật ("Bảo tàng trưng bày những
gì?") bị bỏ sau một lần viết lại vẫn chen vào. Lần đo thứ hai mọi chỉ số trùng từng số với V5.44, không câu nào đổi
từ đúng sang sai. Kết quả: +77 cặp, 112 trích dẫn; câu nguyên văn qua luồng web 77/77 đúng; câu diễn đạt lại tự
viết 8/12 (4 câu còn lại hệ thống từ chối trả lời — kiểm chứng chéo V5.40 thận trọng, không sửa).

| Số câu hỏi–đáp mỗi địa danh | V5.44 | V5.45 |
|---|---|---|
| Địa danh chỉ có 6 câu | 23 | 4 (Nhà thờ Thủ Đức, Bảo tàng Áo dài, Công viên bờ sông Thủ Thiêm, Phố lồng đèn — không có bài vi.wikipedia) |
| Địa danh dưới 10 câu | 27 | 9 (thêm Chùa Nam Thiên Nhất Trụ 8 — bài chỉ đủ 2 câu; Bảo tàng Mỹ thuật 9) |
| Thấp nhất / trung vị / cao nhất | 6 / 11 / 26 | 6 / 11 / 26 |
| Độ lệch chuẩn | 4,84 | 3,90 |
| Nhận diện, hỏi đáp các tập, đầu-cuối | — | trùng từng số với V5.44 |

**V5.44 (20/11/2026) — 68 địa danh (mục tiêu 70 không đạt).** Ứng viên còn lại sau lần quét V5.42 chỉ là các nơi
thuộc lớp nền có bài vi.wikipedia; các nơi nổi tiếng khác (cầu Phú Mỹ, cầu Thủ Thiêm, chùa Ấn Quang…) nằm trong tập
ảnh lạ nên không dùng. Quy tắc ghi vào `new_landmarks_v544.json` trước khi tải ảnh: (R1) ≥ 12 ảnh đã xem từ ≥ 3 tác
giả, thiếu thì thay bằng dự phòng (trường Lê Quý Đôn, khách sạn Grand — dữ liệu V5.35); (R2) 64 lớp cũ trên
Validation không giảm quá 3 ảnh tự nhận đúng (131 → ≥ 128); (R3) chạy Test một lần: ảnh lạ bị nhận nhầm ≤ 18/93
(FPR ≤ 0,20) và 149 ảnh Test cũ ≥ 110. Ảnh: Commons (kể cả ảnh lớp nền của chính nơi đó) + Flickr CC qua Openverse,
xem từng lưới. R1: Bảo tàng Chiến dịch Hồ Chí Minh 21 ảnh, Saigon Times Square 12, Lê Quý Đôn 12, Grand 13 — đạt;
cầu Calmette 8, Nhà thờ Hồi giáo Musulman 6, cầu Khánh Hội 3, cầu Chà Và 1 — không đạt (ảnh cầu trên Commons phần
lớn chụp từ mặt cầu hoặc là ảnh tư liệu; giữ hỏi–đáp ở khoá `dropped_r1`). R2: 131 → 128/176, đạt đúng mức biên;
lớp mới 6/9. R3: ảnh lạ 13/93, 149 ảnh cũ 112, lớp mới 7/9 — đạt. Hỏi–đáp +40 cặp (kho 712 → 752), câu nguyên văn
40/40 đúng, câu diễn đạt lại tự viết 3/4.

| Chỉ số | V5.43 (64 địa danh) | V5.44 (68 địa danh) |
|---|---|---|
| Tự nhận đúng (Test) | 0,758 (113/149) | 0,753 (119/158; 149 ảnh cũ 112, 4 lớp mới 7/9) |
| Ảnh lạ bị nhận nhầm (93 ảnh) | 0,151 (14) | **0,140 (13)** |
| Nhận sai địa danh / từ chối oan | 0,034 / 0,208 | 0,032 / 0,215 |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý / top-5 | 0,940 / 0,973 | 0,943 / 0,975 |
| AUROC điểm / margin | 0,817 / 0,883 | 0,817 / 0,879 |
| Ảnh lạ + câu hỏi nêu tên ngẫu nhiên → nhận nhầm | 0,194 | 0,215 |
| Đầu-cuối 214 cặp: đúng / sai / không trả lời | 0,729 / 0,089 / 0,182 | 0,720 / 0,089 / 0,192 |
| Ảnh lạ bị trả lời (đầu-cuối) | 0,118 | 0,111 |
| Hỏi đáp giữ riêng / phát triển / 212 câu | 0,860 / 0,858 / 0,910 | không đổi |
| Tập Test ảnh web (79 ảnh, tham khảo) | 0,620 (49) | 0,620 (49) |

Theo từng lớp, chỉ Bảo tàng Chứng tích chiến tranh giảm (2 → 1/3 ảnh Test; hai bảo tàng cùng trưng bày máy bay,
xe tăng ngoài sân). Đầu-cuối: đúng −2 cặp, không trả lời +2 cặp, sai không đổi.

**V5.43 (20/11/2026) — bộ dữ liệu lớn hơn: 1.580 ảnh, 712 cặp hỏi–đáp.** Ảnh: `collect_commons_category.py
collect --target 40 --skip-validation-creators` (bỏ ảnh cùng tác giả với ảnh Validation VÀ Test của cùng địa danh),
xem 30 lưới, nhận 364 ảnh rồi cách ly 5 ảnh trùng (2 trùng ảnh Reference cũ, 2 trùng ảnh lớp nền, 1 trùng tập
Test ảnh web) → +359 ảnh, chỉ vào Reference (896 → 1.255). Nhiều địa danh đã hết ảnh trong danh mục Commons chính
nên không đạt 40. Hỏi–đáp: +81 cặp cho 11 địa danh cũ. Quy tắc ghi trước khi đo (nhật ký, V5.43): A1 Validation/Test
không đổi ảnh nào — đạt; A2 0 ảnh trùng — đạt sau khi cách ly; A3 Validation ≥ 126/176 — 129 → 131; A4 Test: ảnh lạ
≤ 21/93 và tự nhận đúng ≥ 107/149 — 14/93 và 113/149; Q1 trích nguyên văn 123/123; Q2 các tập hỏi đáp không kém đi
— trùng từng số với V5.42 sau khi bỏ 3 và viết lại 2 câu mới.

| Chỉ số | V5.42 | V5.43 |
|---|---|---|
| Tự nhận đúng (Test 149 ảnh) | 0,738 (110) | **0,758 (113)** |
| Ảnh lạ bị nhận nhầm (93 ảnh) | 0,215 (20) | **0,151 (14)** |
| Nhận sai địa danh / từ chối oan | 0,027 / 0,235 | 0,034 / 0,208 |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý / top-5 | 0,953 / 0,973 | 0,940 / 0,973 |
| AUROC điểm / margin | 0,787 / 0,834 | 0,817 / 0,883 |
| Ảnh lạ + câu hỏi nêu tên ngẫu nhiên → nhận nhầm | 0,247 | 0,194 |
| Đầu-cuối 214 cặp: đúng / sai / không trả lời | 0,701 / 0,089 / 0,210 | **0,729** / 0,089 / 0,182 |
| Ảnh lạ bị trả lời (đầu-cuối) | 0,169 | 0,118 |
| Hỏi đáp giữ riêng / phát triển / 212 câu | 0,860 / 0,858 / 0,910 | không đổi |
| Tập Test ảnh web (79 ảnh, tham khảo) | 0,620 (49) | 0,620 (49) |

**V5.42 (19/11/2026) — 64 địa danh.** Thêm Tuyến Metro số 1 và Phố đi bộ Bùi Viện: mỗi nơi 25 ảnh Commons đã
xem (17 Reference / 4 Validation / 4 Test; 10 và 9 tác giả), 16 và 10 cặp hỏi–đáp trích nguyên văn từ
vi.wikipedia (`new_landmarks_v542.json`, `wiki_sources_v542/`). Quy tắc ghi trước khi tải ảnh: (R1) ≥ 12 ảnh từ ≥ 3
tác giả — đạt; (R2) 62 lớp cũ trên Validation không giảm quá 3/168 ảnh tự nhận đúng — 125 → 122, đạt đúng
ở mức biên; (R3) chạy Test một lần: ảnh lạ bị nhận nhầm ≤ 21/93 và 141 ảnh Test cũ ≥ 102 — 20/93 và 105 → 104,
đạt. Số đo lại toàn pipeline (V5.42):

| Chỉ số | V5.41 (62 địa danh) | V5.42 (64 địa danh) |
|---|---|---|
| Tự nhận đúng (Test) | 0,745 (105/141) | 0,738 (110/149; 2 lớp mới 6/8) |
| Ảnh lạ bị nhận nhầm | 0,215 (20/93) | 0,215 (20/93) |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý / top-5 | 0,950 / 0,972 | 0,953 / 0,973 |
| Nhận sai địa danh | 0,028 | 0,027 |
| Ảnh lạ + câu hỏi nêu tên ngẫu nhiên → nhận nhầm | 0,290 | 0,247 |
| Đầu-cuối 214 cặp: đúng / sai / không trả lời | 0,701 / 0,093 / 0,206 | 0,701 / 0,089 / 0,210 |
| Hỏi đáp giữ riêng / phát triển / 212 câu | 0,860 / 0,858 / 0,910 | không đổi |
| Tập Test ảnh web (79 ảnh, tham khảo) | 0,633 (50/79) | 0,620 (49/79) |

Câu hỏi nguyên văn của 2 địa danh mới 26/26 đúng; câu diễn đạt lại tự viết 3/7 (3 câu bị từ chối vì luật từ khoá
V5.40 không nhận từ đồng nghĩa, 1 câu "tên cũ" bị trả lời bằng "Phố Tây ba lô") — chưa sửa. Trên tập ảnh web, một
ảnh cầu Ba Son (ga metro Ba Son ở ngay cạnh) chuyển từ nhận đúng sang bị từ chối với top-1 là Metro số 1.

Benchmark nhận diện V5.34 dùng 141 ảnh đã biết (107 ảnh của 50 địa danh cũ — đúng bộ ảnh của V5.29 —
và 34 ảnh của 12 địa danh mới) + 93 ảnh địa danh khác. Ngưỡng được hiệu chỉnh trên Validation.
Tập Test này đã tham gia chọn phiên bản: V5.30 quay lại cấu hình cũ và V5.35 bỏ các lớp mới sau khi
xem tỉ lệ nhận nhầm trên Test. Vì vậy đây là benchmark đã dùng trong phát triển; cần một tập Test
mới để đánh giá khách quan phiên bản cuối. Các số dưới đây được giữ theo phiên bản đã đo.

| Nhận diện ảnh (V5.39; trong ngoặc: V5.34–V5.38) | Cả 62 địa danh | 50 địa danh cũ | 12 địa danh mới |
|---|---|---|---|
| Tự nhận đúng | **0,745** [0,67–0,81] (0,695) | 0,776 [0,69–0,84] (0,729) | 0,647 [0,48–0,79] (0,588) |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý | **0,950** (0,950) | 0,953 | 0,941 |
| Top-5 | 0,972 | 0,981 | 0,941 |
| Nhận sai địa danh | 0,028 (0,028) | 0,037 | 0 |
| Câu hỏi nêu đúng tên → nhận đúng | 0,972 | 105/107 | 32/34 |
| Ảnh lạ bị nhận nhầm (chung) | **0,215** [0,14–0,31] (0,140) | | |
| Ảnh lạ + câu hỏi nêu tên ngẫu nhiên → nhận nhầm | 0,290 (0,237) | | |

V5.39 (12/10): người dùng muốn tự nhận đúng cao hơn. Bảng đánh đổi (ngưỡng chọn trên Validation, đo Test):
giới hạn FPR 0,10 → 0,695 / nhận nhầm 0,140 · 0,15 → 0,723 / 0,161 · 0,20 → 0,745 / 0,215 · 0,30 → 0,759 /
0,290 · 0,50 → 0,816 / 0,527; không từ chối gì → 0,858 (trần của mô hình) / 1,0. Muốn 0,80 phải để khoảng một
nửa ảnh lạ bị gọi sai tên, nên người dùng chọn FPR ≤ 0,20. Lựa chọn này có nhìn số Test (ghi rõ để không coi
0,745 là số chưa từng dùng). Ngưỡng hiệu chỉnh bằng chính `calibrate_recognition_thresholds.py --max-fpr 0.2`
trên đặc trưng đã lưu (giống hệt index — máy không nạp được PyTorch); chỉ đổi margin 0,0795 → 0,0604. Bản cũ:
`artifacts/archive/before_v539/` (từ 28/11 nằm trong bản lưu `HCM_TourVQA_luu_tru_cu.zip`, ngoài thư mục dự án).

So với V5.29 (50 địa danh) trên cùng 107 ảnh: tự nhận đúng 80 → 78 ảnh, ảnh lạ bị nhận nhầm 11 → 13/93 —
cái giá của việc thêm 12 lớp cạnh tranh, nằm trong sai số (khoảng tin cậy chồng nhau).

Thước đo hỏi đáp ít phụ thuộc kho hơn là **bộ độc lập gốc**: 196 câu do một trợ lý AI riêng (Claude, phiên con)
viết mù — không xem kho hỏi–đáp, metadata hay code — từ 19 nguồn web (vi.wikipedia 48/186 câu), khoá
(`frozen`, SHA-256 `86fe47cb…`) rồi chấm lần đầu trên mã V5.37. Bộ này đã được xem và dùng để sửa V5.37,
vì vậy lần chạy lại trên V5.40 dưới đây là số chẩn đoán, không còn là Test độc lập chưa thấy. Chấm tự động
theo từ khoá. Từ V5.40 bộ này được đo offline (`ALLOW_EXTERNAL_LOOKUP=0`, không gọi Wikipedia) để lặp lại được;
số ngày 12/10 (0,591 / 0,215 / 0,194) đo trên kho cũ và có mạng nên không so trực tiếp. Các số "trước" trong
bảng là cùng mã, cùng kho, cùng ngày, chỉ tắt kiểm chứng chéo.

| Hỏi đáp và đầu-cuối | Kết quả |
|---|---|
| Leave-one-out trên kho (không dùng bộ đánh giá): trả lời bịa khi kho không còn đáp án (958 câu) / độ phủ câu diễn đạt lại (598 câu) | **0,245** / 0,681 (trước: 0,706 / 0,756) |
| Bộ độc lập gốc, V5.40 offline, 186 câu trả lời được: đúng / từ chối / SAI | **0,586** / 0,237 / **0,177** (trước: 0,597 / 0,156 / 0,247) |
| Bộ độc lập, 10 câu kho không có: từ chối đúng / bịa câu trả lời | 8 / **2** (trước: 4 / 6) |
| Bộ độc lập gốc theo nhóm: 50 địa danh cũ / 12 địa danh mới — đúng | 88/150 / 21/36 |
| **Bộ độc lập thứ hai** (209 câu, viết mù 13/11, khoá 18/11, chấm một lần, V5.40 offline), 156 câu trả lời được: đúng / từ chối / SAI | **0,628** / 0,263 / **0,109** |
| Bộ thứ hai, riêng 59 câu hỏi sự kiện bộ gốc chưa hỏi: đúng / từ chối / SAI | **0,508** / 0,390 / 0,102 |
| Bộ thứ hai, 53 câu không nguồn công khai nào trả lời chắc: từ chối đúng / bịa câu trả lời | 46 / **7** |
| Tập giữ riêng 100 câu (Hit@1, 50 địa danh cũ) — đã dùng để sửa, lạc quan | **0,860** (trước: 0,890) |
| Tập phát triển 134 câu / tập paraphrase 212 câu — Hit@1 luồng web | 0,851 / **0,910** (trước: 0,881 / 0,962) |
| Hỏi–đáp thêm từ V5.29 (+302): 168 cặp (V5.34) + 86 (V5.35) + 48 (V5.36) — hỏi nguyên văn / câu tự diễn đạt lại | 168/168 + 86/86 + 48/48 / 21/24 + 4/5 + 5/8 (V5.39: 21/24 + 3/5 + 7/8) |
| Câu ngoài kho bị trả lời nhầm (14 câu × 62 địa danh) — đã dùng để sửa ở V5.37 | 0,12 % (1/868; trước: 3/868) |
| Đầu-cuối V5.40, 214 cặp từ 107 ảnh Test của 45 lớp cũ có câu giữ riêng: đúng / sai / không trả lời | **0,701** / 0,093 / 0,206 (V5.39: 0,724 / 0,107 / 0,168) |
| So với BLIP fine-tune (cùng 214 cặp; baseline V5.17): đúng | **0,701** so với 0,271 |
| Thời gian trả lời trên CPU (i5-11400H, đo V5.26) | 0,14–0,23 s |

Phạm vi đánh giá khác nhau: nhận diện có 62 lớp, nhưng chỉ 55 lớp có ảnh Test; tập giữ riêng QA có
100 câu của 50 lớp cũ. Đầu-cuối dùng 107 ảnh của 45 lớp cũ có ảnh Test và chưa chấm 34 ảnh Test
của 10 lớp mới. Bộ QA độc lập gốc có 196 câu, bao phủ cả 62 lớp, nhưng là đánh giá QA với địa danh
cho trước và đã được dùng trong phát triển; chưa có đánh giá đầu-cuối ảnh + câu hỏi cho các lớp mới.

Giới hạn hỏi đáp (bộ độc lập gốc, V5.40 offline): 35/196 câu vẫn bị trả lời sai mà tự tin (trước kiểm chứng
chéo: 52/196). Trong 35 câu đó, 12 câu là câu hỏi tên đường / địa chỉ được trả lời ở mức quận (chế độ offline),
13 câu từ tầng luật theo ý định, 5 câu từ tầng ngữ nghĩa. 2/10 câu kho không có vẫn bị trả lời (trước: 6/10), cả
hai từ tầng luật theo ý định — ví dụ "Quán cà phê trên Skydeck có bán bánh mì chay không?" vẫn nhận câu trả lời
"Saigon Skydeck…". Hai tầng luật chưa có bước kiểm chứng.

**Bộ độc lập thứ hai** (`vqa_dataset/data/metadata/qa_test_independent_v2.json`, SHA-256 `8007a692…` sau khi khoá):
209 câu cho cả 62 địa danh, do một phiên Claude riêng viết mù ngày 13/11 (chỉ đọc id và tên địa danh), đáp án lấy
từ nguồn web công khai, chủ yếu vi.wikipedia. Khoá ngày 18/11 rồi chấm đúng một lần trên mã V5.40, chưa sửa gì theo
bộ này. Chấm tự động theo từ khoá rồi soát tay: 23 câu bị chấm sai đều sai thật; trong các câu chấm đúng, 1 câu
đổi sang sai (j018: câu trả lời mở
đầu bằng mốc chợ hoa 1960/2004, năm khánh thành 2015 chỉ nằm ở phần mô tả). Nhóm câu định nghĩa trước khi chấm:
89 câu hỏi lại đúng sự kiện của bộ gốc (đúng 64 / từ chối 14 / sai 11), 8 câu cùng chủ đề (4 / 4 / 0), 59 câu sự
kiện mới (30 / 23 / 6) — nhóm cuối là số khách quan nhất cho hỏi đáp. Trong 17 câu sai: 5 câu nhận câu trả lời vị
trí ở mức quận (3 câu hỏi địa chỉ, 2 câu bị định tuyến nhầm sang vị trí), 4 câu hỏi tên cũ / tên gọi khác nhận câu
"Đây là …", 2 câu từ tầng ngữ nghĩa, 6 câu từ tầng luật. 7 câu không có nguồn vẫn bị trả lời: 2 từ tầng ngữ nghĩa,
5 từ tầng luật và thông tin thực tế (ví dụ "Hôm nay mấy giờ cho hươu cao cổ ăn?" nhận giờ mở cửa Thảo Cầm Viên).
Kết quả: `artifacts/independent_qa_v2_eval.json`, `artifacts/independent_qa_v2_results.csv`. Bộ này nay cũng đã
được xem; sửa hệ thống theo các lỗi trên thì lần đo sau cần bộ mới. V5.41 đã sửa bốn nhóm lỗi trên; chạy lại trên
bản chốt V5.45 (25/11, `--set v2 --tag V545`, tệp `*_V545`) cho 0,712 / 0,224 / 0,064 và 6/53 câu bịa — chỉ là số chẩn
đoán, lạc quan, vì các sửa lỗi được thiết kế sau khi xem bộ này và kho V5.43–V5.45 có thêm dữ kiện từ cùng nguồn
Wikipedia. Số khách quan của bộ thứ hai vẫn là lần chấm V5.40 ở trên.

Giới hạn nhận diện: tự nhận đúng không vượt quá khoảng 0,89 (trần của mô hình trên Validation); lỗi còn lại tập
trung ở các chùa, hội quán trông giống nhau và địa danh có ít ảnh mẫu. Địa danh mới: Caravelle chỉ có 7 ảnh,
Nhị Phủ 13 (Commons hết ảnh dùng được); Đền Trần Hưng Đạo và Lê Thị Riêng không có ảnh Test vì gần như mọi
ảnh cùng một người chụp; công viên (Tao Đàn 1/4) khó nhận vì ảnh ít đặc trưng. V5.37 sửa các lỗi hỏi đáp
đã thấy trên tập giữ riêng / phát triển / câu ngoài kho ("khách sạn giá rẻ" khớp nhầm 3 khách sạn mới,
"miễn vé" vào Ga Sài Gòn, "Vườn thú này có từ năm nào?" trả năm đổi tên…) — vì thế số trên các tập đó từ
V5.37 là lạc quan, số trung thực là bộ độc lập. Thử thêm 6
địa danh (trường Lê Hồng Phong, Lê Quý Đôn, cầu Chữ Y, địa đạo Phú Thọ Hòa, bệnh viện Chợ Rẫy, khách sạn Grand)
nhưng không dùng: chỉ 3–12 ảnh mỗi nơi, làm ảnh lạ bị nhận nhầm vượt 0,15 (dữ liệu lưu sẵn để nạp lại).
Thử thêm 3 cách chấm điểm lại không cần huấn luyện (`compare_rerank.py`, 05/11): mở rộng truy vấn (QE), làm mượt
cơ sở ảnh (DBA), kNN + điểm trung bình lớp (prototype), mỗi cách hiệu chỉnh ngưỡng lại trên Validation. Không cách
nào hơn bản hiện tại trên Validation (tốt nhất DBA k=2 hoà 0,744; QE 0,589–0,738; prototype 0,708–0,732), nên giữ
nguyên; Test cũ / Test mới chỉ để báo cáo (`artifacts/rerank_comparison.json`).

## Kiểm chứng chéo cho hỏi đáp (V5.40)

**Vấn đề.** Khi kho thiếu đúng dữ kiện được hỏi, tầng tìm kiếm ngữ nghĩa vẫn trả lời bằng một dữ kiện lân cận của
cùng địa danh: điểm cosine không tách được "cùng một câu hỏi" với "câu hỏi khác về cùng địa danh". Đo bằng
chính kho, không dùng bộ đánh giá nào (`scripts/calibrate_qa_abstention.py`, leave-one-out trên 605 cặp):

- bỏ hẳn một cặp hỏi–đáp rồi hỏi các câu hỏi của nó: 958 câu mà kho không còn đáp án; trả lời bằng nội dung khác
  là trả lời bịa;
- bỏ riêng một cách hỏi phụ rồi hỏi đúng câu đó: 598 câu diễn đạt lại; trả về đúng cặp gốc là đúng.

Trước V5.40 hệ thống trả lời bịa 70,6% số câu kho không còn đáp án, và 79% số câu bịa đến từ tầng ngữ nghĩa.

**Luật mới.** Tầng ngữ nghĩa bị bác khi dòng kho được chọn (a) lạc đề: nhắc tới dưới 20% từ khoá của câu hỏi và
có từ 2 từ khoá trở lên không được nhắc (từ khoá = bỏ hư từ, từ để hỏi, tên địa danh); hoặc (b) không nổi trội:
hơn dòng đứng nhì dưới 0,10 cosine và không cách hỏi nào của nó có từ 50% từ khoá nằm trong câu hỏi. Câu hỏi nhận
diện ("đây là … nào?") được miễn. Câu trả lời của tầng khớp từ khoá phải có cosine ≥ 0,65 với một cách hỏi của
dòng kho; câu gõ không dấu bỏ qua bước này vì mô hình câu cho cosine rất thấp với chữ không dấu.

**Chọn ngưỡng.** Với mỗi mức giới hạn tỉ lệ trả lời bịa, script lấy bộ ngưỡng có độ phủ câu diễn đạt lại cao nhất.
Ba cột đầu đo trên các câu thử leave-one-out; ước lượng chéo 5 phần theo địa danh cho số gần như trùng.

| Giới hạn bịa | Bịa | Phủ | Sai trên câu diễn đạt lại | Giữ riêng 100 | Phát triển 134 | Paraphrase 212 | Độc lập 186 | Bịa / 10 câu ngoài kho |
|---|---|---|---|---|---|---|---|---|
| không kiểm chứng (V5.39) | 0,706 | 0,756 | 0,211 | 89 / 8 / 3 | 118 / 13 / 3 | 204 / 6 / 2 | 111 / 46 / 29 | 6 |
| ≤ 0,30 | 0,299 | 0,692 | 0,094 | 82 / 6 / 12 | 113 / 4 / 17 | 180 / 2 / 30 | 109 / 31 / 46 | 2 |
| **≤ 0,25 (đang dùng)** | **0,245** | **0,681** | **0,074** | **86 / 6 / 8** | **114 / 6 / 14** | **193 / 3 / 16** | **109 / 33 / 44** | **2** |
| ≤ 0,20 | 0,197 | 0,664 | 0,064 | 80 / 6 / 14 | 113 / 3 / 18 | 176 / 2 / 34 | 108 / 31 / 47 | 2 |
| ≤ 0,15 | 0,149 | 0,634 | 0,048 | 76 / 5 / 19 | 108 / 2 / 24 | 169 / 2 / 41 | 102 / 29 / 55 | 2 |
| ≤ 0,10 | 0,096 | 0,567 | 0,025 | 71 / 3 / 26 | 100 / 2 / 32 | 149 / 2 / 61 | 99 / 29 / 58 | 2 |

Các cột bộ câu hỏi ghi đúng / sai / từ chối, đo offline. Cùng các câu thử leave-one-out nhưng gõ không dấu: bịa
0,282 → 0,164, phủ 0,580 → 0,570.

Quy tắc đặt ra trước khi đo là giới hạn 0,20 (cùng mức với giới hạn nhận nhầm ảnh lạ). Sau khi so các mức trên
ba bộ phát triển, mức đang dùng là **0,25**: so với 0,20, nó giữ thêm 6 câu đúng trên tập giữ riêng và 17 câu trên
tập paraphrase, đổi lại bịa thêm 4,8 điểm phần trăm trên câu thử leave-one-out. Quyết định này có nhìn ba bộ phát
triển; bộ độc lập không dùng để quyết định (hai mức cho kết quả gần như nhau trên bộ đó). Đổi mức: đặt
`QA_SEM_SUPPORT_MIN`, `QA_SEM_UNSUPPORTED_MIN`, `QA_SEM_MARGIN_MIN`, `QA_SEM_KEY_SUPPORT_MIN`,
`QA_LEX_SEMANTIC_MIN` theo `artifacts/qa_abstention_calibration.json` (mục `tradeoff`), hoặc sửa mặc định trong
`hcm_tourvqa/local_qa.py`, rồi chạy lại `run_pipeline.py`.

**Cái giá.** Hit@1 trên ba bộ cũ giảm 3–5 điểm và đầu-cuối giảm 2,3 điểm (0,724 → 0,701), vì một số câu diễn đạt
bằng từ đồng nghĩa ("đi vào hoạt động" so với "thành lập") bị coi là lạc đề. Ba bộ này từng được dùng để viết cách
hỏi phụ cho kho nên tầng ngữ nghĩa trả lời đúng chúng nhiều hơn hẳn so với câu hỏi chưa thấy; trên bộ độc lập luật
mới bớt 13 câu sai và mất 2 câu đúng.

**Còn lại.** Tỉ lệ bịa 0,245 trên câu thử gồm: tầng ngữ nghĩa 0,115, tầng khớp từ khoá 0,077, tầng luật theo ý định
0,038, mô tả địa danh 0,014. Hai tầng luật chưa có bước kiểm chứng tương tự.

## Tập Test mới (ảnh ngoài dataset)

Tập Test hiện tại đã dùng khi chọn phiên bản nên số ở trên là lạc quan. Tập Test mới (03/11/2026) gồm ảnh chưa
từng đưa vào dự án, đo bằng đúng mô hình và ngưỡng của web, không hiệu chỉnh gì trên tập này.

Cách lấy ảnh (quy tắc cố định trước khi chạy mô hình, `scripts/collect_new_test_web.py`):

1. Flickr CC qua Openverse: truy vấn tên tiếng Anh, rồi tên tiếng Việt không dấu và tên gọi khác; tiêu đề/tag phải
   chứa tên địa danh; mỗi tác giả 1 ảnh; cạnh ngắn ≥ 500 px; tối đa 3 ảnh mỗi nơi.
2. Trang chính thức của địa danh (`--official`, 14 trang: bảo tàng, khu du lịch, khách sạn...): ảnh theo thứ tự trên
   trang, tôn trọng robots.txt; ảnh không có giấy phép mở nên chỉ dùng đo trên máy, không phát tán.
3. Loại ảnh trùng / gần trùng dataset (dHash lệch ≤ 4, cùng quy tắc `audit_duplicates.py`).
4. Kiểm nhãn bằng mắt trước khi chạy mô hình: giữ ngoại thất, kết cấu hoặc nội thất đặc trưng của chính địa danh;
   loại cận cảnh đồ vật/hiện vật/con vật, ảnh mà đối tượng chính là người hay công trình khác, tranh vẽ, bìa sách,
   ảnh quảng cáo. Lý do từng ảnh bị loại ghi ở `artifacts/new_test_sources.jsonl` (trường `label_check`,
   `removed_reason`); 81/169 ảnh tải về bị loại, nhiều nhất vì sai đối tượng (vd. "Crescent Lake" ra hồ ở Mỹ).

```bash
python scripts/collect_new_test_web.py --keep-awake              # Openverse
python scripts/collect_new_test_web.py --keep-awake --official   # trang chính thức
python scripts/evaluate_new_test.py                              # ghi artifacts/benchmark_new_test.json
```

Kết quả (79 ảnh, 33/62 địa danh; 67 ảnh Flickr, 12 ảnh trang chính thức; 0 ảnh trùng dataset):

| Chỉ số | Tập Test mới | Tập Test cũ (đã dùng chọn phiên bản) |
|---|---|---|
| Tự nhận đúng | **0,633** [0,52–0,73] (50/79) | 0,745 |
| Nhận sai địa danh | **0,101** [0,05–0,19] (8/79) | 0,028 |
| Từ chối, đưa gợi ý | 0,266 (21/79) | 0,227 |
| Tự nhận đúng hoặc đúng trong 5 gợi ý | 0,861 (68/79) | 0,950 |
| Top-5 | 0,949 (75/79) | 0,972 |

- Số trên tập mới thấp hơn tập cũ, nhất là tỉ lệ nhận sai (gấp khoảng 3 lần): ngưỡng hiệu chỉnh trên dữ liệu
  Commons chưa đủ an toàn với ảnh Flickr / ảnh quảng bá. Đây là con số nên dùng khi nói về độ chính xác thật.
- 3/8 lần nhận sai là ảnh có địa danh khác cùng khung: phố đi bộ Nguyễn Huệ nhìn về Trụ sở UBND (2 ảnh), Cầu Ánh
  Sao chụp từ trên cao cùng Hồ Bán Nguyệt. Còn lại: nhầm giữa các nhà thờ (Tân Định → Cha Tam, Đức Bà), Tao Đàn →
  Thảo Cầm Viên, Hồ Con Rùa chụp từ trên cao → Nguyễn Huệ, ảnh đêm Caravelle giữa nhiều toà cao tầng → Landmark 81.
- Ảnh trang chính thức khó hơn (5/12 tự nhận đúng) vì chủ yếu là công viên giải trí và góc ít gặp.
- Giới hạn: n nhỏ (khoảng tin cậy rộng), 29 địa danh chưa có ảnh (chùa, hội quán, phố nhỏ ít ảnh CC), nhãn do
  người làm đồ án tự kiểm. Chưa có ảnh `_unknown/`, nên tỉ lệ nhận nhầm ảnh lạ vẫn lấy từ tập unknown cũ (0,215).
- Thư mục `new_test/` không vào git và không vào ZIP; chỉ nộp nguồn ảnh và file kết quả. Đã đo thì không sửa mô
  hình theo kết quả rồi đo lại trên cùng ảnh, muốn đo lần sau cần ảnh mới.

## Tái lập số liệu

```bash
python run_pipeline.py                  # toàn bộ số liệu ở trên, offline, khoảng 5 phút
python run_pipeline.py --summary-only   # chỉ in lại bảng tóm tắt
python scripts/evaluate_independent_qa.py --summary   # bảng của bộ độc lập (từ CSV đã chấm)
python scripts/evaluate_independent_qa.py --set v2 --summary   # bảng của bộ độc lập thứ hai
python scripts/calibrate_qa_abstention.py             # hiệu chỉnh ngưỡng từ chối của hỏi đáp trên kho, khoảng 2 phút
python scripts/build_image_qa_dataset.py              # dựng lại bộ (ảnh, câu hỏi, đáp án) tiếng Việt và tiếng Anh
python scripts/calibrate_english_qa.py                # hiệu chỉnh ngưỡng nhánh hỏi đáp tiếng Anh, khoảng 1 phút
python scripts/evaluate_english_qa.py                 # đo nhánh tiếng Anh (bộ giữ riêng, ngoài kho, đầu-cuối)
python scripts/make_submission.py       # cập nhật ../project_WEB_50_LANDMARKS_V5_6_FIXED.zip
python scripts/make_submission.py --dry-run  # xem thành phần/kích thước trước khi đóng gói
python scripts/make_submission.py --output <đường dẫn>.zip  # ghi ra đường dẫn chỉ định
python scripts/make_submission.py --mode source --dry-run  # chỉ mã, metadata và kết quả nhỏ
python scripts/make_submission.py --khoa 52300187_52300236 --attach kehoach.pdf --attach "baocao - turnitin.pdf"  # mẫu nộp của khoa
```

Mặc định cập nhật ZIP gốc cạnh thư mục dự án, không tạo thư mục `ban_nop` hoặc ZIP theo phiên bản.
Script ghi file tạm, kiểm tra đạt rồi mới thay ZIP gốc. `--out <thư mục>` chọn thư mục khác;
`--mode source` dùng tên `project_WEB_50_LANDMARKS_V5_6_FIXED_source.zip`.

Phiên bản ghi ở file `VERSION` (hiện ở `/api/health` và đầu bảng `run_pipeline.py`). Bản nộp không kèm 58 ảnh
báo chí giấy phép "chỉ nghiên cứu nội bộ" (danh sách: `vqa_dataset/data/metadata/research_only_excluded.json`):
web vẫn chạy như bản đã đo vì index đã chứa đặc trưng của chúng, còn `run_pipeline.py` sẽ dừng và giải thích
thay vì âm thầm chia lại tập.

Lệnh `--summary-only` hiển thị kết quả đã lưu và phạm vi từng bộ đo, không chạy lại mô hình. Bộ QA độc lập
gốc đã được chạy lại trên V5.40 để chẩn đoán nhưng không còn là Test chưa thấy. Bộ độc lập thứ hai đã chấm một
lần trên V5.40 (18/11); nếu tối ưu QA theo kết quả đó thì cần một bộ độc lập mới để đo lại.

Quy trình hiệu chỉnh ngưỡng dùng Validation; Validation nằm trong index nên được chấm chéo 5 phần.
Các quyết định đã dựa trên Test và giới hạn của từng bộ đo được ghi trong `docs/NHAT_KY_PHAT_TRIEN.md`.
Bản nộp gồm gì và cách chạy: mục "Chạy từ bản nộp (ZIP)" ở trên. Chi tiết tối ưu và đóng gói:
`docs/TOI_UU_V5_38.md`.

## Cấu trúc thư mục

```
start_ai.py                    chạy web: kiểm tra image index rồi bật máy chủ (lệnh dùng hằng ngày)
run_pipeline.py                tái lập toàn bộ số liệu bằng một lệnh
hcm_tourvqa/                   mã nguồn chính (gói Python)
├── web_app.py                 máy chủ Flask: trả giao diện web/ và các API /api/*
├── ai_engine.py               luồng xử lý chính analyze(): nhận diện → hỏi đáp / nhánh ảnh lạ; OCR, GPS, tên trong câu hỏi
├── project_data.py            đường dẫn, kiểu dữ liệu, danh sách địa danh và kho hỏi–đáp dùng chung
├── image_recognition.py       nạp CLIP / DINOv2, trích đặc trưng, tra image index, bộ đệm đặc trưng
├── local_qa.py                hỏi đáp trên kho cục bộ: tìm kiếm ngữ nghĩa (MiniLM), ngày tháng, số đo
├── recognition_core.py        luật quyết định nhận diện tập mở, hiệu chỉnh ngưỡng
├── fast_qa_engine.py          hỏi đáp theo ý định câu hỏi; câu "Đây là đâu?" dùng câu mở đầu vi.wikipedia (wiki_lead)
├── english_qa.py              hỏi đáp tiếng Anh trên kho đã dịch (V5.47)
├── general_knowledge_engine.py  thông tin tham quan, Wikipedia
├── open_world_engine.py       mô hình thị giác–ngôn ngữ cho ảnh chưa nhận ra
└── visual_qa.py               câu hỏi về chi tiết nhìn thấy trong ảnh
web/                           giao diện: index.html, style.css, app.js, samples/ (ảnh mẫu) — mở thẳng hoặc qua máy chủ
scripts/                       dữ liệu, nhận diện, đánh giá, đóng gói (bảng bên dưới)
tests/                         kiểm thử Python (python -m unittest discover -s tests) và giao diện (node tests/test_frontend.cjs)
vqa_dataset/data/              ảnh (images/, unknown_*/, background/) + metadata/ (địa danh, hỏi đáp, split)
artifacts/                     image index, ngưỡng, DINOv2 fine-tune (Git LFS), kết quả đo, cache; log người dùng (không lên Git, không vào ZIP)
baseline_blip/                 mô hình đối chứng BLIP-VQA (giai đoạn 1)
docs/                          báo cáo đồ án (.docx / .pdf, Chương 1–6), nhật ký phát triển V5.7 → V5.50, ghi chú tối ưu
archive/                       tài liệu, script cũ (chỉ trong thư mục dự án, KHÔNG kèm ZIP; không cần để chạy)
requirements.txt               thư viện tối thiểu · requirements-lock.txt: đúng phiên bản đã đo · requirements-ocr.txt: tuỳ chọn OCR
Dockerfile, VERSION            đóng gói Docker (cổng 7860) · số phiên bản (hiện ở /api/health)
```

Đường dẫn dữ liệu (`vqa_dataset/data/...`, `artifacts/...`) được giữ cố định vì metadata, image index và cache đặc
trưng ghi sẵn các đường dẫn này. Mã trong `hcm_tourvqa/` import lẫn nhau theo gói (`from .ai_engine import ...`);
script và kiểm thử dùng `from hcm_tourvqa import ai_engine`. `ai_engine` xuất lại tên của `project_data`,
`image_recognition` và `local_qa` nên lời gọi cũ `ai_engine.<tên>` vẫn chạy; riêng khi thay (patch) một hàm hay
hằng số trong kiểm thử thì phải thay ở module chứa nó. Các script đánh giá hỏi đáp dừng ngay nếu tầng tìm kiếm
ngữ nghĩa không nạp được (ví dụ PyTorch bị Smart App Control chặn), thay vì ghi số liệu thiếu tầng này.

| Nhóm | Script trong `scripts/` |
|---|---|
| Dữ liệu | `collect_commons_category`, `collect_web_images`, `collect_background`, `collect_unknown_test`, `collect_new_test_web`, `fetch_wiki_sources`, `add_landmarks_v534`, `split_dataset`, `audit_duplicates`, `check_dataset_balance`, `build_image_qa_dataset` |
| Nhận diện | `prepare_experiment` (chạy cả chuỗi), `build_image_index`, `calibrate_recognition_thresholds`, `finetune_dino`, `recog_common`, `compare_backbones`, `compare_recognition_heads`, `compare_rerank`, `compare_quantized`, `ablation_open_set` |
| Hỏi đáp | `calibrate_qa_abstention` (ngưỡng kiểm chứng chéo, leave-one-out trên kho), `calibrate_english_qa` (nhánh tiếng Anh) |
| Đánh giá | `evaluate_landmark_50`, `evaluate_question_mention`, `evaluate_qa_retrieval`, `test_paraphrases`, `check_new_landmarks_qa`, `evaluate_end_to_end`, `evaluate_independent_qa`, `evaluate_new_test`, `evaluate_english_qa` |
| Đóng gói | `make_submission` |
