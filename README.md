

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
từ 10/2026 cần gói PRO. Cách miễn phí đang dùng: chạy web trên máy này rồi mở đường hầm Cloudflare:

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

ZIP tạo bằng `scripts/make_submission.py` (`../project_WEB_50_LANDMARKS_V5_6_FIXED.zip`, phiên bản ở file `VERSION` và
`/api/health`); giải nén ra thư mục `HCM_TourVQA_<VERSION>/`. Cài và chạy như mục trên, khác ở mấy điểm:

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

Mã hiện tại: **V5.39** = V5.38 (bộ đệm vector cho câu hỏi tiếp theo cùng ảnh, kiểm tra sự kiện/đối tượng
trong QA, sửa xử lý GPS, nguồn Wikipedia, đổi ảnh trên web) + ngưỡng nhận diện nới ra (FPR Validation ≤ 0,20).
Toàn bộ pipeline nhận diện, hỏi–đáp và đầu-cuối đã đo lại trên V5.39 ngày 12/10/2026. Kiểm thử và giới hạn:
`docs/TOI_UU_V5_38.md`.

| Tầng | Cách làm |
|---|---|
| Địa danh | 62 địa danh TP.HCM (V5.34 thêm 12: Đền Trần Hưng Đạo, Tao Đàn, chùa Giác Viên, Lê Thị Riêng, chùa Phụng Sơn, Continental, Rex, Hội quán Nhị Phủ, Ga Sài Gòn, Caravelle, kênh Nhiêu Lộc – Thị Nghè, Rừng Sác Cần Giờ) |
| Nhận diện ảnh (tập mở) | CLIP ViT-B/32 + DINOv2-small đã fine-tune, so kNN với 1.301 ảnh mẫu (gồm lớp nền 271 ảnh công trình khác) + điểm zero-shot; ngưỡng hiệu chỉnh trên Validation để từ chối ảnh lạ |
| Tên trong câu hỏi | Câu hỏi nêu tên địa danh (hoặc bấm nút gợi ý) giúp nhận ra ảnh chưa đủ rõ |
| Hỏi đáp | Luật theo ý định câu hỏi → thông tin thực tế đã xác minh (giờ mở cửa, giá vé) → tìm kiếm ngữ nghĩa (MiniLM) trên 605 cặp hỏi–đáp → Wikipedia tiếng Việt khi bật mạng |
| Ảnh chưa nhận ra | Trả lời ngay kèm 5 gợi ý "Có phải … ?"; mô tả ảnh bằng VLM chỉ bật khi có GPU |
| Web | Tiếng Việt, dùng được trên điện thoại (chụp ảnh trực tiếp), hỏi nhiều câu về cùng một ảnh; 8 ảnh mẫu nằm dưới phần hỏi đáp (điện thoại vuốt ngang), bấm để nạp ảnh rồi tự đặt câu hỏi (ảnh tập Test, giấy phép mở — nguồn trong mục chữ nhỏ "Nguồn ảnh" cạnh tiêu đề phần ảnh mẫu) |

Baseline giai đoạn 1: BLIP-VQA fine-tune (`baseline_blip/`, xem `baseline_blip/README.md`).

## Kết quả đã đo (V5.39)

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
`artifacts/archive/before_v539/`.

So với V5.29 (50 địa danh) trên cùng 107 ảnh: tự nhận đúng 80 → 78 ảnh, ảnh lạ bị nhận nhầm 11 → 13/93 —
cái giá của việc thêm 12 lớp cạnh tranh, nằm trong sai số (khoảng tin cậy chồng nhau).

Thước đo hỏi đáp ít phụ thuộc kho hơn là **bộ độc lập gốc**: 196 câu do một trợ lý AI riêng (Claude, phiên con)
viết mù — không xem kho hỏi–đáp, metadata hay code — từ 19 nguồn web (vi.wikipedia 48/186 câu), khoá
(`frozen`, SHA-256 `86fe47cb…`) rồi chấm lần đầu trên mã V5.37. Bộ này đã được xem và dùng để sửa V5.37,
vì vậy lần chạy lại trên V5.39 dưới đây là số chẩn đoán, không còn là Test độc lập chưa thấy. Chấm tự động
theo từ khoá; số V5.37 trước đây có soát tay 3 dòng.

| Hỏi đáp và đầu-cuối | Kết quả |
|---|---|
| Bộ độc lập gốc chạy lại trên V5.39, 186 câu trả lời được: đúng / từ chối / SAI | **0,591** / 0,215 / **0,194** (tự động; V5.37 tự động: 0,608 / 0,172 / 0,220) |
| Bộ độc lập, 10 câu kho không có: từ chối đúng / bịa câu trả lời | 4 / **6** |
| Bộ độc lập gốc theo nhóm: 50 địa danh cũ / 12 địa danh mới — đúng | 88/150 / 22/36 |
| Tập giữ riêng 100 câu (Hit@1, 50 địa danh cũ) — đã dùng để sửa, lạc quan | **0,890** (trước 03/11: 0,880; V5.37: 0,860) |
| Tập phát triển 134 câu / tập paraphrase 212 câu — Hit@1 luồng web | 0,881 / **0,962** (trước 21/10: 0,873 / 0,962) |
| Hỏi–đáp thêm từ V5.29 (+302): 168 cặp (V5.34) + 86 (V5.35) + 48 (V5.36) — hỏi nguyên văn / câu tự diễn đạt lại | 168/168 + 86/86 + 48/48 / 21/24 + 3/5 + 7/8 |
| Câu ngoài kho bị trả lời nhầm (14 câu × 62 địa danh) — đã dùng để sửa ở V5.37 | 0,35 % (3/868; V5.36: 11/868) |
| Đầu-cuối V5.39, 214 cặp từ 107 ảnh Test của 45 lớp cũ có câu giữ riêng: đúng / sai / không trả lời | **0,724** / 0,107 / 0,168 (trước 03/11: 0,710 / 0,121 / 0,168; trước 21/10: 0,710 / 0,131 / 0,159) |
| So với BLIP fine-tune (cùng 214 cặp; baseline V5.17): đúng | **0,724** so với 0,271 |
| Thời gian trả lời trên CPU (i5-11400H, đo V5.26) | 0,14–0,23 s |

Phạm vi đánh giá khác nhau: nhận diện có 62 lớp, nhưng chỉ 55 lớp có ảnh Test; tập giữ riêng QA có
100 câu của 50 lớp cũ. Đầu-cuối dùng 107 ảnh của 45 lớp cũ có ảnh Test và chưa chấm 34 ảnh Test
của 10 lớp mới. Bộ QA độc lập gốc có 196 câu, bao phủ cả 62 lớp, nhưng là đánh giá QA với địa danh
cho trước và đã được dùng trong phát triển; chưa có đánh giá đầu-cuối ảnh + câu hỏi cho các lớp mới.

Giới hạn hỏi đáp (bộ độc lập gốc chạy lại V5.39): 42/196 câu bị trả lời sai mà vẫn tự tin; 6/10 câu kho
không có (sạc xe điện, cơm chay, thuê thảm picnic…) vẫn bị trả lời bằng dữ kiện không liên quan. Muốn có số
khách quan cho phiên bản tiếp theo cần một bộ độc lập mới, vì bộ này đã được dùng trong phát triển.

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
python scripts/make_submission.py       # cập nhật ../project_WEB_50_LANDMARKS_V5_6_FIXED.zip
python scripts/make_submission.py --dry-run  # xem thành phần/kích thước trước khi đóng gói
python scripts/make_submission.py --output <đường dẫn>.zip  # ghi ra đường dẫn chỉ định
python scripts/make_submission.py --mode source --dry-run  # chỉ mã, metadata và kết quả nhỏ
```

Mặc định cập nhật ZIP gốc cạnh thư mục dự án, không tạo thư mục `ban_nop` hoặc ZIP theo phiên bản.
Script ghi file tạm, kiểm tra đạt rồi mới thay ZIP gốc. `--out <thư mục>` chọn thư mục khác;
`--mode source` dùng tên `project_WEB_50_LANDMARKS_V5_6_FIXED_source.zip`.

Phiên bản ghi ở file `VERSION` (hiện ở `/api/health` và đầu bảng `run_pipeline.py`). Bản nộp không kèm 58 ảnh
báo chí giấy phép "chỉ nghiên cứu nội bộ" (danh sách: `vqa_dataset/data/metadata/research_only_excluded.json`):
web vẫn chạy như bản đã đo vì index đã chứa đặc trưng của chúng, còn `run_pipeline.py` sẽ dừng và giải thích
thay vì âm thầm chia lại tập.

Lệnh `--summary-only` hiển thị kết quả đã lưu và phạm vi từng bộ đo, không chạy lại mô hình. Bộ QA độc lập
gốc đã được chạy lại trên V5.39 để chẩn đoán nhưng không còn là Test chưa thấy; cần tạo bộ độc lập mới trước
khi tối ưu QA tiếp.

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
├── ai_engine.py               luồng xử lý: chuẩn bị ảnh → nhận diện → hỏi đáp
├── recognition_core.py        luật quyết định nhận diện tập mở, hiệu chỉnh ngưỡng
├── fast_qa_engine.py          hỏi đáp theo ý định câu hỏi
├── general_knowledge_engine.py  thông tin tham quan, Wikipedia
├── open_world_engine.py       mô hình thị giác–ngôn ngữ cho ảnh chưa nhận ra
└── visual_qa.py               câu hỏi về chi tiết nhìn thấy trong ảnh
web/                           giao diện: index.html, style.css, app.js, samples/ (ảnh mẫu) — mở thẳng hoặc qua máy chủ
scripts/                       dữ liệu, nhận diện, đánh giá, đóng gói (bảng bên dưới)
tests/                         kiểm thử Python (python -m unittest discover -s tests) và giao diện (node tests/test_frontend.cjs)
vqa_dataset/data/              ảnh (images/, unknown_*/, background/) + metadata/ (địa danh, hỏi đáp, split)
artifacts/                     image index, ngưỡng, DINOv2 fine-tune, kết quả đo, cache; log người dùng (không lên Git, không vào ZIP)
baseline_blip/                 mô hình đối chứng BLIP-VQA (giai đoạn 1)
docs/                          báo cáo đồ án (.docx, Chương 1–6), nhật ký phát triển V5.7 → V5.39, ghi chú tối ưu
archive/                       tài liệu, script cũ (chỉ trong thư mục dự án, KHÔNG kèm ZIP; không cần để chạy)
requirements.txt               thư viện tối thiểu · requirements-lock.txt: đúng phiên bản đã đo · requirements-ocr.txt: tuỳ chọn OCR
Dockerfile, VERSION            đóng gói Docker (cổng 7860) · số phiên bản (hiện ở /api/health)
```

Đường dẫn dữ liệu (`vqa_dataset/data/...`, `artifacts/...`) được giữ cố định vì metadata, image index và cache đặc
trưng ghi sẵn các đường dẫn này. Mã trong `hcm_tourvqa/` import lẫn nhau theo gói (`from .ai_engine import ...`);
script và kiểm thử dùng `from hcm_tourvqa import ai_engine`.

| Nhóm | Script trong `scripts/` |
|---|---|
| Dữ liệu | `collect_commons_category`, `collect_web_images`, `collect_background`, `collect_unknown_test`, `collect_new_test_web`, `fetch_wiki_sources`, `add_landmarks_v534`, `split_dataset`, `audit_duplicates`, `check_dataset_balance` |
| Nhận diện | `prepare_experiment` (chạy cả chuỗi), `build_image_index`, `calibrate_recognition_thresholds`, `finetune_dino`, `recog_common`, `compare_backbones`, `compare_recognition_heads`, `compare_rerank`, `compare_quantized`, `ablation_open_set` |
| Đánh giá | `evaluate_landmark_50`, `evaluate_question_mention`, `evaluate_qa_retrieval`, `test_paraphrases`, `check_new_landmarks_qa`, `evaluate_end_to_end`, `evaluate_independent_qa`, `evaluate_new_test` |
| Đóng gói | `make_submission` |
