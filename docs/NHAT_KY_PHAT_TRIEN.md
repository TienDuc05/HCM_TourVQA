> **Nhật ký phát triển đầy đủ (V5.7 → V5.45)** — trước đây là README.md. Bản tóm tắt hiện hành: `README.md` ở thư mục gốc. Các đường dẫn tới file đã chuyển vào `archive/` đã được cập nhật. Lưu ý: `archive/` và `artifacts/archive/` chỉ có trong thư mục dự án, bản ZIP nộp KHÔNG kèm — các đường dẫn đó trong nhật ký là để tra lịch sử.

# HCM TourVQA — Hệ thống hỏi đáp trực quan cho du lịch TP.HCM

Đồ án tốt nghiệp — TS. Trần Thanh Phước hướng dẫn. Hệ thống VQA (Visual
Question Answering) tiếng Việt cho 50 địa danh du lịch TP.HCM, kết hợp
CV (CLIP) + NLP (RAG/rule-based QA) + VLM dự phòng cho ảnh ngoài dataset.

**File này là điểm bắt đầu duy nhất** — đọc file này trước, các
`README_*.md` khác là tài liệu chi tiết/lịch sử phát triển từng giai
đoạn, không bắt buộc đọc hết.

## Chạy nhanh

```bash
python -m venv .venv                                   # Python 3.12
.venv\Scripts\python.exe -m pip install -r requirements_lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe start_ai.py                   # hoặc: .venv\Scripts\python.exe web_app.py
```

Mở `http://127.0.0.1:5000` (web nạp sẵn mô hình khi khởi động, ~15–20 s). `requirements_lock.txt` =
đúng phiên bản đã đo mọi số liệu (tái lập từng bit); `requirements_web.txt` = phiên bản tối thiểu
(cần cả `torchvision`: transformers 5.x xử lý ảnh bằng nó). Mô hình nằm trong `.hf_home/` của dự án
(CLIP ViT-B/32, MiniLM cho RAG, SmolVLM-500M, DINOv2-small gốc; DINOv2 đã fine-tune ở
`artifacts/dinov2_ft/`): khi thư mục này có sẵn, web và pipeline tự chạy OFFLINE, không cần đặt biến
môi trường; thiếu thì lần đầu cần mạng để tải. Không cần GPU.

**Tái lập TOÀN BỘ số liệu hiện hành bằng 1 lệnh** (V5.23, offline, ~10–15 phút trên CPU):

```bash
python run_pipeline.py              # thêm --with-blip để đo lại baseline BLIP (cần .venv_gpu + GPU)
python run_pipeline.py --summary-only   # chỉ in lại bảng số liệu từ kết quả đã có (vài giây)
```

Lần lượt: kiểm tra ảnh trùng / rò rỉ (có vấn đề thì dừng) → nhận diện (giữ split, hiệu chỉnh trên
Validation, đo Test) → tên địa danh trong câu hỏi → hỏi đáp (tập giữ riêng, tập phát triển, tập 212
câu, câu ngoài kho) → kiểm thử hồi quy → đầu-cuối; in bảng tóm tắt và ghi
`artifacts/pipeline_summary.json`, log từng bước ở `artifacts/pipeline_logs/`. Không tải dữ liệu,
không cài thư viện, không chia lại tập. (Bản `run_pipeline.py` cũ của giai đoạn đầu — giải nén
project.zip, tải ảnh Wikipedia, chia train/test theo địa danh — không còn chạy được với dataset hiện
tại; lưu ở `artifacts/archive/legacy/run_pipeline_v1.py`.)

## Kiến trúc hệ thống (2 giai đoạn)

### Giai đoạn 1 — Baseline: fine-tune BLIP
`vqa_model/` — fine-tune `Salesforce/blip-vqa-base` end-to-end (ảnh + câu hỏi → câu
trả lời) trên ảnh Reference và kho Q&A. **Đã chạy thật V5.17 (2/10)** trên GPU RTX 3050
Laptop 4 GB của máy, trong môi trường riêng `.venv_gpu` (web vẫn chạy torch CPU). Trên
cùng 214 cặp (ảnh Test, câu hỏi giữ riêng): baseline đúng 0,27 (0,47 nếu chấm dễ dãi),
hệ thống chính 0,66 — xem mục 4 "Kết quả thực nghiệm" và `vqa_model/README.md`.

### Giai đoạn 2 — Hệ thống chính: Open-World AI (đang dùng)
Chạy qua `start_ai.py` → `web_app.py` → `ai_engine.py`. Gồm nhiều lớp xử
lý theo thứ tự ưu tiên:

1. **Nhận diện ảnh (open-set)** — `ai_engine.py::recognize_open_set()`:
   truy hồi ảnh bằng vector ghép CLIP ViT-B/32 + DINOv2-small (V5.10; từ V5.20 là
   DINOv2-small đã fine-tune trên ảnh Reference, `artifacts/dinov2_ft/`) so với ảnh
   Reference, cộng CLIP zero-shot (trọng số do hiệu chỉnh chọn, hiện = 0,5); nhận
   khi điểm ≥ T và khoảng cách lớp 1 – lớp 2 ≥ M, có khả năng **từ chối ảnh lạ**.
   Ngưỡng chọn để nhận đúng nhiều nhất với ảnh lạ bị nhận nhầm ≤ 10% trên Validation (V5.20).
2. **OCR cứu nhận diện** — đọc biển tên nếu ảnh mờ/góc khó.
3. **Trả lời câu hỏi đã biết địa danh**, theo thứ tự ưu tiên:
   - `fast_qa_engine.py` — so khớp từ vựng với 303 câu Q&A tự soạn + 598 cách hỏi khác (nhanh nhất)
   - `answer_via_semantic_rag()` trong `ai_engine.py` — RAG ngữ nghĩa cục bộ
     (bắt được câu hỏi diễn đạt khác đi nhưng cùng ý, dùng sentence-transformers).
     Có câu hỏi "neo" về vé/giờ/gửi xe… (`PRACTICAL_ANCHOR_QUESTIONS`): câu hỏi
     gần câu neo nhất thì RAG từ chối, chuyển xuống bước sau thay vì trả lời bừa
   - `general_knowledge_engine.py` — thông tin đã xác minh thủ công
     (`practical_info.json`, ưu tiên cao nhất cho câu hỏi giá vé/giờ mở cửa)
     rồi mới tới tra Wikipedia/Wikivoyage đa ngôn ngữ trực tiếp
4. **VLM dự phòng** — `open_world_engine.py`: ảnh bị từ chối được mô tả bằng VLM
   (CPU: SmolVLM-500M, chỉ mô tả; GPU: Qwen3-VL 2B, nhận diện + trả lời) kèm gợi ý
   3 địa danh gần nhất, thay vì bó tay. Chỉ tra Wikipedia khi có tên ứng viên, chữ
   OCR hoặc tên từ GPS.

### Pipeline thực nghiệm (V5.7) — một lệnh, không rò rỉ dữ liệu

```powershell
python scripts\prepare_experiment.py --skip-unknown-download
```

**Từ V5.25 lệnh trơn `python scripts\prepare_experiment.py` là đủ** (cờ `--skip-unknown-download` vẫn
nhận): mặc định KHÔNG tải ảnh lạ (tải bù: `--download-unknown`). **Từ V5.19 lệnh này GIỮ split hiện
có** (`split_manifest.json`; ảnh mới chỉ vào Reference), và **từ
V5.20 hiệu chỉnh mặc định = tối đa nhận đúng với ảnh lạ bị nhận nhầm ≤ 10% trên Validation**
(`--max-fpr` đổi mức; `--balanced` = mục tiêu cũ V5.7–V5.19). **Từ V5.28 index gồm Reference +
VALIDATION + lớp nền** (Test không bao giờ vào index); hiệu chỉnh trên Validation chấm CHÉO 5 phần — mỗi
ảnh Validation được chấm với index bỏ phần của nó (`recog_common.retrieval_R`, tự động với mọi script
dùng hàm này). `--reference-only-index` = index chỉ Reference như V5.7–V5.27. Thí nghiệm mới chọn trên
Validation phải dùng `retrieval_R` hoặc lọc `split == "validation"` khỏi index (như `finetune_dino.py`,
`compare_quantized.py`), nếu không ảnh sẽ tự khớp với chính nó. Lệnh trơn tái lập đúng số hiện hành —
đã kiểm tra 5/10: ngưỡng giống hệt, số Test giống hệt, manifest không đổi một byte. Chia lại từ đầu chỉ khi thật cần (`--fresh-split`): thử ngày 5/10 cho thấy nó đổi 24/107
ảnh Test và 27/131 ảnh Validation, có thể đưa lại vào Test các ảnh cùng bài báo mà V5.16b đã gom
về Reference để chặn rò rỉ — số liệu cũ khi đó không còn so được.

Điều phối: `collect_unknown_test.py` (ảnh địa danh NGOÀI phạm vi, chia theo
địa danh vào `unknown_validation/` và `unknown_test/`) → `split_dataset.py`
(Reference/Validation/Test theo cụm ảnh) → `build_image_index.py` (index
**CHỈ** từ Reference + ảnh lớp nền đã xem, tự bỏ qua nếu còn mới) →
`calibrate_recognition_thresholds.py` (**CHỈ** Validation, ghi
`artifacts/threshold_calibration.json`) → `evaluate_landmark_50.py` (Test).
Ảnh lạ và ảnh lớp nền phải được XEM trước (xem mục 1 "V5.11"), nên từ V5.11 chạy
`prepare_experiment.py --skip-unknown-download` sau khi đã thu + xem ảnh.
Không cần đặt `$env:PYTHONUTF8` — mọi script tự bật UTF-8.

**V5.7 sửa lỗi open-set (FPR 84,6% ngày 15/9)** — 4 nguyên nhân chồng nhau:
1. Ngưỡng hiệu chỉnh chỉ được *in ra* dạng `$env:...`, không ghi lại → evaluate
   và web luôn chạy ngưỡng mặc định. Nay ghi JSON và `ai_engine` tự nạp.
2. Hiệu chỉnh dò `RETRIEVAL_MIN`/`ZERO_SHOT_MIN`, nhưng quyết định thật nằm ở
   các luật "bootstrap" có ngưỡng cố định. Nay cả vận hành lẫn hiệu chỉnh
   dùng chung `recognition_core.decide_batch()`: điểm `s = r + w·z`, nhận khi
   `s ≥ T` và `s₁ − s₂ ≥ M`; cả 4 tham số (w, T, M, đòi đồng thuận) đều được dò.
3. Luật bootstrap bỏ qua margin — mô phỏng trên 331 embedding thật: 41% ảnh
   "lạ" vượt luật 0,80, 98,8% vượt luật 0,58. Margin tách ảnh quen/lạ tốt hơn
   điểm tuyệt đối (AUROC 0,78 so với 0,68).
4. Không có ảnh unknown để hiệu chỉnh. Nay calibrate DỪNG nếu `unknown_validation/` rỗng.

Các biến `BOOTSTRAP_*`, `RETRIEVAL_STRONG/MIN/MARGIN` trong README cũ đã bỏ;
thay bằng `RECOG_FUSION_WEIGHT`, `RECOG_ACCEPT_SCORE`, `RECOG_ACCEPT_MARGIN`,
`RECOG_REQUIRE_AGREEMENT` (chỉ để thử nghiệm — bình thường để file hiệu chỉnh quyết định).

**Kiểm tra ảnh trùng** — `scripts/audit_duplicates.py`: phát hiện 24/331 ảnh
Reference là bản sao y hệt của ảnh thuộc địa danh KHÁC (cùng file Wikimedia bị
tải cho nhiều địa danh). Mặc định chỉ báo cáo; `--quarantine` chuyển chúng vào
`vqa_dataset/data/_quarantine/` (hoàn tác bằng `--restore`), sau đó chạy lại
`prepare_experiment.py`.

**Làm sạch dữ liệu 25/9 (đã áp dụng):** cách ly 30 ảnh thuộc 13 nhóm trùng khác
nhãn, rồi xem tiêu đề file Wikimedia và trả lại 4 bản đúng nhãn (3 ảnh Bảo tàng
Chứng tích Chiến tranh, 1 ảnh Bảo tàng Lịch sử — ghi ở
`_quarantine/restored_after_review.json`). Phần lớn ảnh trùng KHÔNG thuộc địa danh
nào trong nhóm ("UBND xã Đại Thắng", "Quần thể mộ cổ Cần Giuộc"…). Còn 446 ảnh,
0 nhóm trùng. `phodongy` còn 0 ảnh (ảnh duy nhất của nó là ảnh UBND xã), nên địa
danh này chỉ còn nhận diện được bằng zero-shot.

**Ảnh sai nhãn — đã cách ly 25/9 (`metadata/label_review.json`):** rà tiêu đề
Wikimedia của cả 446 ảnh, lọc 87 ảnh có tiêu đề không khớp tên địa danh rồi xem
từng ảnh: **56 ảnh sai nhãn** (31 ảnh còn lại tiêu đề lạ nhưng đúng địa danh). Ví
dụ: 7/10 ảnh `baotangaodai` là cáp quang ở Berlin, 6 ảnh `causanhsao` chụp ở Anh,
5 ảnh `hoconrua` ở Amiens (Pháp), 4 ảnh `nhathochatam` là nhà thờ ở Bali/Kansas
City/Perth. Nguyên nhân: bộ thu thập cũ dùng tìm kiếm toàn văn trên Commons
(`generator=search`). Đã cách ly bằng `audit_duplicates.py --quarantine-review`
(hoàn tác: `--restore`). Dataset còn **390 ảnh** (sau đó V5.9 bổ sung lên 735,
xem mục dưới); `pholongden`, `baotangphununambo` vẫn 0 ảnh và vài địa danh chỉ
1–2 ảnh — các địa danh này tạm chỉ nhận diện được bằng zero-shot cho tới khi có
ảnh mới. Ảnh có tiêu đề khớp
tên chưa được xem từng tấm, nên vẫn có thể còn ảnh sai.

**Thu thập ảnh V5.9 — theo danh mục Commons** (`scripts/collect_commons_category.py`)
— **xong 25/9 với mục tiêu 20 ảnh/địa danh: +345 ảnh, dataset 390 → 735 ảnh.**
Chọn mức 20 cho đều giữa các lớp: nếu vài địa danh lên 40–50 ảnh trong khi các
địa danh khác ≤ 10, retrieval sẽ thiên về lớp nhiều ảnh (điểm lớp lấy max/mean của
top-k, `recognition_core.retrieval_class_scores`). Sau khi xem, 15 địa danh đủ 20
ảnh; 26 địa danh ở mức 13–19 (bị loại nhiều khi xem, vd Đầm Sen chỉ giữ 3/14 vì
phần lớn là cận cảnh trò chơi, Đền Mariamman giữ 5/14 vì phần lớn là cận cảnh
tượng); 9 địa danh vẫn ≤ 8 ảnh vì Commons không có hoặc hết ứng viên (xem mục
"Việc tiếp theo"). `_staging/` còn ảnh đã xem nhưng dư mục tiêu — nâng mục tiêu
thì chạy lại:

```bash
python scripts/collect_commons_category.py collect --target 30   # tải bù tới mục tiêu mới
python scripts/collect_commons_category.py sheets --new-only
python scripts/collect_commons_category.py review <landmark_id> <mã bị loại> ...
python scripts/collect_commons_category.py promote --target 30   # PHẢI ghi --target (mặc định 50)
python scripts/audit_duplicates.py                               # phải ra 0 nhóm trùng
python scripts/prepare_experiment.py --skip-unknown-download
```
- Nguồn: danh mục Commons chính thức của từng địa danh (Wikidata P373), ghi ở
  `metadata/commons_categories.json` kèm danh sách trắng danh mục con
  (`include_subcats`). Không lấy danh mục con là hiện vật trong tủ, động/thực vật,
  hàng hoá, ảnh chụp TỪ toà nhà ra, hay là một địa danh khác trong tập 50 (vd
  "Thu Ngu flagpole" nằm trong danh mục Bến Bạch Đằng).
- File thuộc danh mục của ≥ 2 địa danh bị bỏ (nhãn mơ hồ). Hệ quả: cả 4 file của
  Cầu Ánh Sao cũng nằm trong danh mục Hồ Bán Nguyệt (cầu bắc qua hồ) nên Cầu
  Ánh Sao không nhận ảnh nào — hai lớp này chồng lấn ngay trong thiết kế tập 50.
- KHÔNG dùng CLIP để chọn ảnh (bộ cũ `auto_collect_images_v4.py` lọc bằng điểm
  CLIP, tức dữ liệu được chọn bởi chính mô hình đang đánh giá).
- Ảnh tải vào `_staging/`, người xem lưới ảnh (`sheets`), ghi mã bị loại (`review`),
  rồi mới `promote` vào dataset kèm tác giả + giấy phép trong `image_sources.jsonl`.
  Loại: không nhận ra địa danh (cận cảnh đồ vật, chân dung, logo), chủ thể là
  địa danh khác, trang trí theo mùa (hoa Tết ở Nguyễn Huệ), và ảnh gần trùng cảnh
  (vd 16 ảnh cùng chiếc trực thăng trên nóc Dinh Độc Lập — giữ 5) để tránh ảnh
  cùng cảnh rơi vào cả Reference lẫn Test.

## Bản đồ các README khác (không cần đọc hết, tra khi cần)

Các `README_*.md` là tài liệu lịch sử (có cảnh báo ở đầu từ V5.19): số liệu và lệnh trong đó có
thể đã lỗi thời — khi mâu thuẫn, file này đúng.

| File | Nội dung |
|---|---|
| `archive/tai_lieu_cu/README_AI_OPEN_WORLD.md` | Chi tiết kiến trúc Open-World AI (giai đoạn 2) |
| `vqa_model/README.md` | Baseline BLIP (giai đoạn 1): thiết kế thực nghiệm, cách chạy GPU, kết quả + ví dụ lỗi |
| `archive/tai_lieu_cu/README_V5_6_EXPERIMENT_PIPELINE.md` | Chi tiết pipeline Reference/Validation/Test |
| `archive/tai_lieu_cu/README_ALL_DATASETS.md` | Khảo sát dataset VQA tiếng Việt liên quan (ViVQA, OpenViVQA...) |
| `archive/tai_lieu_cu/README_50_ACCURACY.md`, `archive/tai_lieu_cu/README_DATASET_FIX.md`, `archive/tai_lieu_cu/README_COLLECTOR_V2.md` | Ghi chú kỹ thuật khi mở rộng 20→50 địa danh |
| `archive/tai_lieu_cu/README_V3_FULL.md` → `archive/tai_lieu_cu/README_V5_5_MULTISOURCE.md` | Lịch sử phát triển qua từng phiên bản (tham khảo khi cần biết vì sao 1 quyết định thiết kế được đưa ra) |
| `archive/tai_lieu_cu/README_WEB.md`, `archive/tai_lieu_cu/README_V5_UI.md` | Ghi chú giao diện web |

## Kết quả thực nghiệm

### 1. Nhận diện địa danh (tầng thị giác)

```bash
python scripts/evaluate_landmark_50.py
```
Đo trên tập Test chưa từng dùng để build index hay calibrate ngưỡng. Cho ra:
Top-1 (closed-set và open-set, kèm khoảng tin cậy 95% Wilson), Top-5 recall,
tỉ lệ từ chối oan / nhận sai lớp, unknown detection recall, false positive
rate và AUROC — chạy **cả luật V5.6 cũ lẫn V5.7** trên cùng tập Test để có
bảng trước/sau. Chạy `scripts/prepare_experiment.py --skip-unknown-download` để tái lập toàn bộ
(giữ split hiện có — xem mục "Pipeline thực nghiệm").

**Số liệu nhận diện hiện hành: V5.39** (nới ngưỡng, tìm "V5.39 (12/10)"; dữ liệu/mô hình từ V5.34 — tìm "V5.34 (8/10)"; trước đó V5.29: +93 ảnh
Reference từ Commons, index thêm ảnh Validation từ V5.28); các mục
V5.22/V5.24 bên dưới là số trước đó. Các mục cũ nằm SAU các mục V5.13 → V5.9
bên dưới (tìm "V5.24 (6/10)" và "V5.22 (5/10)");
các mục giữ theo thứ tự lúc viết, số của mục cũ đã được thay. V5.26 không đổi số nào trên dataset
(đặc trưng giống hệt từng bit) nhưng sửa lỗi ảnh điện thoại chụp dọc — tìm "V5.26 (6/10)".

**Kết quả V5.13 (26/9 tối — đã được thay bởi V5.16b/V5.18) — làm sạch ảnh đã biết + thêm ảnh Reference.**

Sau V5.12 điểm yếu là ảnh ĐÃ BIẾT: 40% bị từ chối oan, closed-set chỉ 73%. Xem lại
TỪNG ẢNH của 390 ảnh gốc (bộ thu thập cũ chưa từng được xem hết) theo đúng tiêu chí đã
áp cho ảnh Commons — chỉ dựa vào nội dung ảnh, KHÔNG dùng dự đoán của mô hình:
- **186/390 ảnh gốc bị loại** (`metadata/image_quality_review.json`, cách ly bằng
  `audit_duplicates.py --quarantine-review`, hoàn tác `--restore`): 144 ảnh không nhận
  ra địa danh (10/10 ảnh Thảo Cầm Viên là ảnh thú; 10/10 ảnh Bảo tàng Lịch sử là hiện vật
  trong tủ; 8/10 ảnh Dinh Độc Lập là phòng bên trong/bảng chú thích; cận cảnh bàn thờ,
  tượng, hàng khô...), 33 ảnh gần trùng cảnh, 9 ảnh SAI NHÃN (một nhà thờ Gothic xám
  gán nhãn Nhà thờ Đức Bà; 2 "ảnh" Chùa Nam Thiên Nhất Trụ là văn bản cổ; bản in sách
  cổ trong Chợ Tân Định; 5 ảnh trần đèn lồng trong Chùa Bửu Long).
- 29/104 ảnh TEST cũ nằm trong số này — tức gần 30% tập Test V5.7–V5.12 là ảnh không
  thể nhận ra địa danh; một phần "từ chối oan" trước đây thực ra là từ chối đúng.
- Bù ảnh: nâng mục tiêu lên 30 ảnh/địa danh, tải thêm từ danh mục Commons, xem từng
  lưới (loại ~55%) → +211 ảnh. Sửa lỗi bộ thu thập: ảnh đã promote bị tính hai lần nên
  khi nâng mục tiêu chỉ tải một nửa số cần.
- Dataset: 759 ảnh (trung vị 16/địa danh, tối đa 30; 5 địa danh vẫn 0 ảnh), chia lại
  Reference 530 · Validation 124 · Test 105; 0 ảnh trùng/rò rỉ giữa các tập và các bộ.

Hiệu chỉnh trên Validation (124 ảnh đã biết + 95 ảnh lạ): w = 0 · T = 0,5658 ·
M = 0,0421 · B = −0,0421. Test: 105 ảnh đã biết + 93 ảnh lạ (21 địa danh):

| Chỉ số (Test) | V5.12 (Test cũ, còn ảnh xấu) | **V5.13** |
|---|---|---|
| Top-1 closed-set | 0.7308 | **0.8762** |
| Top-1 known accuracy (open-set) | 0.5481 | **0.7238** |
| Top-5 recall | 0.8846 | **0.9619** |
| Ảnh đã biết bị từ chối oan | 0.4038 | **0.2476** |
| Ảnh đã biết bị nhận SAI lớp | 0.0481 | **0.0286** |
| Unknown detection recall | **0.9247** | 0.8387 |
| Unknown false-positive rate | **0.0753** | 0.1613 |
| Điểm cân bằng | 0.7364 | **0.7813** |
| AUROC điểm / margin | 0.68 / 0.79 | **0.81 / 0.84** |

Khoảng tin cậy 95%: known accuracy [0,63–0,80], FPR [0,10–0,25]. **Hai cột KHÔNG cùng
tập Test** (Test V5.13 đã bỏ ảnh không nhận ra và chia lại), nên không tách được bao
nhiêu phần cải thiện do dữ liệu Reference sạch hơn, bao nhiêu do Test sạch hơn; chỉ số
không phụ thuộc ngưỡng (AUROC) cũng tăng rõ, cho thấy điểm số tách tốt hơn thật. FPR
tăng 7,5% → 16% vì hàm mục tiêu (trung bình "nhận đúng" và "từ chối ảnh lạ") chọn điểm
làm việc khác; nếu cần FPR thấp hơn: `prepare_experiment.py --skip-unknown-download
--max-fpr 0.10` (quyết định TRƯỚC, không theo Test). Ablation: bỏ lớp nền → FPR 0,215,
cân bằng 0,754 (lớp nền vẫn có ích); hàm dò tiếp tục tự chọn w = 0.
Kiểm tra trên web đang chạy: 8/10 ảnh Test ngẫu nhiên nhận đúng (1 sai Bến Nhà Rồng →
Bến Bạch Đằng, 1 từ chối), 5/5 ảnh lạ bị từ chối, ~0,2–0,4 s/ảnh đã biết.

`prepare_experiment.py --keep-split`: giữ nguyên Validation/Test đã có, ảnh mới chỉ vào
Reference — từ V5.19 đây là MẶC ĐỊNH (chia lại từ đầu: `--fresh-split`).

**Kết quả V5.11–V5.12 — sửa tập ảnh lạ + lớp nền + mở rộng tập ảnh lạ.**

*Lỗi dữ liệu tìm thấy 26/9 — số liệu ảnh lạ từ V5.7 đến V5.10 KHÔNG hợp lệ.* 59 ảnh
trong `unknown_validation/` + `unknown_test/` chỉ có 31 ảnh khác nhau: một ảnh **Dinh
Độc Lập** lặp 14 lần và một ảnh **Chợ Bến Thành** lặp 12 lần dưới tên 14/12 địa danh
"ngoài phạm vi", nằm ở CẢ hai tập (16/29 ảnh lạ của Test là hai ảnh này). Nguyên
nhân: `collect_unknown_test.py` lấy `prop=images` của bài Wikipedia — mọi ảnh trên
trang, kể cả hộp điều hướng "TP.HCM". Hệ quả: nhận ĐÚNG Bến Thành bị tính là "nhận
nhầm ảnh lạ" (FPR đo được cao giả), ngưỡng bị ép từ chối ảnh đã biết (từ chối oan
cao), AUROC ~0,5. `audit_duplicates.py` không bắt được vì chỉ quét `images/`.

Đã sửa:
- `collect_unknown_test.py` lấy ảnh trong **danh mục Commons của từng địa danh**
  (Wikidata P373; không có danh mục thì ảnh đại diện + ảnh có tên file chứa tên địa
  danh), người xem lưới ảnh và loại ảnh có một trong 50 địa danh (vd Diamond Plaza
  chụp cùng Nhà thờ Đức Bà / Bưu điện) — 25 ảnh bị loại
  (`metadata/unknown_review.json`). Bộ cũ ở `_quarantine/unknown_v57/`. Nay: **40 ảnh
  Validation (10 địa danh) + 42 ảnh Test (10 địa danh)**, không ảnh nào trùng.
- `audit_duplicates.py` kiểm tra thêm trùng GIỮA dataset, hai tập ảnh lạ và lớp nền
  (MD5 + dHash) — hiện 0 nhóm.
- **Lớp nền** (`scripts/collect_background.py`): 283 ảnh của ~70 công trình TP.HCM
  KHÁC (chùa, nhà thờ, chợ, cầu, cao ốc, khách sạn, công viên, bảo tàng, đền, thánh
  đường) từ danh mục Commons, không trùng 50 địa danh và 20 địa danh ảnh lạ (kiểm
  tra tự động cả theo danh mục — "Sacred Heart Church" chính là Nhà thờ Chợ Quán của
  tập Test nên bị bỏ). Đã xem từng ảnh, loại 51 ảnh, chủ yếu vì Bitexco/Landmark 81/
  UBND/Nhà hát lọt vào khung hình (giữ lại sẽ làm chính các địa danh đó bị từ chối
  oan). Ảnh nền nằm trong image index với nhãn riêng; luật thêm điều kiện
  r[c*] − điểm lớp nền ≥ B, B dò trên Validation (B = None — tắt — nằm trong lưới).

**V5.12 — mở rộng tập ảnh lạ (26/9 chiều).** Với 40 + 42 ảnh, khoảng tin cậy FPR rộng
±12 điểm, không phân định được các biến thể. Thêm 22 địa danh TP.HCM (chùa Bảo Quang,
Kỳ Quang, Đại Giác, Long Hoa; hội quán Hà Chương, Tam Sơn, Phước An, Lệ Châu, Minh
Hương; Thánh thất Cao Đài; đình Bình Đông, Chí Hòa; 4 trường đại học; bệnh viện Nhi
Đồng 2, Từ Dũ; Tháp nước Sài Gòn; Thư viện Khoa học Tổng hợp; cầu sắt Bình Lợi, cầu Lò
Gốm) + sửa danh mục Chùa Pháp Hoa, lấy từ các danh mục cha trên Commons, THÊM VÀO CUỐI
danh sách (20 địa danh cũ giữ nguyên tập), xếp theo cặp cùng loại để mỗi loại có ở cả
hai tập, không trùng 50 địa danh (bỏ hội quán Tuệ Thành = Chùa Bà Thiên Hậu, Quan Âm =
Hội quán Ôn Lăng, Crescent Mall sát Hồ Bán Nguyệt) và không trùng lớp nền (kiểm tra tự
động). Xem từng ảnh: tổng cộng loại 52/240 (lễ trao giải, bản đồ, TV, ảnh trùng,
cổng "Củ Chi đất thép"...). Nay **95 ảnh lạ Validation + 93 ảnh lạ Test (21 + 21 địa
danh)**, 0 ảnh trùng giữa các bộ, 0 cặp gần trùng trong tập ảnh lạ.

Hiệu chỉnh trên Validation (114 ảnh đã biết + 95 ảnh lạ) — hàm dò tự BỎ zero-shot và
GIỮ lớp nền: w = 0 · T = 0,5679 · M = 0,0497 · B = −0,0116. Kết quả Test (104 ảnh đã
biết + 93 ảnh lạ, 21 địa danh):

| Chỉ số (Test) | V5.6 cũ | **V5.12** |
|---|---|---|
| Top-1 closed-set | 0.7212 | **0.7308** |
| Top-1 known accuracy (open-set) | 0.4423 | **0.5481** |
| Top-5 recall | 0.8750 | **0.8846** |
| Ảnh đã biết bị từ chối oan | 0.5096 | **0.4038** |
| Ảnh đã biết bị nhận SAI lớp | 0.0481 | 0.0481 |
| Unknown detection recall | 0.7742 | **0.9247** |
| Unknown false-positive rate | 0.2258 | **0.0753** |
| Điểm cân bằng | 0.6083 | **0.7364** |

Khoảng tin cậy 95%: known accuracy [0,45–0,64], **FPR [0,04–0,15]**. AUROC Test: điểm
0,6824 · margin 0,7902. Ảnh lạ bị nhận nhầm: 7/93 (Chợ Bến Thành, Nguyễn Huệ, Chùa Bà
Thiên Hậu, Địa đạo Củ Chi, Bảo tàng Áo dài...).

**Ablation** (`python scripts/ablation_open_set.py` — mỗi biến thể hiệu chỉnh lại trên
Validation, đo trên Test, dùng đặc trưng đã lưu):

| Biến thể | Cân bằng (Val) | Nhận đúng | Từ chối oan | FPR | Cân bằng (Test) |
|---|---|---|---|---|---|
| Có lớp nền (hàm dò chọn w = 0) — đang dùng | **0.780** | 0.548 | 0.404 | **0.075** | **0.736** |
| Bỏ lớp nền | 0.764 | 0.567 | 0.385 | 0.118 | 0.725 |

(Hai hàng "bỏ zero-shot" trùng hai hàng trên vì hàm dò đã tự chọn w = 0.) Lớp nền giảm
ảnh lạ bị nhận nhầm 11,8% → 7,5% (11 → 7 ảnh), đổi lại 2 ảnh đã biết bị từ chối thêm.
Mức cân bằng này do hàm mục tiêu (trung bình "nhận đúng" và "từ chối ảnh lạ") quyết
định; muốn ưu tiên nhận đúng hơn thì đặt trước mức FPR chấp nhận được, vd
`prepare_experiment.py --skip-unknown-download --max-fpr 0.15` — nên quyết định TRƯỚC,
không chọn theo kết quả Test. Ảnh bị từ chối trên web vẫn kèm gợi ý 3 địa danh gần nhất
(top-5 đúng 88%).

*Mốc trung gian V5.11* (tập ảnh lạ đã sửa nhưng chỉ 40 + 42 ảnh): hàm dò chọn w = 1,5,
Test FPR 0,190 [0,10–0,33], nhận đúng 0,577, cân bằng 0,693; ablation khi đó cho biến
thể w = 0 tốt hơn trên Test nhưng KHÔNG được chọn vì thua trên Validation — tập ảnh lạ
lớn hơn (V5.12) cho Validation tự chọn đúng biến thể đó.

Ví dụ lỗi mang tính nhãn: ảnh Test `bitexco/0001_wikimedi_7415595ecb.jpg` chủ thể là
toà Ngân hàng Nhà nước (Bitexco phía sau).

**Kết quả V5.10 — backbone truy hồi CLIP ViT-B/32 + DINOv2-small** (số liệu ảnh lạ
dưới đây đo trên tập ảnh lạ LỖI, chỉ giữ để đối chiếu; phần ảnh đã biết vẫn đúng).
Cùng dữ liệu, cùng split, cùng tập Test với V5.9 (104 ảnh đã biết + 29 ảnh lạ), chỉ
đổi vector dùng cho image index: ghép embedding CLIP B/32 với token CLS của
DINOv2-small (mỗi phần chuẩn hoá L2, chia √2 — `ai_engine.retrieval_embedding`).
Ngưỡng hiệu chỉnh lại CHỈ trên Validation: w = 0 · T = 0,3946 · M = 0,0541.

| Chỉ số (Test) | V5.9 (CLIP B/32) | **V5.10 (CLIP + DINOv2)** |
|---|---|---|
| Top-1 closed-set | 0.6731 | **0.7308** |
| Top-1 known accuracy (open-set) | 0.4519 | **0.5769** |
| Top-5 recall | **0.9038** | 0.8846 |
| Ảnh đã biết bị từ chối oan | 0.4904 | **0.3846** |
| Ảnh đã biết bị nhận SAI lớp | 0.0577 | **0.0385** |
| Unknown detection recall | 0.5862 | **0.6552** |
| Unknown false-positive rate | 0.4138 | **0.3448** |
| Điểm cân bằng | 0.5191 | **0.6160** |

Khoảng tin cậy 95%: known accuracy [0,48–0,67], FPR [0,20–0,53]. AUROC Test: điểm
0,4811 · margin 0,5235 — tức từng tín hiệu riêng lẻ gần như không tách được ảnh lạ
trên Test, mức từ chối có được là nhờ luật kết hợp điểm + margin tại ngưỡng đã
hiệu chỉnh. Tập mở vẫn là điểm yếu (xem "Việc tiếp theo").

**Chọn backbone thế nào** (`python scripts/compare_backbones.py`, CHỈ Reference +
Validation, Test không dùng; kết quả ở `artifacts/backbone_comparison.json`):

| Backbone | closed-set | top-5 | nhận đúng | từ chối ảnh lạ | cân bằng | ms/ảnh (CPU) |
|---|---|---|---|---|---|---|
| CLIP B/32 (V5.9) | 0.702 | 0.895 | 0.333 | 0.967 | 0.650 | 108 |
| CLIP B/32 + lật ảnh (TTA) | 0.719 | 0.904 | 0.500 | 0.767 | 0.633 | 211 |
| CLIP B/16 | 0.711 | 0.904 | 0.395 | 0.967 | 0.681 | 170 |
| DINOv2-small | 0.754 | 0.877 | 0.474 | 0.767 | 0.620 | 112 |
| DINOv2-base (+GeM) | 0.728 | 0.895 | 0.579 | 0.767 | 0.673 | 199 |
| **CLIP B/32 + DINOv2-small** | **0.781** | **0.921** | **0.614** | 0.733 | 0.674 | +~100* |
| CLIP B/32 + DINOv2-base (+GeM) | 0.789 | 0.904 | 0.640 | 0.700 | 0.670 | +~200* |

\* CLIP vẫn phải chạy cho zero-shot nên tổ hợp chỉ tốn thêm thời gian của DINOv2.

Chạy lại 26/9 với tập ảnh lạ Validation ĐÃ SỬA (40 ảnh, chưa có lớp nền; cột ảnh
đã biết không đổi): CLIP B/32 cân bằng 0.674 (AUROC điểm/margin 0.710/0.654) ·
CLIP B/16 0.695 · DINOv2-small 0.718 · DINOv2-base+GeM 0.728 · **CLIP B/32 + DINOv2-
small 0.741** (0.759/0.784) · CLIP B/32 + DINOv2-base+GeM 0.761 (chậm hơn ~100 ms,
chênh lệch trong mức nhiễu) — lựa chọn giữ nguyên.
Chọn CLIP + DINOv2-small: closed-set và "nhận đúng" cao nhất trong nhóm nhanh; các
biến thể GeM / DINOv2-base chậm gấp đôi mà hơn trong phạm vi nhiễu (Validation chỉ
114 + 30 ảnh). Đổi lại: `RETRIEVAL_DINO_MODEL=""` quay về CLIP như V5.9. Index,
cache đặc trưng và file ngưỡng đều ghi tên model; web tự bỏ index/ngưỡng của model
khác (cảnh báo trong `/api/health`) thay vì chạy sai thang điểm.

**Kết quả V5.9 — chạy thật 25/9 tối, 735 ảnh (390 ảnh sạch + 345 ảnh Commons đã
xem)** — split: Reference 517 · Validation 114 · Test 104 ảnh đã biết + 29 ảnh lạ
(10 địa danh ngoài phạm vi). Ngưỡng hiệu chỉnh CHỈ trên Validation (114 + 30 ảnh
lạ): w = 0 · T = 0,7614 · M = 0,0201 · không đòi đồng thuận.

| Chỉ số (Test) | V5.6 cũ | V5.7 |
|---|---|---|
| Top-1 closed-set (không từ chối) | 0.6442 | **0.6731** |
| Top-1 known accuracy (open-set) | **0.5673** | 0.4519 |
| Top-5 recall | 0.8942 | **0.9038** |
| Ảnh đã biết bị từ chối oan | 0.2404 | 0.4904 |
| Ảnh đã biết bị nhận SAI lớp | 0.1923 | **0.0577** |
| Unknown detection recall | 0.1379 | **0.5862** |
| Unknown false-positive rate | 0.8621 | **0.4138** |
| Điểm cân bằng | 0.3526 | **0.5191** |

Khoảng tin cậy 95% (V5.7): Top-1 [0,36–0,55], FPR [0,26–0,59]. AUROC Test: điểm
0,5507 · margin 0,6054 (Validation: 0,6117 · 0,6702).

**Cách đọc V5.9 — kém hơn lần chạy 390 ảnh ở phần tập mở, lý do:**
- Ảnh Commons mới KHÔNG khó hơn ảnh cũ: trên Test, ảnh cũ (61) nhận đúng 0,43,
  ảnh Commons (43) nhận đúng 0,49; closed-set 0,66 so với 0,70.
- Vấn đề là **điểm tương đồng không còn tách được ảnh lạ**: trung vị điểm của ảnh
  lạ 0,826, ngang ảnh đã biết (0,818–0,842). Gallery Reference tăng gần gấp đôi (≈275 →
  517 ảnh) nên ảnh lạ cũng dễ tìm được một ảnh "gần giống" hơn. Chỉ còn margin
  (khoảng cách lớp 1 – lớp 2) phân biệt được phần nào: trung vị 0,006 ở ảnh lạ so
  với 0,031 ở ảnh đã biết.
- Mặt tốt: khi hệ thống chấp nhận thì gần như đúng — 47/53 ảnh đã biết được nhận
  là đúng lớp (sai lớp chỉ 5,8%); ảnh bị từ chối vẫn còn OCR + VLM phía sau.
- Lần chạy 390 ảnh (bảng dưới) có Test chỉ 40 ảnh, khoảng tin cậy ±15 điểm; Test
  104 ảnh lần này đáng tin hơn. Hai bảng dùng tập Test khác nhau, không so trực
  tiếp được.

**Lịch sử — chạy 25/9 chiều (dữ liệu đã làm sạch: 390 ảnh)** — Test: 40 ảnh đã biết
+ 29 ảnh lạ (10 địa danh ngoài phạm vi). Ngưỡng hiệu chỉnh CHỈ trên Validation (75
ảnh đã biết + 30 ảnh lạ, 10 địa danh): w = 0 · T = 0,5980 · M = 0,0325 · không đòi
đồng thuận (w = 0 nghĩa là zero-shot không giúp gì thêm trên Validation).

| Chỉ số (Test) | V5.6 cũ | V5.7 |
|---|---|---|
| Top-1 closed-set (không từ chối) | 0.7250 | 0.7000 |
| Top-1 known accuracy (open-set) | **0.6500** | 0.5500 |
| Top-5 recall | 0.8750 | 0.8750 |
| Ảnh đã biết bị từ chối oan | 0.2000 | 0.3250 |
| Ảnh đã biết bị nhận SAI lớp | 0.1500 | **0.1250** |
| Unknown detection recall | 0.1034 | **0.8276** |
| Unknown false-positive rate | 0.8966 | **0.1724** |
| Điểm cân bằng | 0.3767 | **0.6888** |

Khoảng tin cậy 95% (V5.7): Top-1 [0,40–0,69], FPR [0,08–0,35]. AUROC trên
Test: điểm 0,7250 · margin 0,7509 (Validation: 0,6818 · 0,7693).

Cùng ngày, trước khi làm sạch hết, V5.7 chỉ đạt known accuracy 0,36 (còn ảnh trùng)
rồi 0,33 (đã bỏ ảnh trùng, còn 56 ảnh sai nhãn) với 57–67% ảnh đã biết bị từ chối
oan: ảnh sai nhãn làm Validation nhiễu nên ngưỡng hiệu chỉnh ra quá chặt. Các
con số giữa các lần chạy không so trực tiếp được vì tập Test đổi theo dữ liệu.

**Cách đọc:** V5.7 nhận nhầm ảnh lạ 17% thay vì 90% của luật cũ, đổi lại 1/3 ảnh
đã biết bị từ chối oan (ảnh bị từ chối vẫn còn OCR + VLM phía sau). Điểm làm việc
do hàm mục tiêu hiệu chỉnh chọn (trung bình "nhận đúng" và "từ chối ảnh lạ"); có
thể chọn điểm khác bằng `prepare_experiment.py --max-fpr 0.2` — nên quyết định mức
FPR chấp nhận được TRƯỚC, không chọn theo kết quả Test. Nút thắt vẫn là dữ liệu:
tối đa 10 ảnh/địa danh, 3 địa danh 0 ảnh. Test chỉ có 40 + 29 ảnh nên khoảng tin
cậy rộng khoảng ±15 điểm.

Ghi chú: lần chạy đầu thiếu ảnh của 6/20 địa danh ngoài phạm vi. Nguyên nhân
không phải HTTP 429 mà do tên bài Wikipedia trong `collect_unknown_test.py` không
tồn tại. Đã sửa: 4 tên đúng cho cùng địa danh, 2 địa danh không có bài được thay
bằng Chùa Ấn Quang và Cầu Sài Gòn.

**V5.29 (6/10) — +93 ảnh Reference từ danh mục Commons (người dùng: "thu thêm ~100 ảnh"). SỐ LIỆU NHẬN
DIỆN HIỆN HÀNH.** `collect_commons_category.py collect --target 20` rồi `--target 24` (178 ảnh tải). MỚI:
collector bỏ ảnh CÙNG TÁC GIẢ với ảnh Test của cùng địa danh (thường cùng buổi chụp → Test dễ giả; so tên
sau khi bỏ "from <nơi>", tên này nằm trọn trong tên kia) — 28 ảnh đã tải bị loại + 111 ảnh không tải
(54 ở Bảo tàng Mỹ thuật). Xem từng lưới 162 ảnh, giữ 94: loại cận cảnh tượng/hiện vật/thú, bảng chữ,
phòng trưng bày, ảnh lịch sử đen trắng/bưu thiếp, chân dung, công trường, ảnh chợ bên trong (dễ lẫn Bến
Thành), ảnh có chủ thể là địa danh khác (UBND trong "Nguyễn Huệ"), ảnh gần trùng; `audit_duplicates`
bắt thêm 1 ảnh trùng ảnh Reference cũ → cách ly, còn 93 (19 địa danh; promote CHỈ ảnh xem đợt này qua
`promote --reject _staging/_promote_only_v529.json` — 75 ảnh đợt V5.9 đã giữ nhưng chưa đưa vào vẫn nằm
trong `_staging/`, chưa qua lọc tác giả). Validation và Test giữ nguyên. Kết quả (Test đo một lần):

| | V5.28 | **V5.29** |
|---|---|---|
| Validation chấm chéo: nhận đúng / FPR | 0,817 / 0,100 | 0,809 / 0,088 |
| Test tự nhận đúng | 0,766 (82) | 0,748 (80) [0,66–0,82] |
| Test nhận sai địa danh | 0,037 (4) | **0,028** (3) |
| Test ảnh lạ bị nhận nhầm | 0,129 | **0,118** [0,07–0,20] |
| Test top-5 / tự nhận hoặc đúng trong 5 nút | 0,981 / 0,953 | **0,991 / 0,972** |
| Câu hỏi nêu đúng tên / ảnh lạ + tên ngẫu nhiên | 0,981 / 0,226 | **0,991 / 0,204** |
| Đầu-cuối đúng / sai / không trả lời · ảnh lạ bị trả lời | 0,692 / 0,149 / 0,159 · 0,125 | 0,692 / 0,149 / 0,159 · **0,115** |

Không tăng phần tự động: 2 ảnh chùa/hội quán (Giác Lâm, Nghĩa An) chuyển sang bị từ chối (vẫn đúng trong
5 nút), không ảnh nào mới đúng — McNemar p = 0,5; ngưỡng mới chặt hơn (Validation FPR 0,088). Đổi lại ít
trả lời sai hơn (Suối Tiên → Lăng Ông nay bị từ chối) và "tự nhận hoặc 1 lần bấm" 0,972. Lý do tăng nhỏ:
Commons chỉ còn ảnh cho địa danh vốn đã khá nhiều ảnh (16–22); các địa danh yếu nhất (Cầu Ánh Sao 2 ảnh,
Bảo tàng Phụ nữ Nam Bộ, Nhà thờ Thủ Đức 5, Bảo tàng Tôn Đức Thắng 8…) không có danh mục hoặc đã hết ảnh →
cần ảnh tự chụp. Trước khi đổi: `artifacts/archive/backup_before_v529/`.

**Sau V5.29 — mục tiêu "tự nhận đúng 0,9": đã thử, không đạt, người dùng chọn dừng (7/10).** (1) Ghép thêm
backbone thứ 3 (đã có sẵn, không tải) vào vector truy hồi, chấm chéo trên Validation như bản đang chạy:
hiện tại 0,809 · + DINOv2-base 0,786 · + CLIP-B/16 0,809 · + cả hai 0,786 (FPR 0,088; chậm thêm 180–270 ms/
ảnh) → không dùng. (2) Trần của mô hình: Validation top-1 closed-set 0,885–0,893; tự nhận đúng theo giới hạn
FPR: ≤ 0,10 → 0,809 · ≤ 0,15 → 0,824 (FPR 0,118) · ≤ 0,20 → 0,832 · không từ chối gì → 0,893 với 70% ảnh lạ
bị nhận bừa. Tức 0,9 TỰ ĐỘNG không đạt được bằng ngưỡng hay ghép mô hình sẵn có; cần bộ nhận diện tốt hơn hẳn
(top-1 ~0,95: mô hình lớn kiểu CLIP ViT-L/14 / SigLIP — chậm ~1 s/ảnh trên CPU, chưa thử) hoặc ảnh tự chụp
cho địa danh yếu. Chỉ số "tự nhận đúng HOẶC đúng trong 5 nút gợi ý" đã là 0,972 trên Test.
(3) Sau đó thử luôn CLIP ViT-L/14 (tải 1,6 GB vào `.hf_home`, chỉ safetensors; 562 ms/ảnh forward CPU),
cùng quy tắc (+0,02 Validation chấm chéo, FPR ≤ 0,10): thay B/32 bằng L/14 0,817 · ghép thêm L/14 0,809 ·
ghép + zero-shot L/14 0,817 (FPR 0,071) · chỉ L/14 0,695 — không đạt → không dùng, không đo Test. Zero-shot
L/14 trên Validation còn kém B/32 (0,466 so với 0,496). Kết luận: lỗi còn lại do DỮ LIỆU (chùa/hội quán giống
nhau, địa danh ít ảnh), không do cỡ mô hình — đòn bẩy còn lại là ảnh tự chụp (người dùng không chụp).

**V5.39 (12/10) — nới ngưỡng nhận diện (người dùng chọn FPR ≤ 0,20): tự nhận đúng Test 0,695 → 0,745, ảnh lạ bị
nhận nhầm 0,140 → 0,215.** Người dùng hỏi tăng tự nhận đúng lên ~80%. Bảng đánh đổi từ đặc trưng đã lưu (ngưỡng chọn
trên Validation chấm chéo, áp lên Test): giới hạn FPR 0,10 → 0,695 / 0,140 · 0,15 → 0,723 / 0,161 · 0,20 → 0,745 /
0,215 · 0,25 → 0,759 / 0,269 · 0,30 → 0,759 / 0,290 · 0,40 → 0,787 / 0,430 · 0,50 → 0,816 / 0,527; không từ chối →
0,858 / 1,0. Chọn ngay trên Test (trần lạc quan): 0,80 cần FPR ~0,39. Tức 0,80 tự động chỉ đạt bằng cách để khoảng
một nửa ảnh lạ bị gọi sai tên; người dùng chọn "nới nhẹ" FPR ≤ 0,20 — quyết định CÓ nhìn số Test (ghi rõ). Ngưỡng:
chạy chính `calibrate_recognition_thresholds.py --max-fpr 0.2` (Validation 168 + 170 ảnh lạ): w 1,0, T 0,5185, B
-0,015 giữ nguyên, margin M 0,0795 → 0,0604; Validation nhận đúng 0,744, FPR 0,182. Test (`evaluate_landmark_50.py`):
tự nhận đúng 0,745 [0,67–0,81] (cũ 50 lớp 0,776 = 83/107, mới 12 lớp 0,647 = 22/34), từ chối oan 0,277 → 0,227, nhận
sai địa danh 0,028 (không đổi), tự nhận/5 gợi ý 0,950 (không đổi), ảnh lạ nhận nhầm 0,215 [0,14–0,31] (20/93); câu
hỏi nêu đúng tên 0,972 (không đổi), ảnh lạ + tên ngẫu nhiên 0,237 → 0,290. Cách đo: máy không nạp được PyTorch (Smart
App Control chặn torch của Python hệ thống; `.venv_gpu` crash khi chạy script dạng file — không lách), nên các script
trên chạy với hàm trích đặc trưng thay bằng đọc `artifacts/features_*.npz` (kiểm khớp danh sách ảnh + nhãn từng dòng;
đặc trưng giống hệt index, 20/20 ảnh lệch 0,0); đặc trưng ngưỡng cũ tái lập đúng 0,695 / 13 ảnh. CHƯA đo lại: hỏi–đáp
(giữ riêng / phát triển / 212 câu / ngoài kho), đầu-cuối (vẫn ngưỡng cũ), bộ độc lập — cần PyTorch. `pipeline_summary.json`
thêm trường `partial_remeasure` (phần đã đo lại, giữ qua `--summary-only`). Bản cũ: `artifacts/archive/before_v539/`.
Sửa lỗi code (người dùng: "sửa lỗi trong các file code"): (1) `start_ai.py` coi index là cũ khi BẤT KỲ ảnh nào (kể cả
ảnh Test, không vào index) có giờ sửa mới hơn file index — giải nén bản nộp là đủ kích hoạt dựng lại, làm index mất 57
ảnh research-only và lệch ngưỡng; nay chỉ dựng lại khi chưa có index hoặc có ảnh Reference/Validation MỚI chưa vào index.
(2) Cùng lỗi ở gốc: `split_dataset.py --keep-existing` dựng split từ ảnh trên đĩa nên âm thầm bỏ ảnh research-only (chạy
`prepare_experiment.py` trên bản nộp sẽ đổi Validation/Test); nay dừng nếu ảnh thiếu nằm trong
`research_only_excluded.json` (ảnh bị cách ly vẫn bỏ khỏi split như trước). (3) `build_image_index.py` giữ nguyên index
khi ảnh trong index là ảnh research-only vắng trên máy (`--force` để vẫn build). Đã thử trên bản nộp giải nén (mọi ảnh
được `touch` cho mới hơn index): start_ai không dựng lại, split_dataset / run_pipeline dừng kèm giải thích,
build_image_index giữ index — split và index giống bản gốc từng byte; trên thư mục dự án đủ ảnh split_dataset vẫn chạy và
cho split y hệt. (4) `recog_common.extract_features` lỗi `ValueError` với đường dẫn tương đối -> `.resolve()`.
(5) Bỏ 7 import không dùng (ai_engine `html`/`defaultdict`/`Optional`, web_app `json`, open_world_engine `Path`,
ablation_open_set `numpy`, split_dataset `urlparse`). Quét cả 48 file `.py` (tên chưa định nghĩa, định nghĩa trùng,
SyntaxWarning) không còn vấn đề; 59 + 15 + 4 kiểm thử vẫn qua.
Đợt sửa thứ hai (người dùng: "tiếp tục sửa code"): (6) `analyze()` báo người dùng "không khớp … trong 50 địa danh"
— nay lấy đúng số địa danh (62). (7) `general_knowledge_engine._save_wiki_cache` ghi file NGOÀI khoá và mọi luồng /
tiến trình dùng chung một `wiki_cache.tmp` -> có thể hỏng cache; nay ghi trong khoá, file tạm riêng mỗi tiến trình
(thử 8 luồng × 50 lần lưu: file đọc được, đủ 400/400 mục, không sót file tạm). (8) `run_pipeline.py --summary-only` trên
bản nộp (không kèm `pipeline_logs/`) ghi đè kết quả hồi quy 15/15 bằng "chưa chạy"; nay giữ số đã ghi. (9) Bỏ 83 dòng
code chết trong ai_engine (`vlm_caption` — nạp riêng một mô hình BLIP captioning, `wikipedia_lookup` — nhận bài
Wikipedia đầu tiên không kiểm tên; không nơi nào gọi, open_world_engine / general_knowledge_engine đã thay).
Đã rà và KHÔNG thấy lỗi: luồng `analyze`, bộ đệm nhận diện (có khoá, xoá khi đổi index), `app.js` (huỷ request khi
đổi ảnh, thời hạn chờ, chống bấm chồng), `open_world_engine` (kiểm tên trước khi nhận bài Wikipedia), các chỗ lấy phần
tử đầu danh sách trong fast_qa_engine / general_knowledge_engine (đều đã chặn rỗng). Web chưa chạy thử được vì máy
không nạp được PyTorch.
(13/10) `fast_qa_engine.py` hiện 330 lỗi Pylance trong VS Code — đều do cài đặt chung `typeCheckingMode: "strict"`
(277 "kiểu chưa biết", 53 "thiếu chú thích kiểu"), không có lỗi chạy. Thêm chú thích kiểu (bí danh `Place` / `Row` /
`Answer` = `dict[str, Any]`, kiểu tham số / trả về cho 30 hàm, kiểu cho dữ liệu JSON và biến khởi tạo rỗng) -> Pylance
strict 0 lỗi; hành vi không đổi: 62 kiểm thử + 15 hồi quy qua, QA 212 / phát triển / giữ riêng 0,9623 / 0,8731 / 0,880,
nhầm ngoài kho 3/868 — trùng từng số với pipeline V5.39. Web đã chạy thử thật (cổng 5057) sau các đợt sửa: đạt.
(13/10) Giao diện tách thành MỘT file web riêng `HCM_TourVQA.html` (người dùng chọn "1 file HTML mở trực tiếp"): ghép
`templates/index.html` + `static/style.css` + `static/app.js` (bản cũ chuyển vào `archive/giao_dien_cu_truoc_v539/`).
Mở qua máy chủ thì gọi cùng địa chỉ; bấm đúp mở từ ổ đĩa (file://) thì hiện ô "Máy chủ AI" (mặc định
http://127.0.0.1:5000, lưu trong trình duyệt). `web_app.py` trả file này ở "/" và chỉ cho thêm nguồn `Origin: null`
(trang mở từ file) gọi `/api/*` — trang web lạ vẫn bị chặn. Thử trên máy chủ thật: "/" trả đúng file mới, Origin null
-> được phép, nguồn lạ -> không, hỏi ảnh Nhà thờ Đức Bà từ trang file -> đúng; JS 5/5 (thêm kiểm thử chế độ mở từ
file), Python 62/62. make_submission đóng gói `*.html` (bắt buộc có HCM_TourVQA.html).
Sau đó người dùng muốn "tách lẻ" vào thư mục web riêng trong dự án (chọn "Thư mục web/ trong dự án"): tách lại thành
`web/index.html` + `web/style.css` + `web/app.js` (đường dẫn tương đối nên bấm đúp `web/index.html` vẫn chạy); `web_app.py`
phục vụ thư mục này (`static_folder=web`, `static_url_path=""`, không cache lâu); bản 1 file chuyển vào
`archive/giao_dien_cu_truoc_v539/HCM_TourVQA_1_file.html`; kiểm thử JS đọc `web/app.js`; make_submission đóng gói `web/`.
(13/10) Sửa lỗi VS Code báo trong `start_ai.py`, `web_app.py`, `visual_qa.py` (Pylance strict: 51 lỗi kiểu + 4 lỗi khác)
-> 0 lỗi Pylance: `reconfigure()` chỉ gọi khi luồng là `io.TextIOWrapper` (None khi chạy pythonw); khai báo kiểu tại gốc
(`load_thresholds`, `open_upload`, `warmup`, `analyze`, `describe_unknown`); `open_world_engine.preload_model()` thay cho
gọi hàm riêng `_load_model` từ web_app; visual_qa nạp torch/transformers qua importlib (kiểu Any — khai báo kiểu của
transformers chưa đủ). LỖI THẬT tìm được khi đọc visual_qa: bỏ dấu làm "tường" (wall) và "tượng" (statue) cùng thành
"tuong" -> "Bức tường màu gì?" bị hỏi BLIP "the statue"; nay câu còn dấu quyết định (9/9 câu thử đúng; câu không dấu giữ
cách đoán cũ). 62 + 5 + 15 kiểm thử qua; máy chủ thật chạy đúng (health, trang chủ, hỏi ảnh Landmark 81).
(13/10) `run_pipeline.py`: 181 lỗi Pylance strict (180 kiểu + `reconfigure`) -> 0. Hàm `sub(d, key)` có kiểu thay cho
`(d.get(k) or {})` (12 chỗ), `load()` luôn trả dict (mọi chỗ gọi đã `or {}`), kiểu cho 7 hàm, `Sequence` cho danh sách lệnh.
Không có lỗi logic; bảng `--summary-only` in ra và `pipeline_summary.json` giống hệt trước khi sửa (trừ thời điểm tạo).
(13/10) Pylance strict -> 0 lỗi ở ba file còn lại, chỉ thêm kiểu, không đổi hành vi: `recognition_core.py` 336 lỗi
(bí danh `FloatArray` / `IntArray` / `BoolArray`; tham số bị gán lại kiểu khác đổi tên; R, Z… là ký hiệu toán nên tắt
quy tắc "hằng số viết hoa bị gán lại" cho riêng file này) — so với bản gốc trên đặc trưng thật (decide_batch, sweep,
legacy V5.6 từng ảnh Test, ngưỡng, độ đo): giống hệt ở 500/500 phép so. `general_knowledge_engine.py` 312 lỗi (hàm `_sub`
có kiểu cho JSON của Wikipedia / practical_info; `_is_about_place` thành hàm công khai `is_about_place` vì
open_world_engine dùng nó) — trả lời 1.903 câu (kho 605 câu + giữ riêng + phát triển + độc lập + 14 câu ngoài kho × 62
địa danh; chặn mạng, chỉ dùng cache Wikipedia) trước và sau khi sửa: giống hệt từng câu. `open_world_engine.py` 216 lỗi
(torch / transformers nạp qua importlib như visual_qa) — so với bản gốc: giống hệt ở 27.699 phép so (kiểm tên bài Wikipedia 130 ứng viên × 52 tiêu đề,
trích câu trả lời từ 17 bài × 305 câu hỏi, run_open_world với VLM giả lập) và khi nạp THẬT SmolVLM mô tả 2 ảnh lạ.
62 + 15 + 5 kiểm thử qua.

**V5.37 (11/10) — sửa hỏi đáp trả sai, đo bộ độc lập, đóng gói bản nộp có số phiên bản.** Người dùng: "sửa QA
trả sai, hoàn thiện đánh giá độc lập và đóng gói bản nộp đúng phiên bản".
(1) Sửa hỏi đáp — DÙNG tập giữ riêng, tập phát triển và câu ngoài kho để tìm lỗi, nên từ đây số trên ba tập đó LẠC
QUAN (ghi rõ trong `run_pipeline.py`): `rerank_intent_answer` (ai_engine) xếp lại các ứng viên cùng ý định bằng
MiniLM, chỉ đổi câu khi hơn ≥ 0,05 (`INTENT_RERANK_MARGIN`); `kb_direct` cho câu "là gì / ở đâu" trả đúng cặp
hỏi–đáp trong kho thay cho mô tả chung; ý định thực tế mới `services` ("khách sạn giá rẻ", "nhà nghỉ", "quán ăn
gần"… — so theo ranh giới từ, vì so chuỗi con bắt nhầm "nhà nghĩa", "chó nghiệp vụ") không còn khớp vào hỏi–đáp
của 3 khách sạn mới; thêm cụm vé ("miễn vé", "giảm vé", "vé người lớn/trẻ em"); chặn "theo kiểu" khỏi ý định năm
xây; đổi chữ 3 câu hỏi kho chen vào câu "có từ khi nào" (đôi rồng Nhà Rồng, tên Thảo Cầm Viên, đền Hùng Vương).
Kết quả: tập giữ riêng 0,800 → 0,860, phát triển 0,836 → 0,873, câu ngoài kho 11 → 3/868 (còn "mùa nào đẹp nhất",
để nguyên), tập 212 câu 0,958 (giữ), hồi quy 15/15, câu nguyên văn V5.34–36 đủ, câu tự diễn đạt 22/24 · 3/5 · 7/8;
đầu-cuối 0,673 → 0,696 (sai 0,149 → 0,126; câu hỏi đầu-cuối lấy từ tập giữ riêng nên cũng lạc quan). Nhận diện
không đổi (tái lập đúng V5.34). Bản trước khi sửa: `artifacts/archive/legacy/before_v537/`.
(2) Bộ độc lập (`metadata/qa_test_independent.json`, mục 8 "Việc tiếp theo"): người dùng chọn "một trợ lý AI
riêng viết mù" — một phiên Claude con, không được xem kho hỏi–đáp, metadata hay code, tự tra 19 nguồn web
(vi.wikipedia 48/186 câu), viết 196 câu: 186 câu trả lời được (3 câu × 62 địa danh) + 10 câu kho không có; khoá
(`frozen`, SHA-256 86fe47cb01ac…) TRƯỚC khi chạy, tôi không đọc câu nào trước khi chấm, chạy MỘT lần trên mã
V5.37 như web (mô hình offline, Wikipedia khi có mạng). Chấm tự động theo từ khoá: đúng 0,608 · từ chối 0,172 ·
SAI 0,220; soát tay 160 dòng đúng/sai: 2 bị chấm oan ("Dược liệu Đông y" = thuốc Bắc; "xi măng cốt thép" = bê
tông cốt thép), 1 đúng nhầm (câu trả lời "khoảng 2 km" lạc đề nhưng có chữ "Giác Lâm"); tháp Gotama 70 m (kho)
so với 56 m (nguồn người viết) để là sai → **đúng 0,613 · từ chối 0,172 · SAI 0,215**; 10 câu kho không có: từ
chối đúng 4, bịa 6. Theo nhóm: 50 địa danh cũ 92/150 đúng, 12 mới 22/36. Theo đường trả lời (186 câu): luật ý
định 70 đúng/14 sai, khớp từ vựng 25/3, khớp nguyên văn 7/1, tìm kiếm ngữ nghĩa 10/21, Wikipedia không trả
được → từ chối 30. Tức là: (a) khoảng cách lớn với tập giữ riêng (0,860) vì câu hỏi tự nhiên của người ngoài
thường hỏi dữ kiện KHÔNG có trong kho (ngày vía, tầng Skydeck, tên cũ đường…); (b) khi đó tìm kiếm ngữ nghĩa
vẫn trả câu gần nhất → sai tự tin; luật "năm nào" trả năm xây cho câu hỏi sự kiện khác. Hướng sửa (chưa làm —
sửa theo bộ này làm nó mất giá trị): ngưỡng tin cậy cho tìm kiếm ngữ nghĩa hiệu chỉnh trên một tập khác, kiểm
tra câu trả lời có chứa thực thể/loại thông tin được hỏi; sau đó cần một bộ độc lập MỚI. Hạn chế: người viết là
AI, không phải người; 26% câu từ vi.wikipedia — cùng nguồn với kho nên dễ hơn câu từ báo chí.
`scripts/evaluate_independent_qa.py` nay ghi thêm `artifacts/independent_qa_eval.json` (kèm phiên bản, số tự
động `auto_only` và số sau soát tay).
(3) Đúng phiên bản: file `VERSION` (V5.37) — `/api/health` trả `version`, `run_pipeline.py` in và ghi vào
`pipeline_summary.json`; CSS/JS `?v=537`. `run_pipeline.py` dừng kèm giải thích nếu thiếu ảnh trong split
(`--allow-missing-images` để vẫn chạy). (4) `scripts/make_submission.py` đóng gói `../ban_nop/HCM_TourVQA_V5.37.zip`:
mã, dữ liệu, index, ngưỡng, DINOv2 fine-tune, kết quả đo, tài liệu; KHÔNG kèm 58 ảnh báo chí "research-only"
(danh sách `metadata/research_only_excluded.json`), `.hf_home` (web tự tải mô hình lần đầu), `.venv_gpu`,
checkpoint BLIP, `artifacts/archive`, `artifacts/backbones`, dữ liệu nháp; kèm `BAN_NOP.md` và
`MANIFEST_SHA256.txt`, tự kiểm tra zip sau khi ghi. (12/10, người dùng: không thêm file — bỏ `BAN_NOP.md` và
`MANIFEST_SHA256.txt`, hướng dẫn chạy bản nộp chuyển vào README.md mục "Chạy từ bản nộp (ZIP)".)

**V5.36 (9/10) — +48 cặp hỏi–đáp cho 8 địa danh V5.34 → kho 605 cặp (+302 so với V5.29, đạt mục tiêu 300).**
Người dùng "tiếp tục". Chỉ bổ sung cho địa danh thêm ở V5.34 (Kênh Nhiêu Lộc 11, Lê Thị Riêng 8, Cần Giờ 7, Đền Trần Hưng
Đạo 6, Giác Viên 4, Phụng Sơn 4, Nhị Phủ 4, Caravelle 4) từ chính bài đã lưu ở V5.34 (`wiki_sources_v536/`, cùng revid),
vì tập giữ riêng / phát triển chỉ có 50 địa danh gốc; tránh câu "năm nào/khi nào" cho mốc phụ (bài học V5.35). Spec
`new_landmarks_v536.json`; bỏ chi tiết tự mâu thuẫn (số loài thực vật Cần Giờ 150/220, chiều dài đường ven kênh, vốn giai
đoạn 2 kênh 495/524 triệu USD, số phòng Caravelle 13×5 ≠ 43). Kiểm tra nguyên văn 47/48 → đổi 1 câu ("bao nhiêu người"
bị định tuyến sang câu đếm người trong ảnh) → 48/48; câu tự diễn đạt lại V5.36 8/8. Phép thử V5.34 (24 câu tự diễn đạt)
tụt 21 → 19/24 vì 2 câu mới chen vào câu tự nhiên ("Diện tích công viên là bao nhiêu?" → câu 20% dịch vụ; "Con kênh này
dài mấy km?" → câu lưu vực 33 km²) → đổi chữ 2 câu hỏi kho → V5.34 trở lại 21/24, V5.36 còn 7/8 (phép thử V5.34 từ đây
không còn khách quan). Tập giữ riêng 0,800, phát triển 0,836, câu ngoài kho 11/868, đầu-cuối 0,673 — không đổi so với
V5.35; nhận diện giữ V5.34.

**V5.35 (8–9/10) — +86 cặp hỏi–đáp cho 15 địa danh cũ; thử thêm 6 địa danh nhưng KHÔNG dùng.** Người dùng
("tiếp", chọn "cả hai") muốn thêm địa danh và đủ +300 cặp so với V5.29. (1) Dữ liệu: `metadata/new_landmarks_v535.json`
(bài nguồn `wiki_sources_v535/`, tải bằng `scripts/fetch_wiki_sources.py`; kiểm tra trích dẫn
`add_landmarks_v534.py check --version v535`, nay hỗ trợ `extra_qa` cho địa danh đã có). 6 địa danh mới (trường Lê
Hồng Phong, trường Lê Quý Đôn, cầu Chữ Y, địa đạo Phú Thọ Hòa, bệnh viện Chợ Rẫy, khách sạn Grand — 76 cặp) nhưng
Commons chỉ còn 10–15 file/nơi → sau khi xem còn 3–12 ảnh/nơi (41 ảnh). (2) Quy tắc đặt trước trên Validation (chấm
chéo, FPR ≤ 0,10): thêm 6 nơi làm 62 lớp cũ giảm 117 → 113/168 (> 0,02) — do ngưỡng dịch và lớp nền mỏng hơn, không ảnh
cũ nào bị nhận thành lớp mới. Mô phỏng bỏ lớp (gán ảnh của lớp bị bỏ về lớp nền, hiệu chỉnh lại; "bỏ cả 6" tái lập đúng
117/168): không bỏ 1 lớp nào đạt; bỏ 2 lớp đạt với LHP+LQĐ / LHP+Grand (115) / LQĐ+Grand (114) → theo luật hòa (bỏ lớp
ít ảnh hơn) bỏ LHP + Grand; cấu hình thật 115/168. (3) Test đo một lần: 50 địa danh gốc 79/107, 12 địa danh V5.34 21/34,
4 địa danh V5.35 1/3, nhưng ảnh lạ bị nhận nhầm 13 → **15/93 = 0,161 > giới hạn 0,15** của người dùng → người dùng chọn
bỏ cả 4 địa danh còn lại, giữ hỏi–đáp bổ sung (quyết định dựa trên Test, như V5.30). Ảnh đã xem của 6 nơi ở
`vqa_dataset/data/_quarantine/v535_dropped/`, hỏi–đáp ở `dropped_after_validation` / `dropped_after_test_fpr` trong spec
— nạp lại khi có thêm ảnh. Nhận diện sau khi bỏ tái lập đúng V5.34 (split, lớp nền 271/52, ngưỡng giống hệt). (4) Hỏi–đáp
giữ lại: 86 cặp cho Dinh Độc Lập, Nhà thờ Đức Bà, Bưu điện, Chợ Bến Thành, Nhà hát, Bến Nhà Rồng, Bitexco, Landmark 81,
Nguyễn Huệ, Thảo Cầm Viên, Củ Chi, Ngọc Hoàng, Thiên Hậu (bài "Hội quán Tuệ Thành"), Bảo tàng Chứng tích, Bảo tàng Lịch
sử → kho 557 cặp (+254 so với V5.29; mục tiêu 300 không đạt vì bỏ 4 địa danh). Bỏ chi tiết tự mâu thuẫn trong bài (gạch
nhà thờ Toulouse/Marseille, người thiết kế Bưu điện, số ghế Nhà hát, bề rộng phố Nguyễn Huệ, số thú Thảo Cầm Viên, chiều
dài Củ Chi…). Kiểm tra nguyên văn lần đầu 134/137: đổi 2 câu ("chứa được bao nhiêu người" bị định tuyến sang câu hỏi nhìn
ảnh; "Vì sao gọi là Nhà Rồng" khớp câu cũ) và bỏ 1 câu (luật mốc thời gian luôn chặn) → 86/86; câu tự diễn đạt lại 3/5.
Đánh giá (đo một lần, không sửa theo kết quả): tập giữ riêng 0,810 → **0,800** (mất "Vườn thú này có từ năm nào?" — câu mới
"Tên Thảo Cầm Viên có từ khi nào? → 1956" được luật mốc thời gian chọn), tập phát triển 0,851 → 0,836, câu ngoài kho bị trả
lời nhầm 9 → 11/868, đầu-cuối 0,678 → 0,673. Bài học: thêm câu có mốc năm cho địa danh cũ làm luật "năm nào" chọn sai câu —
lần sau đặt câu hỏi kiểu "vì sao / ý nghĩa" cho các mốc phụ.

**V5.34 (8/10) — thêm 12 địa danh và 168 cặp hỏi–đáp (50 → 62 địa danh). SỐ LIỆU HIỆN HÀNH.**
Người dùng muốn "thêm 20 địa danh, 300 cặp câu hỏi". Kiểm tra nguồn mở: phần lớn công trình nổi tiếng còn
lại đã nằm trong tập ảnh lạ (63 nơi — dùng làm địa danh sẽ phá tập đánh giá) hoặc thiếu bài vi.wikipedia /
danh mục Commons → người dùng chọn "ít hơn nhưng chắc": 12 địa danh đủ cả hai nguồn.
(1) Hỏi–đáp: `metadata/new_landmarks_v534.json`, mỗi câu trả lời kèm câu trích NGUYÊN VĂN từ bài vi.wikipedia
đã lưu kèm revid (`metadata/wiki_sources_v534/`); `scripts/add_landmarks_v534.py check` từ chối nạp nếu trích
dẫn không có trong bài hoặc câu trả lời có con số không nằm trong trích dẫn (đã thử cài lỗi — bắt đủ 4 loại).
Bỏ các chi tiết đáng ngờ của bài (năm Hội nghị Diên Hồng ghi 1824, khoảng cách Ga Sài Gòn tới trung tâm, ranh
giới hành chính mới của Cần Giờ). 168 cặp (11–15/địa danh, bài ngắn thì ít câu) → kho 471 cặp.
(2) Ảnh: thu theo danh mục Commons như V5.9, chỉ tiêu 25/địa danh (lớp cũ: trung vị 19). Sửa collector: lô 50
tên file tiếng Việt dài vượt giới hạn URL (414) → chia lô theo độ dài. Xem lưới từng ảnh (~470 ảnh, 2 lượt), loại
cận cảnh/bàn thờ/tài liệu/chân dung/ảnh trùng cảnh, ảnh cỏ cây chung chung, kênh trước cải tạo (nhà ổ chuột), và
ảnh mà chủ thể là địa danh CŨ (Nhà hát cạnh Caravelle/Continental, Việt Nam Quốc Tự bên kênh) → 241 ảnh
(Caravelle 7, Nhị Phủ 13: danh mục hết ảnh dùng được). 10 nơi trước là lớp nền nay thành địa danh
(`collect_background.PROMOTED_TO_KNOWN`; ảnh lớp nền đã duyệt của chúng được xem lại như ảnh mới); cầu Thị Nghè,
cầu Kiệu, cầu Bông bỏ khỏi lớp nền (ảnh chụp cả lòng kênh — `OVERLAPS_KNOWN`); rà lại toàn bộ lớp nền theo 12
địa danh mới, phát hiện 2 ảnh Sheraton chụp cả Caravelle (cùng file Commons ở hai danh mục) → loại; tải bù lớp
nền (+54 ảnh đã xem) → 271 ảnh / 52 nơi (V5.29: 283 / 67). Kiểm tra trùng: 0 nhóm.
(3) Chia tập lớp mới (`split_dataset.py`, 50 lớp cũ giữ nguyên từng ảnh): gom theo TÁC GIẢ (mỗi file Commons có
URL riêng nên gom theo nguồn không bắt được ảnh cùng buổi chụp) và chỉ chuyển nguyên nhóm khi ép tập có ảnh —
bản đầu tách 1 ảnh khỏi nhóm 18 ảnh cùng người chụp để đưa vào Test (dễ giả), đã sửa trước khi đo. Hệ quả trung
thực: Đền Trần Hưng Đạo và Lê Thị Riêng KHÔNG có ảnh Test (gần như mọi ảnh của một người chụp).
(4) Đo (quy tắc đặt trước: hiệu chỉnh như cũ trên Validation, FPR ≤ 0,10, chấm chéo; Test đo một lần; báo cáo
riêng cũ/mới — `benchmark_landmark_50.json` khoá `by_group`):

| Test | V5.29 | V5.34 cả 62 | 50 cũ (cùng 107 ảnh) | 12 mới (34 ảnh) |
|---|---|---|---|---|
| Tự nhận đúng | 0,748 | 0,695 [0,61–0,77] | 0,729 (78/107; V5.29 80/107) | 0,588 [0,42–0,74] |
| Nhận sai địa danh | 0,028 | 0,028 | 0,037 | 0 |
| Top-5 / tự nhận hoặc 5 gợi ý | 0,991 / 0,972 | 0,972 / 0,950 | 0,981 / 0,953 | 0,941 / 0,941 |
| Ảnh lạ bị nhận nhầm | 0,118 (11/93) | 0,140 (13/93) [0,08–0,22] | | |
| Câu hỏi nêu đúng tên | 0,991 | 0,972 | 105/107 | 32/34 |

Không ảnh lạ nào bị nhận thành địa danh mới; lỗi của lớp mới đều là từ chối (Tao Đàn 1/4, Giác Viên 3/9 yếu nhất).
Hỏi–đáp: tập giữ riêng 0,810 và tập phát triển 0,851 không đổi; 168 câu mới hỏi nguyên văn 168/168 (lần đầu
167/168: "đông khách" rơi vào luật thời gian thực → đổi câu hỏi kho), 24 câu tự diễn đạt lại 21/24
(`scripts/check_new_landmarks_qa.py`, người viết = người soạn kho, không chỉnh theo kết quả). Câu ngoài kho bị
trả lời nhầm 0,71% → 1,04%: 50 địa danh cũ vẫn 5/700, 4 lượt mới ở địa danh mới ("khách sạn giá rẻ" → 3 khách
sạn, "miễn vé" → Ga Sài Gòn) — tập đánh giá nên không sửa. Đầu-cuối 214 cặp: 0,692 → 0,678 (do nhận diện 50 cũ).
Sao lưu: `artifacts/archive/before_v534/` (metadata, staging, lớp nền), `artifacts/archive/backup_before_v534/`
(index, ngưỡng, kết quả V5.29).

**V5.30 (8/10) — hai thử nghiệm cuối, KHÔNG dùng; hệ thống giữ V5.29.** (1) Fine-tune lại DINOv2-small
(cấu hình v1, 15 epoch) trên 692 ảnh Reference hiện tại: Validation 0,771 → 0,779 (+0,008 < 0,02) → không
dùng (`artifacts/archive/dinov2_ft_v3/`; lần chạy bị ngắt ở epoch 7 và 11, `--resume` chạy tiếp đúng). (2) Thêm góc
nhìn lật ngang + ô giữa 75% của mỗi ảnh vào index (index 1.106 → 3.318 dòng; ảnh truy vấn không đổi):
Validation chấm chéo 0,809 → 0,832 (FPR 0,100), đạt +0,02 — nhưng là biến thể tốt nhất trong 3 thử (lật
0,817, ô giữa 0,824) và hơn chỉ 3/131 ảnh. Test đo một lần: tự nhận đúng 0,748 → 0,738, ảnh lạ bị nhận nhầm
0,118 → **0,151** (vượt giới hạn 0,15 người dùng đặt), nhận sai địa danh 0,028 → 0,019, "kể cả 5 nút" giữ
0,972 → quay về V5.29. Lưu ý trung thực: quyết định quay lại dựa trên Test (vì vi phạm giới hạn ảnh lạ),
nên Test đã được dùng một lần để loại thay đổi này. Code giữ lại, tắt mặc định (`ai_engine.INDEX_VIEWS = ()`;
`build_image_index.py --no-views`, `prepare_experiment.py --no-index-views`; `recog_common.retrieval_R`
chấm chéo đúng cả khi index có nhiều góc nhìn một ảnh). Số liệu V5.30: `artifacts/archive/legacy/v530_views/`;
`run_pipeline.py` sau khi khôi phục tái lập đúng V5.29.

**V5.28 (6/10) — thêm 131 ảnh Validation vào index, hiệu chỉnh chấm chéo.**
Người dùng thử tay bộ ảnh Test và muốn nhận đúng hơn. Phân tích CHỈ trên Validation: lỗi chia đều giữa
"từ chối dù top-1 đúng" (0,115) và "top-1 sai" (0,107); nhận đúng phụ thuộc mạnh vào số ảnh mẫu — địa danh
≤ 8 ảnh Reference 0,50, ≥ 15 ảnh 0,86; bớt ngẫu nhiên 15/30/45% ảnh Reference (hiệu chỉnh lại mỗi lần)
làm nhận đúng giảm 0,028/0,060/0,095. Nguồn ảnh mẫu có sẵn, không cần tải: 131 ảnh Validation (+22%).
Cách làm: index = Reference + Validation + lớp nền (1.013 ảnh); ngưỡng vẫn hiệu chỉnh trên Validation
nhưng mỗi ảnh Validation được chấm với index BỎ phần (1/5) chứa nó — ảnh gần trùng (cosine > 0,92) luôn
cùng phần; ảnh lạ Validation chấm với index đầy đủ. Quy tắc đặt trước: dùng khi nhận đúng Validation (chấm
chéo, FPR ≤ 0,10) hơn ≥ 0,02. Validation: **0,779 → 0,817**, nhận sai địa danh 0,031 → 0,015, FPR 0,100
→ đạt → dựng lại + đo Test MỘT lần:

| Test (107 + 93 ảnh lạ) | V5.22–V5.27 | **V5.28** |
|---|---|---|
| Tự nhận đúng | 0,720 [0,63–0,80] | **0,766** [0,68–0,84] |
| Từ chối oan | 0,262 | **0,196** |
| Nhận sai địa danh | 0,019 (2 ảnh) | 0,037 (4 ảnh) |
| Ảnh lạ bị nhận nhầm | 0,129 | 0,129 |
| Tự nhận đúng hoặc đúng trong 5 nút gợi ý | 0,963 | 0,953 |
| Top-1 closed-set / top-5 | 0,879 / 0,981 | 0,869 / 0,981 |
| AUROC điểm / margin | 0,868 / 0,865 | 0,864 / 0,876 |
| Đầu-cuối 214 cặp: đúng / sai / không trả lời | 0,664 / 0,140 / 0,196 | **0,692** / 0,149 / 0,159 |

77 → 82/107 ảnh: 6 ảnh chỉ bản mới đúng, 1 ảnh chỉ bản cũ đúng (Chùa Vĩnh Nghiêm nay bị từ chối) —
McNemar p = 0,125, CHƯA có ý nghĩa thống kê với 107 ảnh; nhưng cùng chiều với Validation (+0,038) và
với đường cong "bớt ảnh mẫu" ở trên. Đổi lại: thêm 2 ảnh bị nhận nhầm địa danh (Cột cờ Thủ Ngữ → Landmark
81, Suối Tiên → Lăng Ông Bà Chiểu) — ảnh nhận nhầm không hiện nút gợi ý nên chỉ số "kể cả 5 nút" giảm
0,963 → 0,953. Ngưỡng mới: w = 1,0, T = 0,726, M = 0,079, nền −0,009. Hỏi đáp không đổi. Hệ quả: Validation
không còn "sạch" cho thí nghiệm mới trừ khi chấm chéo (mục "Pipeline thực nghiệm"). Trước khi đổi:
`artifacts/archive/backup_before_v528/`; tái lập số cũ: `prepare_experiment.py --reference-only-index`.

**V5.26 (6/10) — yêu cầu "tăng tốc độ nhận diện và độ chính xác".**

1. **Ảnh điện thoại chụp dọc bị đưa vào mô hình nằm ngang (đã sửa).** Điện thoại lưu ảnh dọc dưới
   dạng điểm ảnh nằm ngang + thẻ EXIF Orientation; trình duyệt hiện đúng chiều nhưng hệ thống trước
   đây bỏ qua thẻ này. Nay `ai_engine.prepare_image` xoay ảnh theo thẻ trước khi vào CLIP/DINO (và
   VLM). Không ảnh nào trong dataset có thẻ xoay (đã kiểm tra mọi thư mục) → index, ngưỡng và mọi số
   liệu không đổi: tính lại đặc trưng của toàn bộ 131 + 170 ảnh Validation và 107 + 93 ảnh Test cho
   kết quả **giống hệt từng bit** với cache. Mức ảnh hưởng (chỉ đo, không chọn gì theo nó): lưu 107 ảnh
   Test đã biết theo kiểu ảnh chụp dọc (xoay 90° + thẻ Orientation = 6):

   | | Tự nhận đúng | Đúng trong top-5 |
   |---|---|---|
   | Trước V5.26 (mô hình thấy ảnh nằm ngang) | 0,178 | 0,925 |
   | V5.26 (= ảnh thẳng) | **0,720** | **0,981** |

   Chỉ ảnh có thẻ xoay mới bị ảnh hưởng (thường là ảnh chụp dọc; ảnh ngang hoặc ảnh đã qua phần mềm
   chỉnh sửa thường không có thẻ), nên số này là mức mất của riêng nhóm ảnh đó, không phải của mọi ảnh.
2. **Fine-tune DINOv2 bản v2 (8/12 khối, 25 epoch) — đã thử, KHÔNG dùng.** Quy tắc đặt trước: dùng khi
   nhận đúng Validation (FPR ≤ 0,10) hơn bản đang dùng ≥ 0,02. Validation: nhận đúng 0,779 → **0,733**
   (FPR 0,100 → 0,094), top-1 closed-set bằng nhau 0,893, từ chối oan 0,191 → 0,229, AUROC margin
   0,873 → 0,870 → giữ v1 (`artifacts/dinov2_ft`), không chạy Test. Học thêm khối và lâu hơn không giúp
   (train_acc 0,983 mà Validation kém hơn — có thể do học quá khớp 882 ảnh Reference). `finetune_dino.py`
   nay có `--unfreeze --epochs --baseline --max-fpr --out`, tính lại phần CLIP (ảnh lạ Validation đã là
   170), không ghi đè mô hình đang dùng, và `--resume` (checkpoint mỗi epoch), `--keep-awake`, `--log`:
   lần chạy đầu mất ở epoch 13/25 vì laptop ngủ 78 phút + lệnh nền hết giới hạn 2 giờ; chạy lại 54 phút
   CPU, epoch 1–13 trùng khớp lần đầu. Mô hình: `artifacts/archive/dinov2_ft_v2/`, báo cáo
   `artifacts/archive/dino_finetune_dinov2_ft_v2.json`.
3. **Đã thử, KHÔNG dùng** (quy tắc đặt trước, chỉ Validation):
   - Lượng tử hoá int8 (động, lớp Linear) CLIP + DINO (`scripts/compare_quantized.py`): forward nhanh
     gần gấp đôi (CLIP 43 → 20 ms, DINO 42 → 26 ms) nhưng nhận đúng Validation 0,779 → 0,756 (giảm 0,023
     > mức cho phép 0,01; FPR cùng 0,10). Cosine vector int8 so với fp32 chỉ 0,978 (CLIP) / 0,948 (DINO).
   - Giải mã JPEG thẳng ở độ phân giải thấp (`ai_engine.open_upload`, JPEG draft): nhanh thêm ~20 ms với
     ảnh 12 MP nhưng đổi 4/200 quyết định trên ảnh Test phóng lên 12 MP → không gắn vào web.
   - Số luồng torch: 6 (mặc định, = số nhân) nhanh nhất; 12 hoặc 4 luồng chậm hơn.

Tốc độ: mục 3 "Tốc độ xử lý" (V5.26).

**V5.24 (6/10) — yêu cầu "nhận đúng ~0,95, ảnh lạ < 0,15": 5 nút gợi ý.** Phân tích trên Validation
(131 + 170 ảnh lạ, mô hình V5.22): kể cả KHÔNG từ chối ảnh nào, top-1 chỉ 0,901 (Test 0,879) — trần
của mô hình hiện tại, nên TỰ ĐỘNG 0,95 không đạt được bằng chỉnh ngưỡng; giữ ảnh lạ dưới 0,15 thì tự
nhận đúng khoảng 0,74–0,80. Lỗi top-1 trên Test rải đều (13 ảnh sai ở 13 địa danh khác nhau). Mức
ngưỡng giữ nguyên FPR ≤ 0,10 trên Validation: với 170 ảnh lạ, cận trên khoảng tin cậy 95% của mức này
≈ 0,15 — đúng giới hạn người dùng đặt (số Test theo từng mức đã in khi phân tích nhưng KHÔNG dùng để
chọn). Người dùng chọn hướng: ảnh bị từ chối hiện **5** nút gợi ý "Là …?" thay vì 3
(`ai_engine.SUGGESTION_COUNT`, gửi kèm `suggestion_count` cho `static/app.js`; không vượt
`MENTION_TOPK` = 5 nên bấm nút nào cũng được nhận). Chỉ số mới trong `evaluate_landmark_50.py`:
**tự nhận đúng HOẶC địa danh đúng nằm trong các nút gợi ý** (người dùng bấm 1 lần):

| | Tự nhận đúng | + đúng trong 3 nút | + đúng trong 5 nút | Ảnh lạ bị nhận nhầm |
|---|---|---|---|---|
| Validation | 0,779 | 0,939 | **0,947** | 0,100 |
| Test | 0,720 | 0,944 | **0,963** | **0,129** |

Kiểm tra luồng web (Flask test client): ảnh Test Bưu điện bị từ chối, địa danh đúng ở hạng 4 → có
trong 5 nút (3 nút cũ thì không) → bấm → trả lời đúng về Bưu điện, ghi rõ dựa vào tên người dùng chọn.
Lưu ý khi báo cáo: 0,96 là "tự nhận hoặc người dùng chọn 1 lần trong 5 gợi ý", KHÔNG phải nhận diện
tự động; tự động hiện là 0,72 (Test). Muốn tăng phần tự động cần mô hình mạnh hơn hoặc thêm dữ liệu
(đã đề xuất: CLIP ViT-L/14 / SigLIP, GPS trong ảnh — chưa làm).

**V5.22 (5/10) — giảm trả lời nhầm ảnh lạ: Validation có nhiều ảnh lạ hơn. SỐ LIỆU NHẬN DIỆN HIỆN
HÀNH.** V5.20 chốt ngưỡng "ảnh lạ bị nhận nhầm ≤ 10%" trên chỉ 95 ảnh lạ Validation (sai số ~±6
điểm) và Test ra 15%. Thêm 21 công trình TP.HCM mới CHỈ vào `unknown_validation/`
(`collect_unknown_test.py collect --validation-extra-only`; danh sách `UNKNOWN_VALIDATION_ONLY` —
chùa, đình, miếu, trường/công sở kiểu Pháp, cao ốc, cầu — lấy từ danh mục Commons chưa dùng ở bất kỳ
tập nào; bỏ nơi sát địa danh đã biết và nơi trùng lớp nền; script kiểm tra trùng cả 50 địa danh lẫn
lớp nền). Xem từng ảnh: giữ 75/123 — loại sự kiện / hội nghị / biểu diễn, thiết bị, ảnh tư liệu đen
trắng, bảng chữ, ảnh gần trùng, và 3 ảnh có địa danh đã biết lọt khung (bưu thiếp cổ chụp Chợ Bến
Thành; Bitexco ở hậu cảnh ×2). Validation: 131 ảnh đã biết + **170 ảnh lạ (42 địa danh)**; Test giữ
nguyên 107 + 93 (21 địa danh); 0 nhóm trùng giữa các bộ. Cùng mô hình, cùng index, hiệu chỉnh lại
(quy tắc đặt trước: dùng ngưỡng mới bất kể Test, vì chỉ thêm dữ liệu hiệu chỉnh): w = 0,5 · T =
0,7375 · M = 0,0852 · B = −0,0483 (lớp nền được bật lại).

| Test (107 + 93) | V5.20 (95 ảnh lạ hiệu chỉnh) | **V5.22** (170) |
|---|---|---|
| Ảnh lạ bị nhận nhầm (FPR) | 0,151 (14/93) | **0,129** (12/93) [0,08–0,21] |
| Nhận đúng ảnh đã biết | 0,729 (78/107) | 0,720 (77/107) [0,63–0,80] |
| Nhận sai địa danh / Top-5 | 0,019 / 0,981 | 0,019 / 0,981 |
| Câu hỏi nêu đúng tên / ảnh lạ + tên ngẫu nhiên | 0,981 / 0,247 | 0,981 / 0,226 |

Bớt 2 ảnh lạ bị nhận nhầm, mất 1 ảnh đã biết — thay đổi nhỏ (trong sai số), nhưng FPR Test gần mục
tiêu 10% hơn vì ngưỡng ước lượng trên nhiều ảnh lạ hơn. Đầu-cuối với ngưỡng V5.22 (đo 6/10 bằng
`run_pipeline.py`, cùng 214 cặp; chỉ đo): đúng 0,664 (V5.21 ở ngưỡng V5.20: 0,668), trả lời sai 0,140,
không trả lời 0,196; **ảnh lạ bị trả lời 0,143 → 0,122**; câu ngoài kho trả lời bằng kho 0,6%. Ảnh lạ còn bị nhận nhầm chủ yếu thành Chợ Bến
Thành, Landmark 81, Bưu điện, Nguyễn Huệ, Bitexco (chợ / cao ốc / nhà kiểu Pháp khác). Muốn giảm tiếp:
thêm ảnh lớp nền đúng các loại này (`collect_background.py collect --per 12`, xem từng ảnh) hoặc chọn
mức FPR thấp hơn (`prepare_experiment.py --skip-unknown-download --max-fpr 0.05`, đổi lại nhận đúng
thấp hơn — Validation V5.20: 0,664 tại 5%).

**V5.20 (5/10) — ưu tiên NHẬN ĐÚNG ảnh đã biết (yêu cầu của người dùng).** Đổi mục tiêu hiệu chỉnh: thay vì điểm cân bằng, tối đa nhận đúng với ràng buộc ảnh lạ bị nhận
nhầm ≤ 10% trên Validation (`--max-fpr 0.1`, chốt TRƯỚC khi xem Test). Dưới mục tiêu này so DINOv2
gốc với bản fine-tune của V5.19 trên Validation (`archive/script_cu/scripts/compare_operating_points.py`,
`artifacts/operating_points.json`; quy tắc đặt trước: dùng bản fine-tune nếu nhận đúng hơn ≥ 0,02):

| Validation: nhận đúng · FPR | DINOv2 gốc | DINOv2 fine-tune |
|---|---|---|
| FPR ≤ 0,05 | 0,649 · 0,042 | 0,664 · 0,042 |
| **FPR ≤ 0,10 (đã chốt)** | 0,733 · 0,084 | **0,779 · 0,095** |
| FPR ≤ 0,15 | 0,748 · 0,147 | 0,817 · 0,147 |
| FPR ≤ 0,20 | 0,771 · 0,200 | 0,832 · 0,190 |

→ bản fine-tune hơn ở mọi mức; tại mức đã chốt +0,046 → dùng. Dựng lại index bằng mô hình mới,
hiệu chỉnh trên Validation (w = 0,5 · T = 0,741 · M = 0,090 · lớp nền tắt), đo Test MỘT lần (cùng
107 + 93 ảnh; `artifacts/archive/benchmark_landmark_50_v520.json`):

| Test | V5.18 | **V5.20** |
|---|---|---|
| Nhận đúng ảnh đã biết | 0,692 | **0,729** [0,64–0,80] (78/107) |
| Từ chối oan | 0,271 | 0,252 |
| Nhận SAI địa danh | 0,037 | **0,019** |
| Top-1 closed-set / Top-5 | 0,879 / 0,953 | 0,879 / **0,981** |
| Ảnh lạ bị nhận nhầm (FPR) | **0,097** | 0,151 [0,09–0,24] (14/93) |
| AUROC điểm / margin | 0,803 / 0,827 | **0,868 / 0,865** |
| Câu hỏi nêu đúng tên địa danh | 0,953 | **0,981** |

Đọc trung thực: nhận đúng +4 ảnh (trong khoảng tin cậy), nhận sai địa danh giảm một nửa, top-5 gần
tuyệt đối, và AUROC (không phụ thuộc ngưỡng) tăng rõ — mô hình tách ảnh đã biết/ảnh lạ tốt hơn thật.
Cái giá: FPR Test 0,15, cao hơn mức 0,10 chốt trên Validation (Validation chỉ 95 ảnh lạ; khoảng
tin cậy Test 0,09–0,24). Ảnh lạ bị nhận nhầm: Chợ Bến Thành ×2, Landmark 81 ×2, Bưu điện, Nguyễn Huệ,
Bitexco…

**Đầu-cuối (ảnh + câu hỏi → câu trả lời), cùng 214 cặp của mục 4** (`scripts/evaluate_end_to_end.py
--tag v520` → `artifacts/archive/benchmark_end_to_end_v520.json`; tập giữ riêng dùng lần thứ 6, chỉ đo):
đúng 0,659 → 0,664 (+1 cặp), trả lời sai 0,131 → 0,150, ảnh lạ bị trả lời 0,068 → 0,143. Từng cặp:
14 cặp trước bị từ chối nay được trả lời — 6 đúng, **8 đúng địa danh nhưng tầng hỏi đáp trả lời
sai**; 5 cặp đúng nay bị từ chối; 3 cặp nhận sai địa danh nay bị từ chối. Tức là mức tăng nhận diện
CHƯA thành mức tăng câu trả lời đúng: với các ảnh mới nhận được, nút thắt là tầng hỏi đáp — sửa
cần một tập câu hỏi phát triển MỚI (không sửa theo tập giữ riêng). Người dùng quyết định giữ V5.20
hay quay lại V5.18 (dưới đây). Muốn ít nhận nhầm hơn: `prepare_experiment.py --skip-unknown-download --max-fpr 0.05`
(quyết định theo mức chấp nhận được, không theo số Test ở đây). Quay về V5.18: đặt
`RETRIEVAL_DINO_MODEL=facebook/dinov2-small` (cả khi chạy web), chạy `prepare_experiment.py
--skip-unknown-download --balanced` (bản sao lưu: `artifacts/archive/backup_before_v520/`). Từ V5.20
`--max-fpr 0.1` là mặc định của `prepare_experiment.py`. Web nạp mô hình mới tự động (`ai_engine.py` dùng
`artifacts/dinov2_ft` khi thư mục tồn tại; đường dẫn tương đối nên vẫn khớp khi chuyển máy).

**V5.19 (5/10) — fine-tune DINOv2-small (thử theo mục tiêu cân bằng: chưa đạt; dùng ở V5.20)**
(`scripts/finetune_dino.py`). Học lại
4/12 khối cuối của DINOv2-small (phần DINO của vector truy hồi; CLIP giữ nguyên) trên đúng ảnh của
image index (599 ảnh Reference + 283 ảnh lớp nền = lớp 51), CosFace, 15 epoch, cấu hình cố định từ
trước, đánh giá MÔ HÌNH CUỐI (không chọn epoch) qua cùng luật quyết định + dò ngưỡng
(`artifacts/dino_finetune.json`). Validation (131 + 95):

| | DINOv2 gốc (đang dùng) | DINOv2 fine-tune |
|---|---|---|
| Nhận đúng ảnh đã biết | 0,725 [0,64–0,79] | **0,802** [0,73–0,86] |
| Từ chối oan | 0,252 | **0,168** |
| Top-1 closed-set | 0,855 | **0,893** |
| Ảnh lạ bị nhận nhầm (FPR) | **0,063** | 0,105 |
| Cân bằng | 0,831 | 0,848 (+0,017) |
| AUROC điểm / margin | 0,783 / 0,851 | **0,843 / 0,874** |

Quy tắc đặt trước (đổi khi cân bằng hơn ≥ 0,02 và AUROC margin không kém) KHÔNG đạt (+0,017) →
không đổi, KHÔNG chạy Test. Tín hiệu đáng chú ý: mọi chỉ số không phụ thuộc ngưỡng (closed-set,
AUROC) đều tăng — fine-tune tách các địa danh giống nhau tốt hơn, nhưng ở điểm làm việc hàm dò
chọn thì đổi 10 ảnh đã biết nhận đúng thêm lấy 4 ảnh lạ bị nhận nhầm thêm. Không chỉnh cấu hình
rồi thử lại trên CÙNG Validation (sẽ thành chọn theo Validation); muốn dùng thì cần đánh giá lại
trên ảnh Validation MỚI (vd ảnh tự chụp, mục 10 "Việc tiếp theo"). Mô hình giữ ở
`artifacts/dinov2_ft/` (85 MB); dùng thử: đặt `RETRIEVAL_DINO_MODEL` = đường dẫn TUYỆT ĐỐI tới
thư mục này (cả khi chạy web) rồi `prepare_experiment.py --skip-unknown-download --keep-split` —
index, ngưỡng ghi tên mô hình nên web tự bỏ index/ngưỡng không khớp. Huấn luyện 35 phút trên CPU: từ
5/10 Smart App Control của Windows chặn DLL của torch bản CUDA trong `.venv_gpu` (torch CPU của
web không bị ảnh hưởng) — muốn dùng GPU lại phải tắt tính năng này trong Windows Security.

**V5.18 (4/10) — chùa/hội quán bị từ chối oan nhiều nhất; +13 ảnh Reference.** Phân tích trên VALIDATION (không dùng Test): ảnh tôn giáo (chùa, hội quán, lăng, đền,
nhà thờ — 44/131 ảnh) bị từ chối oan 45% so với 16% ở nhóm còn lại, gần như toàn bộ vì margin
nhỏ (lớp 1 – lớp 2), và 14/20 ảnh bị từ chối có top-1 ĐÚNG: các chùa trong tập 50 giống nhau
(Giác Lâm lẫn Ôn Lăng, Nghĩa An lẫn Ngọc Hoàng). Không hạ margin riêng cho nhóm này (44 ảnh dễ
quá khớp); thử hai hướng:
- **Đã thử, KHÔNG dùng: logistic regression thay kNN** (`scripts/compare_recognition_heads.py`) —
  học trên chính vector của image index (586 ảnh + 283 ảnh lớp nền), C chọn bằng kiểm định chéo
  trên ảnh Reference, cùng luật quyết định và cùng cách dò ngưỡng. Validation: nhận đúng 0,664 so
  với 0,718 của kNN, closed-set 0,832 / 0,863, cân bằng 0,795 / 0,827 (AUROC điểm cao hơn 0,847 /
  0,787 nhưng margin không hơn). Quy tắc đặt trước (đổi khi cân bằng hơn ≥ 0,02) → giữ kNN, không
  chạy Test.
- **+13 ảnh Reference** cho 7 chùa/hội quán/đền: Flickr CC qua Openverse (tiêu đề/tag phải nêu
  tên nơi; tối đa 4 ảnh/tác giả), xem từng tấm — giữ 13/101 (loại cận cảnh tượng, bàn thờ, nhang,
  nội thất, ảnh tư liệu đen trắng). Bắt được 3 lỗi nguồn: ảnh Flickr "Thien Hau Temple" là **Quảng
  Triệu Hội Quán** (biển 廣肇會館) → loại; ảnh "Thien Hau Pagoda" là **Hội quán Ôn Lăng** (biển
  "CHÙA ÔN LĂNG") → chuyển nhãn; và tác giả Flickr "Gary Lee Todd" chính là "Gary Todd" có ảnh
  trong Validation/Test của Giác Lâm, Xá Lợi, Nghĩa An… → loại toàn bộ ảnh của tác giả này ở các
  địa danh đó (cùng chuyến chụp = rò rỉ; bộ lọc tác giả ban đầu so 2 từ đầu nên để lọt). Kết quả
  thêm: Ngọc Hoàng +5, Vĩnh Nghiêm +3, Giác Lâm/Xá Lợi/Ôn Lăng/Lăng Ông/Mariamman +1; Nghĩa An,
  Việt Nam Quốc Tự, Thiên Hậu 0 (không còn ảnh dùng được). 837 ảnh, 0 nhóm trùng.
- So sánh trên CÙNG Validation (131 + 95) và Test (107 + 93), mỗi bên tự hiệu chỉnh ngưỡng
  (`artifacts/benchmark_landmark_50_{before,after}_refs_v518.json`):

| | Trước (V5.16b) | Sau (V5.18) |
|---|---|---|
| Validation: cân bằng | 0,827 | 0,831 |
| Test: nhận đúng ảnh đã biết | 0,664 | **0,692** [0,60–0,77] |
| Test: từ chối oan / nhận sai lớp | 0,299 / 0,037 | 0,271 / 0,037 |
| Test: ảnh lạ bị nhận nhầm (FPR) | 0,075 | 0,097 [0,05–0,17] |
| Test: AUROC điểm / margin | 0,803 / 0,821 | 0,803 / 0,827 |

  Ngưỡng: w = 0,5 · T = 0,5616 · M = 0,0554 · B = −0,0203. Thay đổi nhỏ, trong sai số (+3 ảnh đã
  biết nhận đúng, +2 ảnh lạ bị nhận nhầm); giữ theo quy tắc đặt trước (giữ ảnh đúng nhãn trừ khi
  Validation giảm > 0,01). Câu hỏi nêu đúng tên: 0,953 (không đổi). Kết luận: với các chùa giống
  nhau, nguồn ảnh mở đã gần cạn; muốn giảm từ chối oan đáng kể cần ảnh tự chụp. So sánh đầu-cuối
  với BLIP (mục 4) giữ ở index V5.17 (586 ảnh — đúng tập ảnh BLIP được huấn luyện).

**V5.16b (29/9) — thêm ảnh Reference + sửa rò rỉ nguồn.**
- Thêm 19 ảnh đã xem từng tấm (`collect_web_images.py`; Flickr CC qua Openverse + ảnh bài
  báo/trang du lịch, `license = research-only`) cho 6 địa danh ít ảnh: Chợ Tân Định 7, Cột cờ
  Thủ Ngữ 4, Bảo tàng Tôn Đức Thắng 3 (TOÀ NHÀ MỚI khánh thành 3/1/2025 — ảnh cũ trong
  dataset là toà nhà trước khi xây lại), Nam Thiên Nhất Trụ 3, Bảo tàng Áo dài 1, Nhà thờ Thủ
  Đức 1. Loại: ảnh sai nơi (Flickr "Thu Duc church" là Nhà thờ Đức Bà / Notre-Dame Paris,
  "Tan Hiep Market"), hiện vật, nội thất, lễ khánh thành, ký hoạ, ảnh chụp từ trên cao, ảnh
  gần trùng ảnh đã có. Cầu Ánh Sao và Bảo tàng Phụ nữ Nam Bộ không tìm được ảnh dùng được.
- **Phát hiện rò rỉ ở lần thu ảnh V5.16 đầu:** 3 địa danh mới (Công viên Thủ Thiêm, Bảo tàng
  Áo dài, Nam Thiên Nhất Trụ) có ảnh CÙNG MỘT BÀI BÁO nằm rải ở Reference và Validation/Test
  → số Test V5.16 (0,691 / FPR 0,151 trên 110 ảnh) hơi lạc quan và bị thay bằng bảng dưới.
  `split_dataset.py --keep-existing` nay: ảnh cũ giữ nguyên tập; nhóm nguồn bị rải → cả nhóm về
  Reference (5 ảnh Validation/Test rời đi; 3 địa danh này tạm không có ảnh kiểm thử độc lập);
  nhóm mới → Reference. Ghi lại trong `split_manifest.json` (`leak_groups_moved_to_reference`).
- So sánh công bằng: CÙNG Validation (131 + 95 ảnh lạ) và Test (107 + 93 ảnh lạ) đã làm sạch,
  mỗi cấu hình dựng index + hiệu chỉnh ngưỡng riêng trên Validation
  (`artifacts/benchmark_landmark_50_{before,after}_refs_v516.json`):

| Test (107 ảnh đã biết + 93 ảnh lạ) | Trước (không có 19 ảnh) | Sau |
|---|---|---|
| Nhận đúng ảnh đã biết | 0,598 | **0,664** [0,57–0,75] |
| Top-1 closed-set | 0,860 | 0,879 |
| Top-5 | 0,963 | 0,953 |
| Từ chối oan | 0,364 | **0,299** |
| Nhận sai địa danh | 0,037 | 0,037 |
| Ảnh lạ bị nhận nhầm (FPR) | 0,097 | **0,075** [0,04–0,15] |
| AUROC điểm / margin | 0,768 / 0,790 | **0,803 / 0,821** |
| Validation: cân bằng | 0,811 | 0,827 |

  Ngưỡng đang dùng (hiệu chỉnh trên Validation): w = 0,5; T = 0,5616; M = 0,0525; B = −0,0006.
  Tăng 7/107 ảnh, cùng chiều trên Validation và Test, và cả nhận đúng lẫn từ chối ảnh lạ cùng
  tốt lên. Ví dụ lỗi còn lại: ảnh Test Cột cờ Thủ Ngữ là TOÀN CẢNH ĐÊM (cột cờ nhỏ bên trái,
  cao ốc lớn bên phải) → nhận thành Landmark 81.
- Tên trong câu hỏi (mục dưới) với index mới: 0,664 → **0,953** khi nêu đúng tên; ảnh lạ + tên
  ngẫu nhiên 0,075 → 0,215.
- Kho Q&A thêm "Toà nhà bảo tàng hiện nay được xây dựng khi nào?" (Bảo tàng Tôn Đức Thắng: công
  trình mới khánh thành 3/1/2025, ~275 tỉ đồng, 4 tầng nổi + 1 hầm — Tuổi Trẻ/Thanh Niên/
  VnExpress/SGGP 3/1/2025) vì ảnh người dùng nay là toà nhà mới; "thành lập năm nào" vẫn là
  1988. Kho 303 câu; QA không đổi (tập giữ riêng 0,80; ngoài kho 5/700; paraphrase 15/15).

**V5.16 (27/9) — tên địa danh trong câu hỏi hỗ trợ nhận diện** (`ai_engine.apply_question_mention`,
tên ngắn ở `metadata/landmark_aliases.json`). Số liệu nhận diện ở trên là CHỈ ẢNH. Người dùng
hay gõ luôn tên nơi họ hỏi ("Chợ Bến Thành xây năm nào?"): nếu câu hỏi nêu tên một địa danh
nằm trong top-5 của ảnh, và ảnh bị từ chối hoặc ảnh chọn nơi khác không được nêu tên, thì dùng
địa danh được nêu có thứ hạng ảnh cao nhất ("chữ đề xuất, ảnh quyết định"). Câu trả lời ghi
rõ "(Mình dựa vào tên … trong câu hỏi — ảnh chưa đủ rõ để tự nhận ra …)". Câu hỏi không nêu
tên: không đổi gì. Số ứng viên top-k = 5 chọn trên VALIDATION theo quy tắc định trước (k nhỏ
nhất có độ chính xác kém k=5 không quá 1 điểm: k=1/2/3/5 → 0,84/0,89/0,90/0,94).
`python scripts/evaluate_question_mention.py` (tập Test):

| Tập Test | Chỉ ảnh | Câu hỏi nêu tên |
|---|---|---|
| Ảnh đã biết nhận đúng (110 ảnh), câu nêu ĐÚNG tên | 0,691 | **0,964** |
| Ảnh lạ bị nhận là địa danh đã biết (93 ảnh), câu nêu tên NGẪU NHIÊN | 0,151 | 0,269 |
| Ảnh lạ, câu nêu đúng tên nơi GIỐNG ẢNH NHẤT (xấu nhất) | 0,151 | 1,000 |

Rủi ro: nếu người dùng tự gọi sai tên (đúng tên nơi giống ảnh), hệ thống tin theo tên — khi
đó câu trả lời đúng với câu người dùng hỏi, nhưng ảnh thực ra không phải nơi đó; vì vậy câu
trả lời luôn nói rõ là dựa vào tên trong câu hỏi. Web: khi ảnh bị từ chối, 3 gợi ý (top-3 của
ảnh) hiện thành nút "Là …?" — bấm vào thì câu hỏi được gửi lại kèm tên địa danh đó.

**V5.16 — đã thử và KHÔNG dùng: nhìn toàn ảnh.** CLIP/DINOv2 chỉ lấy ô vuông giữa ảnh (ảnh
ngang mất hai bên). `scripts/compare_backbones.py` trên Validation (133 ảnh đã biết + 95 ảnh
lạ, Test không dùng), CLIP-B/32 + DINOv2-small:

| Cách lấy ảnh | Top-1 | Nhận đúng | Từ chối ảnh lạ | Cân bằng | AUROC điểm/margin | ms/ảnh |
|---|---|---|---|---|---|---|
| Ô vuông giữa (đang dùng) | 0,835 | 0,722 | 0,874 | 0,798 | 0,778 / 0,832 | 205 |
| Trung bình 3 ô trái/giữa/phải | 0,827 | 0,729 | 0,895 | 0,812 | 0,788 / 0,843 | 345 |
| Thêm viền thành hình vuông | 0,812 | 0,684 | 0,863 | 0,774 | 0,789 / 0,826 | 215 |

3 ô chỉ hơn ~1 điểm (2–3 ảnh, trong sai số) mà chậm hơn 70% và phải dựng lại index + hiệu
chỉnh lại → giữ nguyên. (V5.10 đã thử lật ngang: kém hơn.) Muốn nhận diện tốt hơn khi câu hỏi
không nêu tên, cần thêm ảnh Reference cho các địa danh ít ảnh, không phải đổi cách cắt ảnh.

### 2. Tầng hỏi đáp (tầng ngôn ngữ) — có so sánh baseline

```bash
python scripts/evaluate_qa_retrieval.py
```

Đo trên `vqa_dataset/data/metadata/qa_eval_paraphrase.json` — **212 câu hỏi**
được **diễn đạt lại** bằng từ ngữ khác so với tập Q&A gốc, phủ **toàn bộ 50
địa danh**. Dùng câu hỏi diễn đạt lại thay vì hỏi lại đúng câu đã có là điều
kiện bắt buộc để kết quả có ý nghĩa: nếu hỏi lại nguyên văn thì hệ thống luôn
đạt 100%.

**Số liệu hỏi đáp hiện hành: V5.37 — bộ ĐỘC LẬP 196 câu: đúng 0,613, SAI 0,215 (mục 1, "V5.37"). Tập giữ
riêng (0,860), tập 212 câu và câu ngoài kho đã dùng để sửa lỗi nên số trên chúng lạc quan. Các mục V5.21 trở
về trước dưới đây là lịch sử.**

**V5.27 (6/10) — câu hỏi tổng quan bị RAG trả lời bằng mảnh rời (người dùng chọn sửa).** Thử web thật:
"Nơi này có gì đặc biệt?" (Dinh Độc Lập) → "Sự kiện thống nhất đất nước ngày 30/4/1975."; "Thông tin chung
về địa điểm này" (Chợ Bình Tây) → "Tháp đồng hồ.". Nguyên nhân: `answer_known_local` gọi RAG TRƯỚC bước
nhận câu tổng quan (V5.10), nên câu Q&A khớp lỏng chặn đoạn mô tả soạn tay. Sửa: xét câu tổng quan
(cùng điều kiện cũ: `fast_focus_summary` + mẫu `_OVERVIEW_RE`, không có định ngữ thời điểm) trước RAG.
Kiểm tra trước khi sửa: tập 212 câu, tập phát triển, 303 câu trong kho, câu thay thế và 2 tập ngoài kho
KHÔNG có câu nào đổi nhánh (câu tổng quan có trong kho vẫn khớp nguyên văn) → `run_pipeline.py` sau sửa
cho mọi số liệu giống hệt (tập giữ riêng 0,810, nhầm ngoài kho 0,71%, hồi quy 15/15, đầu-cuối 0,664).
Vì các tập đo không có câu tổng quan bị chặn, phần cải thiện chỉ đo được trên bộ 9 câu tổng quan TỰ SOẠN
× 50 địa danh (không phải số báo cáo chính): trả lời bằng đoạn mô tả 284 → **423**/450, bằng mảnh RAG
153 → 14. Bản trước khi sửa: `artifacts/archive/legacy/before_v527/ai_engine.py`.

**V5.21 (5/10) — tập câu hỏi PHÁT TRIỂN mới + sửa nhận diện câu hỏi danh tính.** Người dùng chọn
sửa tầng hỏi đáp sau khi đo đầu-cuối V5.20 (8 cặp nhận đúng địa danh nhưng trả lời sai). Không
được xem lỗi trên tập giữ riêng, nên viết tập phát triển mới `metadata/qa_dev_v521.json`
(`archive/script_cu/scripts/build_qa_dev_v521.py`): 1 cách hỏi mới cho mỗi câu Q&A, kiểu du khách gõ (~1/5 không
dấu); lọc tự động bỏ câu giống ≥ 0,75 câu kiểm thử (150 câu) và ≥ 0,92 câu trong kho (19 câu) →
134 câu. Người viết đã xem kho → tập này CHỈ để sửa lỗi.
- Lỗi lớn nhất trên tập phát triển (18/38): câu hỏi DANH TÍNH có mô tả — "Ngôi chùa cổ ở Tân Bình
  này là chùa gì?", "Toà tháp hình búp sen ở quận 1 là toà gì?" — luật cũ chỉ bắt "đây là … nào",
  nên câu bị so theo phần mô tả ("búp sen" → câu Skydeck; "thờ Lê Văn Duyệt" → "lăng thờ ai").
  Sửa (`fast_qa_engine.is_descriptive_identity`, dùng chung cho `ai_engine.is_identity_question`):
  câu bắt đầu bằng danh từ nơi chốn và kết thúc "là <nơi chốn> gì/nào" hoặc "tên (là) gì", trừ câu
  hỏi đặc điểm / tên cũ / tên của thứ khác ("…sát con SÔNG tên gì" — bắt được trên tập 212 câu).
  Bỏ mẫu cũ "ten la gi" (khớp nhầm "trước đây tên là gì", "tầng quan sát tên là gì").
- Thêm 3 mẫu: "lấy ý tưởng/cảm hứng" không phải hỏi kiến trúc sư; "có phải X thiết kế Y không"; "từ
  đâu tới đâu" = hỏi hai điểm nối.
- Nhãn ý định của câu Q&A trong kho tính bằng cùng hàm, nên đã so nhãn trước/sau trên 1.075 câu
  (kho, cách hỏi khác, tập phát triển, câu ngoài kho, tập hiệu chỉnh): kho gốc đổi 1 câu ("Công
  viên trải dài từ đâu đến đâu?" → hỏi hai điểm, đúng), cách hỏi khác 7 câu (đều là sửa nhãn
  sai), câu ngoài kho / hiệu chỉnh 0 câu.

| Luồng web (D), Hit@1 | Trước | Sau |
|---|---|---|
| Tập phát triển (134 câu, dùng để sửa) | 0,716 | 0,851 |
| Tập 212 câu (đã dùng để sửa trước đây) | 0,962 | 0,967 |
| **Tập giữ riêng (100 câu, đo một lần, lần dùng thứ 7)** | 0,80 | **0,81** |
| Nhầm câu ngoài kho (700 lượt) / tập hiệu chỉnh (1.300 lượt) | 5 / 17 | 5 / 17 |
| `test_paraphrases.py` | 15/15 | 15/15 |
| Đầu-cuối 214 cặp (ảnh + câu hỏi, V5.20 → V5.21) | 0,664 | 0,668 |

**Đọc trung thực:** +13 điểm trên tập phát triển nhưng chỉ +1 câu trên tập giữ riêng và +1 cặp
đầu-cuối — tập phát triển do chính người sửa viết nên nhiều câu danh tính có mô tả (đúng kiểu vừa
sửa), tập giữ riêng ít câu kiểu này. Sửa đổi đúng hướng và không làm hỏng chỉ số an toàn nào, nhưng
CHƯA chứng minh được mức tăng chung. Thêm luật theo tập phát triển nữa sẽ gặp đúng giới hạn này —
thước đo cần thiết là tập độc lập do người khác viết (mục 8 "Việc tiếp theo").

**V5.14 (26/9) — Q&A thật cho 26 địa danh còn dùng câu hỏi mẫu.** Trước đó
29 địa danh dùng chung 6 câu hỏi mẫu ("Địa điểm trong ảnh là đâu?", "Có gì nổi bật?"…)
mà đáp án chỉ là mô tả chung. Đã soạn 6 câu Q&A/địa danh từ bài vi.wikipedia của
từng địa danh (`archive/script_cu/scripts/qa_real_v514.py`, ghi nguồn từng địa danh); chỗ các nguồn
MÂU THUẪN thì bỏ (năm xây Cầu Mống: vi 1893–1894 / en 1882; niên đại Đền Mariamman;
diện tích Công viên Gia Định). 3 địa danh không có bài Wikipedia nào (Nhà thờ Thủ Đức,
Bảo tàng Áo dài, Công viên bờ sông Thủ Thiêm) GIỮ câu hỏi mẫu — không bịa dữ kiện.
Mô tả trong `landmarks.json` của 26 địa danh cũng được làm giàu theo cùng nguồn.
Tập kiểm thử thay 104 câu của 26 địa danh bằng câu diễn đạt lại theo Q&A mới.

| Cấu hình | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| A. Lexical (baseline) | 0.7406 | 0.9198 | 0.8362 |
| B. Semantic RAG | 0.8113 | 0.9434 | **0.8848** |
| C. Hybrid (RRF) | 0.7877 | **0.9623** | 0.8785 |
| **D. Triển khai (web, V5.14)** | **0.8160** | – | – |

Hit@1 theo nhóm (nhận diện / mô tả / kiến thức nền): A 0.674 / 0.788 / 0.726 ·
B 0.721 / 0.847 / 0.821 · C 0.721 / 0.800 / 0.810 · D 0.721 / 0.824 / 0.857.
Trả lời nhầm câu ngoài kho: **0,43%** (3/700). Tập kiểm thử đã đổi 104/212 câu nên
KHÔNG so trực tiếp với số V5.10 dưới đây; trên 108 câu KHÔNG đổi, D giữ nguyên 0,7963
(2 câu đúng→sai, 2 câu sai→đúng); trên 104 câu của 26 địa danh mới: D 0,8269.

Nâng Q&A làm lộ 3 lỗi của luồng web, đã sửa (đều nhìn thấy nhờ tập kiểm thử — cùng lưu
ý tính khách quan như V5.8):
1. Luật V5.8 "kho không có dữ kiện loại này → chặn RAG" chặn cả câu RAG khớp gần như
   nguyên văn: nhãn ý định của `fast_qa_engine` rất chi tiết (deity, street,
   community…) nên câu Q&A cùng nội dung nhưng diễn đạt khác không mang cùng nhãn
   ("Nơi này thờ vị thần nào là chính?" khớp 0,82 với "Vị thần được thờ chính ở hội
   quán là ai?" nhưng bị đẩy sang Wikipedia — 24 câu như vậy). Nay RAG vẫn trả lời
   nếu khớp ≥ `RAG_STRICT_MIN` = 0,70; ca gốc của luật (Bitexco "cao bao nhiêu tầng")
   vẫn bị chặn.
2. Câu Q&A kiểu "Đây là ngôi chùa nào?" ngắn và chung nên vector của nó hút mọi câu
   có chữ "chùa" ("Địa chỉ của ngôi chùa này ở đâu?" từng khớp nó). RAG chỉ dùng các
   câu này khi người dùng hỏi đúng danh tính (`ai_engine.is_identity_question`).
3. Kho Q&A không có câu nào về tiện ích / quy định (0/300) → câu hỏi loại này không
   để RAG trả lời thay ("Có bãi đậu ô tô gần cổng không?" từng nhận "Đường Hoàng
   Minh Giám" — câu về cổng chính). Kèm theo: từ khoá "cho ngoi" (chỗ ngồi) bỏ dấu
   trùng "cho ngôi chùa" nên "Người nào vẽ bản thiết kế cho ngôi chùa?" bị coi là hỏi
   tiện ích — đã đổi thành cụm không nhập nhằng; bổ sung "bãi đậu", "đỗ xe"...; và tra
   Wikipedia cho câu hỏi thực tế yêu cầu câu tiếng Việt chứa từ gợi ý của đúng loại
   ("xe ô tô điện" trong bài Đầm Sen từng được dùng trả lời câu hỏi bãi đậu ô tô).

*Kết quả V5.10 (tập kiểm thử cũ, còn 128 câu của câu hỏi mẫu), đo 25/9:*

| Cấu hình | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| A. Lexical (baseline) | 0.6651 | 0.9387 | 0.7988 |
| B. Semantic RAG | 0.7877 | **0.9575** | **0.8664** |
| C. Hybrid (RRF) | 0.7594 | 0.9434 | 0.8514 |
| **D. Triển khai (web, V5.10)** | **0.8113** | – | – |

Hit@1 theo nhóm câu hỏi (nhận diện / mô tả / kiến thức nền):
A 0.5250 / 0.7957 / 0.6410 · B 0.6000 / 0.9462 / 0.7949 ·
C 0.6875 / 0.7957 / 0.8205 · D 0.6875 / 0.9140 / 0.8205 (V5.8: nhóm mô tả 0.8387).

**V5.10:** câu hỏi tổng quan ("Kể sơ qua về nơi này", "Giới thiệu…", "Có gì đặc
biệt?") trả lời ngay bằng mô tả soạn tay trong `landmarks.json` thay vì tra
Wikipedia trước (0,25 s thay vì ~3,7 s; câu ghép từ Wikipedia hay lặp ý). Nhận câu
tổng quan bằng mẫu câu (`ai_engine.is_overview_question`), KHÔNG bằng nhãn
`fast_focus_summary`: lần thử đầu dùng nhãn này làm tỉ lệ trả lời nhầm câu ngoài kho
vọt lên 78% vì "Có bãi đậu ô tô không?" cũng mang nhãn đó. D: 0,7783 → **0,8113**,
tỉ lệ trả lời nhầm câu ngoài kho giữ **0,43%**. Mẫu câu được viết độc lập, không
dựa trên tập 212 câu, nhưng cùng lưu ý tính khách quan như V5.8 bên dưới.

**A/B/C khác D thế nào:** A, B, C là các bộ xếp hạng rời, chấm trên toàn bộ câu
Q&A của địa danh. D gọi đúng hàm web đang dùng (`ai_engine.answer_known_local`:
luật/từ vựng trước, RAG ngữ nghĩa dự phòng) và trả về MỘT đáp án, nên chỉ có
Hit@1; câu phải tra mạng hoặc cần nhìn ảnh bị tính là sai. D mới là con số
người dùng thực sự nhận được — trước V5.8 nó thấp hơn B tới 9 điểm (xem dưới).

**Cách đọc:** baseline đưa đáp án đúng vào top-3 ở 93,9% số câu nhưng chỉ xếp
đúng vị trí số 1 ở 66,5%; semantic nâng Hit@1 lên 78,8%, rõ nhất ở nhóm "mô tả"
(79,6% → 94,6%). Hybrid thua semantic đơn thuần: ở nhóm "mô tả" nó chỉ bằng
lexical, tức phần xếp hạng sai của lexical kéo kết quả xuống; hybrid chỉ thắng ở
nhóm "nhận diện".

**Tỉ lệ trả lời nhầm câu ngoài kho** — `qa_eval_out_of_kb.json`: 14 câu hỏi hợp
lệ (vé, gửi xe, quy định, phương tiện…) mà kho cục bộ không có đáp án, hỏi cho
cả 50 địa danh = 700 lượt. D = **0,43%** (3/700). Đây là mặt còn lại của
Hit@1: hệ thống "cái gì cũng trả lời" sẽ có Hit@1 cao nhưng tỉ lệ này cũng cao.

**V5.8 — sửa tầng hỏi đáp khi triển khai** (cùng hai tập kiểm thử):

| Luồng web (D) | Hit@1 | Trả lời nhầm câu ngoài kho |
|---|---|---|
| V5.7 | 0.6934 | 7,14% (50/700) |
| V5.8 (sau cả 3 thay đổi dưới) | **0.7783** | **0,43%** (3/700) |

Ba thay đổi trong `ai_engine.py`:
1. RAG nhúng **câu hỏi** của mỗi Q&A (so câu hỏi với câu hỏi), thay vì chuỗi
   "Câu hỏi… Trả lời…". Câu trả lời dài kéo vector về phía nội dung mô tả địa
   danh, khiến "Kể sơ qua về nơi này" khớp nhầm "Địa điểm trong ảnh là đâu?".
2. `PRACTICAL_ANCHOR_QUESTIONS` — câu hỏi neo về vé/giờ/gửi xe/quy định… nằm
   chung chỉ mục RAG; câu gần nhất là câu neo thì RAG từ chối, web chuyển sang
   `practical_info.json` rồi Wikipedia. Thiếu lớp này, riêng thay đổi 1 làm
   "Có chỗ gửi xe không?" bị trả lời bằng một câu Q&A bất kỳ ở 30/42 địa danh.
3. Khi `fast_qa_engine` đã xác nhận kho không có dữ kiện loại được hỏi
   (`fast_no_matching_fact`), hoặc câu hỏi về giá vé / giờ mở cửa, RAG KHÔNG được
   trả lời thay — câu Q&A gần nhất khi đó chắc chắn trả lời câu khác ("Toà nhà
   cao bao nhiêu tầng?" ở Bitexco từng nhận "Saigon Skydeck."; "Mấy giờ bưu điện
   mở cửa?" từng nhận "Từ năm 1886 đến 1891."). Mất 3/212 câu RAG đoán trúng
   (0,7925 → 0,7783): tập paraphrase chỉ có câu CÓ đáp án trong kho nên không đo
   được lợi ích của việc từ chối.

Và trong `general_knowledge_engine.py` (tra Wikipedia) — không đo được bằng tập
kiểm thử vì cần mạng, kiểm bằng tay qua web app:
- Chỉ dùng bài có TIÊU ĐỀ khớp tên địa danh (`_is_about_place`; khớp cả 42 bài
  chính). Trước đó "Kể sơ qua về nơi này" (Bưu điện) nhận câu từ bài sông Hồng.
- Bỏ các mục cuối bài (Xem thêm, Tham khảo…) — mục "Xem thêm" của bài Bitexco
  liệt kê toà nhà khác nên câu "cao 81 tầng" từng bị chọn.
- Câu hỏi vé/giờ chỉ nhận câu có MẪU giá/giờ (40.000đ, 7h30…); không có nguồn
  thì trả lời "chưa có nguồn đáng tin" thay vì để VLM đoán.
- Câu hỏi chung mà tra ngoài không được thì dùng mô tả trong `landmarks.json`.
- **V5.10 — câu Wikipedia phải nói về điều được hỏi** (`_relevant_to_question`):
  trước đó chỉ cần chứa tên địa danh là đạt ngưỡng, nên "Có wifi miễn phí không?"
  nhận câu lịch sử, "Mấy giờ mở cửa?" (Nhà thờ Đức Bà) nhận câu giờ đổ chuông. Nay
  câu tiếng Việt phải chứa ≥ 2 từ nội dung của câu hỏi (bỏ hư từ + tên địa danh,
  so có dấu để "cửa" ≠ "của"); câu tiếng Anh phải khớp gợi ý của ý định. Câu hỏi số
  lượng ("bao nhiêu phòng") phải có "<số> phòng" — "Văn phòng Chính phủ… số 709"
  từng lọt. Không có câu đạt thì trả lời "chưa có thông tin đủ chắc".
- **V5.10 — nhanh hơn:** lọc bài theo tiêu đề TRƯỚC khi tải (trước đây tải tới ~40
  bài rồi mới loại), mỗi wiki dừng khi đủ 2 bài hoặc khi tên địa danh không ra bài
  nào, và cache kết quả API 7 ngày (`artifacts/wiki_cache.json`). Gọi tuần tự:
  thử gọi song song thì Wikimedia trả 429.
- Giới hạn còn lại: câu trả lời Wikipedia là câu trích nguyên văn, có thể đúng chủ
  đề mà chưa trả lời thẳng (vd hỏi chiều cao Landmark 81 nhận câu "cao 270 mét"
  lúc đang xây — luồng web chỉ tới đây khi kho cục bộ không có dữ kiện).

Đánh đổi đã biết (nên nêu trong báo cáo):
- 13/212 câu từ đúng thành sai, chủ yếu "Đây là chỗ nào vậy?" ở các địa danh
  dùng bộ câu hỏi mẫu — 6 câu mẫu gần như trùng nhau nên so câu hỏi với câu
  hỏi khó phân biệt. Nâng cấp Q&A cho 29 địa danh còn lại sẽ giảm lỗi này.
- (Đã xử lý ở V5.10 bằng `is_overview_question`) Câu giới thiệu chung ("Kể sơ qua
  về nơi này") ở địa danh không có câu Q&A "giới thiệu" từng đi tra Wikipedia, vì
  mô hình embedding coi nó gần câu neo
  "Đi đến đây bằng phương tiện gì?". Đã thử chỉ bật câu neo khi có từ khoá
  thực tế: Hit@1 lên 0,8255 nhưng tỉ lệ trả lời nhầm lên 6,7%, và câu giới
  thiệu chung bị trả lời bằng một câu Q&A chi tiết bất kỳ — nên không dùng.
- **Tính khách quan:** thiết kế V5.8 được chọn SAU KHI xem lỗi trên tập 212 câu,
  nên 0,7783 có thể hơi lạc quan. Muốn con số hoàn toàn khách quan cần một tập
  paraphrase mới, soạn độc lập và chưa từng dùng để xem lỗi.

**Cách tập kiểm thử được xây dựng** (phục vụ tính tái lập của báo cáo): xem
`archive/script_cu/scripts/build_qa_eval_set.py`. 12 địa danh đầu có paraphrase soạn tay hoàn
toàn; 35 địa danh dùng bộ câu hỏi mẫu thì paraphrase được xoay vòng qua nhiều
biến thể diễn đạt để tránh lặp y hệt. 35 mục có trường `accept_qa_ids` — chấp
nhận nhiều đáp án hợp lệ, do dữ liệu gốc có 24 địa danh mà câu "giới thiệu
ngắn gọn" và "có gì nổi bật" trùng đáp án nhau.

> Cấu hình B, C, D cần `pip install sentence-transformers` và mô hình embedding
> (tải 1 lần vào `.hf_home/`). Nếu thiếu, script vẫn chạy và chỉ báo cáo cấu hình A.

**V5.16 (27/9) — độ chính xác, đo trên TẬP GIỮ RIÊNG.** Vì tập 212 câu đã dùng để sửa
lỗi nhiều lần, trước khi sửa tiếp đã viết `qa_eval_heldout_v516.json`: 100 câu diễn đạt
lại, 2 câu Q&A/địa danh chọn ngẫu nhiên (seed 516). Tập này chỉ được đo 2 lần (trước /
sau), không xem lỗi, không tinh chỉnh theo nó. Chạy:
`QA_EVAL_FILE=vqa_dataset/data/metadata/qa_eval_heldout_v516.json QA_EVAL_OUT=artifacts/archive/benchmark_qa_heldout_after.json python scripts/evaluate_qa_retrieval.py`

| Luồng web (D), Hit@1 | Tập 212 câu (dùng để sửa) | Tập giữ riêng 100 câu | Nhầm câu ngoài kho |
|---|---|---|---|
| Trước V5.16 | 0,8113 | **0,67** | 0,43% (3/700) |
| + sửa luật (loại đáp án, chặn nhầm, từ đồng nghĩa) | 0,9623 | **0,70** | 0,43% |
| + cách hỏi khác cho mỗi câu Q&A (khoá phụ) | 0,9623 | **0,80** | 1,0% (7/700) |
| + sửa câu giới thiệu chung, khoá thời gian (bên dưới) | 0,9623 | **0,80** | 0,71% (5/700) |

`test_paraphrases.py` 15/15. **Kết luận trung thực:** sửa luật chỉ thêm 3 điểm trên tập giữ
riêng (phần lớn mức tăng trên tập 212 câu là do sửa theo chính tập đó — số 0,96 KHÔNG dùng
để báo cáo); khoá phụ thêm 10 điểm. Tập giữ riêng đã được đo 4 lần (mỗi lần một cấu hình,
không chọn phương án theo nó). Cách hỏi khác được viết SAU khi đã xem tập giữ riêng: bộ lọc
tự động đã loại 25/622 cách hỏi gần trùng câu kiểm thử (15 trùng tập giữ riêng), nhưng vẫn
có thể còn ảnh hưởng gián tiếp → 0,80 có thể hơi lạc quan; thước đo sạch là tập độc lập
(mục 8 "Việc tiếp theo").

**Khoá phụ** (`metadata/qa_alt_questions.json`, 596 cách hỏi cho 302 câu Q&A): mỗi cách hỏi
là một khoá cùng trỏ về câu Q&A gốc — tầng nhanh lấy độ giống lớn nhất theo mọi khoá và nhãn
loại câu hỏi theo mọi khoá; RAG nhúng mỗi khoá thành một tài liệu. Nhiều khoá hơn thì câu
không liên quan dễ vượt ngưỡng hơn (1 → 3 khoá: nhầm ngoài kho 3 → 12/700 ở ngưỡng chung
0,45), nên khoá phụ có ngưỡng riêng `RAG_ALT_MIN` = 0,50 — chọn theo quy tắc định trước
(ngưỡng thấp nhất không làm tăng số lượt nhầm) trên tập HIỆU CHỈNH riêng
`qa_calib_out_of_kb_v516.json` (16 câu, không dùng để báo cáo). Trên tập hiệu chỉnh 15/16
câu được chuyển đúng sang "chưa có nguồn"; câu còn lại ("Đến đây buổi sáng sớm có gì hay
không?") bị hiểu là câu giới thiệu chung. Trên tập 14 câu báo cáo còn 7/700 lượt nhầm, chủ
yếu câu "Mùa nào trong năm đến đây là đẹp nhất?" khớp các khoá "…có từ năm nào?".
Thêm chặn khác loại: khi tầng nhanh biết chắc loại câu hỏi có ô đáp án cụ thể
(`RAG_STRICT_INTENTS`: người thiết kế/xây, chiều cao/dài/số tầng, vị thần, tên đường/sông…)
mà kho không có, RAG không được trả câu Q&A khác loại — từng lỗi: "Nơi này cao bao nhiêu
mét?" (cầu Mống) → "Cầu dài bao nhiêu mét?"; "Ai thiết kế nhà thờ?" (Đức Bà) → "Kiến trúc
Roman kết hợp Gothic" (nay đã thêm câu Q&A có nguồn: kiến trúc sư J. Bourard). Tốc độ không
đổi: 0,3–0,6 s/câu (hỏi đáp ≤ 5 ms).

Mở rộng tập hiệu chỉnh thêm 10 câu về mùa/dịp/thời điểm (26 câu) lộ thêm 2 lỗi chung:
(1) mọi câu có "có gì đặc biệt / có gì hay" bị coi là câu GIỚI THIỆU CHUNG và trả đoạn mô tả,
kể cả "DỊP CUỐI NĂM đến đây có gì đặc biệt?" → nay câu có từ chỉ dịp/thời điểm (dịp, mùa,
buổi, cuối năm, lễ, Tết, gần đây…) không còn là câu giới thiệu; (2) khoá "…có từ năm nào?"
khớp câu không hỏi thời gian ("Mấy năm gần đây nơi này có thay đổi gì?") → khoá hỏi mốc thời
gian chỉ khớp câu cũng hỏi thời gian (`RAG_KEY_TYPE_CHECK="time"`; bổ sung động từ sự kiện
"thi công, niên đại, bắt đầu, hình thành, xuất hiện"). Lượt nhầm trên tập hiệu chỉnh: 50 → 1
/800 (16 câu đầu), 63 → 16/500 (10 câu mới; phần lớn 16 lượt còn lại là trả lời hợp lý, vd
"lễ hội mùa xuân" ở phố đi bộ → "đường hoa Tết"). Tập 212 câu và tập giữ riêng không đổi.
Evaluator: câu "không có dữ liệu thời gian thực" được tính là từ chối, không phải trả lời nhầm.

Các sửa đổi luật (đều tổng quát, không sửa theo từng câu):
- Kiểm tra LOẠI ĐÁP ÁN (`fast_qa_engine.expected_answer_type`): hỏi "năm nào / giai
  đoạn nào / khi nào xây" chỉ nhận đáp án có mốc thời gian; "bao nhiêu / mấy tầng" chỉ
  nhận đáp án có số; "địa chỉ / số nhà" chỉ nhận đáp án có tên đường/số nhà. Áp dụng
  cho cả tầng nhanh lẫn RAG ngữ nghĩa. "khi nào / thời điểm nào" đơn lẻ không tính
  (có thể hỏi dịp: "thời điểm nào trong năm phố nhộn nhịp nhất").
- Xếp hạng câu Q&A cùng loại có tính NỘI DUNG ĐÁP ÁN (bỏ từ trong tên địa danh):
  "Toà nhà hoàn thành năm nào?" nhận "… hoàn thành năm 1934" thay vì "Năm 1992". Chỉ
  dùng để xếp hạng; ngưỡng tự tin vẫn theo thang cũ.
- Chặn ý định thực tế bắt nhầm (`INTENT_VETO`): "mở cửa đón khách LẦN ĐẦU ngày nào",
  "vào bên trong THẤY GÌ", "hay tới đây ĐỂ LÀM GÌ", "được xây THEO LỐI KIẾN TRÚC GÌ".
- Từ đồng nghĩa hay gặp (kế bên, địa chỉ, dân gian gọi, tên gọi nào khác, che chở,
  đặt theo tên ai, hoàn tất, phỏng theo…). Đã gặp và sửa 2 va chạm chuỗi con khi bỏ
  dấu: "ten cu" (tên cũ) ⊂ "ten cua", "kien truc gi" ⊂ "kien truc giong".
- Evaluator: câu trả lời TRÙNG NGUYÊN VĂN đáp án gold (từ câu Q&A khác cùng nội dung)
  được tính đúng.
- Đã thử và KHÔNG dùng: đổi mô hình embedding (Hit@1 cấu hình B trên tập 212 câu:
  MiniLM-L12 hiện tại 0,830; multilingual-e5-small 0,745; e5-base 0,774; bge-m3 0,797
  và chậm gấp 10 lần); nhúng cả đáp án vào tài liệu RAG (0,830 → 0,835, trong sai số).

### 3. Tốc độ xử lý (CPU — web không dùng GPU)

**V5.26 (6/10)** — i5-11400H (6 nhân), sau `warmup()`, CPU rảnh, trung vị qua Flask test client
(gồm gửi + giải mã ảnh). "12 MP" = ảnh Test phóng lên 4032×3024, JPEG q90, như ảnh điện thoại:

| | Trước V5.26 | V5.26 |
|---|---|---|
| Trích đặc trưng nhận diện, ảnh dataset | 137 ms | 128 ms |
| Trích đặc trưng nhận diện, ảnh 12 MP | 264 ms | **194 ms** |
| `/api/answer` ảnh đã biết (dataset / 12 MP) | — | 0,14 s / 0,23 s |
| Ảnh bị từ chối: câu trả lời + 5 nút gợi ý | 2,5–2,8 s (chờ VLM) | **0,12–0,21 s** |
| Ảnh bị từ chối: mô tả ảnh bằng VLM | (gộp ở trên) | đến sau 2,3–2,75 s |

- **Thu nhỏ ảnh một lần:** trước đây CLIP và DINO mỗi bên tự chuyển RGB + sao chép + thu nhỏ ảnh gốc;
  nay `prepare_image` làm một lần (kèm xoay EXIF). Kết quả giống hệt từng bit (mục 1, V5.26).
- **Mô tả ảnh lạ chạy sau:** web gọi `analyze(..., defer_open_world=True)` → ảnh bị từ chối trả lời
  ngay; `static/app.js` gọi `/api/describe` (`ai_engine.describe_unknown`) rồi thay câu đầu bằng mô
  tả VLM, giữ nguyên đoạn gợi ý. Người gọi khác (script) giữ hành vi cũ (mặc định
  `defer_open_world=False`). Nội dung mô tả giống hệt cách cũ (đã so).
- Phần lớn thời gian còn lại là forward CLIP (~46 ms) + DINO (~42 ms); bộ tiền xử lý ~4–5 ms mỗi mô
  hình. int8 nhanh gấp đôi nhưng giảm độ chính xác → không dùng (mục 1, V5.26).

**V5.10** — đo trên web đang chạy (`/api/answer`, gồm cả gửi ảnh), 25/9:

| Luồng | V5.9 | V5.10 | Thay đổi |
|---|---|---|---|
| Request đầu tiên sau khi bật web | ~19 s | ~0,35 s | `ai_engine.warmup()` nạp CLIP, DINOv2, index, RAG lúc khởi động (web khởi động ~18 s) |
| Câu hỏi có trong kho / vé-giờ đã xác minh | 0,16–0,2 s | 0,3–0,4 s | +~0,1 s do DINOv2 |
| RAG ngữ nghĩa (lần đầu) | ~6 s | ~0,35 s | nạp trước |
| Câu hỏi tổng quan | ~3,7 s | ~0,3 s | dùng mô tả cục bộ |
| Tra Wikipedia (chưa cache / đã cache) | ~8,4 s | ~0,5–6 s / ~0,4 s | lọc tiêu đề trước, dừng sớm, cache |
| Ảnh lạ (OCR + VLM) | 14–35 s | 4–6 s | xem dưới |

**Ảnh lạ:** SmolVLM-500M (chế độ CPU) không làm theo yêu cầu trả JSON — chỉ ra
"Ho Chi Minh City." hay "Hanoi." — nên mất 14–35 s mà luôn "chưa xác định". V5.10:
ảnh 512 px không cắt ô, prompt mô tả ngắn, tối đa 60 token, chỉ lấy MÔ TẢ (không tin
tên riêng mô hình 500M đoán); kèm gợi ý 3 địa danh gần nhất, ghi rõ "chưa đủ chắc".
Đồng thời sửa lỗi: khi không có tên ứng viên, nhánh này từng tìm Wikipedia bằng
chính câu mô tả hình ảnh và lấy bài đầu tiên — tức trả thông tin của địa điểm
không liên quan. Với địa danh đã nhận ra mà kho + Wikipedia không có câu trả lời,
VLM chế độ CPU không được gọi nữa (không trả lời được câu hỏi kiến thức); trả lời
"chưa có thông tin đủ chắc". GPU (Qwen3-VL 2B) giữ nguyên hành vi cũ.

### 4. Đầu-cuối: hệ thống chính so với baseline BLIP (V5.17, 2/10)

Mục 1 và 2 đo RIÊNG từng tầng (nhận diện chỉ ảnh; hỏi đáp khi địa danh cho trước). Mục này
đo cả chuỗi ảnh + câu hỏi → câu trả lời như người dùng gặp, cho cả hai giai đoạn, trên CÙNG
214 cặp (107 ảnh Test × 2 câu hỏi giữ riêng `qa_eval_heldout_v516.json` của địa danh) và
bằng CÙNG hàm chấm (`vqa_model/scripts/eval_common.py`, so sánh không dấu):

```powershell
.venv_gpu\Scripts\python.exe vqa_model\scripts\train_blip_vqa.py   # ~1 giờ, GPU
.venv_gpu\Scripts\python.exe vqa_model\scripts\evaluate.py         # BLIP trên Test
python scripts\evaluate_end_to_end.py                              # hệ thống chính + bảng so sánh
```

| Test, 214 cặp | BLIP fine-tune (giai đoạn 1) | Hệ thống chính (giai đoạn 2) |
|---|---|---|
| Đúng — câu trả lời chứa nguyên văn đáp án | 0,271 | **0,659** |
| Đúng — chấm dễ dãi cho BLIP (đáp án gần nhất trong kho) | 0,467 | – |
| Trả lời SAI | 0,729 | **0,131** |
| Không trả lời (ảnh bị từ chối / cần tra ngoài) | 0 | 0,210 |
| Ảnh lạ (279 cặp): bị trả lời | 1,000 | **0,068** |
| Câu hỏi ngoài kho (630 cặp): trả lời bằng một đáp án trong kho | 0,76 | **0,006** |

McNemar trên từng cặp: 94 cặp chỉ hệ thống chính đúng, 11 cặp chỉ BLIP đúng (p < 10⁻⁶); so
sánh bảo thủ (BLIP chấm dễ dãi) 64 so với 23 (p = 1,3·10⁻⁵). BLIP gốc chưa fine-tune: 0.

Cách đo hệ thống chính (`scripts/evaluate_end_to_end.py`): đúng luồng `analyze()` của web —
nhận diện tập mở bằng đặc trưng đã lưu và ngưỡng đã hiệu chỉnh, tên địa danh trong câu hỏi,
`answer_known_local` — dừng trước bước cần mạng/VLM (1 cặp cần tra ngoài, 2 cặp cần nhìn ảnh
được tính là không trả lời, như cấu hình D). Phần "không trả lời" 0,21 gần như toàn bộ là ảnh
đã biết bị từ chối oan (42/214) — trên web các ảnh này vẫn có 3 nút gợi ý "Là …?" (mục 1).
Theo tiêu chí của cấu hình D (câu Q&A được chọn là gold, kèm đúng địa danh): 0,645.

Vì sao BLIP chấm thêm kiểu dễ dãi mà hệ thống chính thì không: BLIP sinh câu ngắn một ý, nên
quy về đáp án gần nhất trong kho là công bằng; hệ thống chính trả đáp án KÈM ngữ cảnh (trung vị
41 từ), quy về đáp án gần nhất theo trùng từ sẽ lệch sang câu khác trùng phần ngữ cảnh (cũng vì
vậy token-F1 của nó thấp hơn BLIP: 0,36 so với 0,47 — F1 phạt câu dài, không phản ánh đúng/sai).

Đọc kết quả: chênh lệch đến từ đúng hai hạn chế mà kiến trúc giai đoạn 2 được thiết kế để
khắc phục — (1) BLIP không có cơ chế từ chối: ảnh lạ, câu hỏi ngoài kho đều nhận câu trả lời
tự tin (gọi ảnh Bệnh viện Từ Dũ là "Bến Nhà Rồng"); (2) BLIP thuộc lòng đáp án gắn với cách hỏi
và nhận diện địa danh kém (35 câu trả lời có nêu tên địa danh, chỉ 57% đúng nơi); thêm nữa,
tokenizer BERT tiếng Anh làm mất dấu và lẫn token tiếng Anh vào câu ("… gán nhầm cho hostel").
Giới hạn: một lần chạy, siêu tham số không dò; GPU 4 GB buộc đóng băng bộ mã hoá ảnh và
embedding từ (chi tiết + ví dụ: `vqa_model/README.md`). Tập giữ riêng được dùng lần thứ 5 (lần
đầu đo đầu-cuối), không chỉnh gì theo kết quả. Bảng đo với index V5.17 (586 ảnh Reference — đúng
tập BLIP học); V5.18 thêm 13 ảnh Reference (mục 1) nhưng không đo lại bảng này để hai bên vẫn
cùng dữ liệu.

## Trạng thái hoàn thiện (cập nhật gần nhất)

- ✅ Code: đã kiểm tra cú pháp + import + chữ ký hàm toàn bộ 37 file `.py`,
  không lỗi. Đã soát kỹ từng dòng 4 file lõi (`ai_engine.py`,
  `fast_qa_engine.py`, `open_world_engine.py`, `visual_qa.py`) — tìm và
  sửa 3 lỗi thật:
  - Semantic RAG được định nghĩa nhưng chưa từng được gọi (code chết) —
    đã nối vào `analyze()` đúng vị trí, có test.
  - Câu hỏi không có dữ liệu khớp bị ghép thành câu vô nghĩa (ví dụ
    "...có mốc thời gian liên quan là Dữ liệu hiện tại chưa có...") —
    đã sửa, trả về thông báo sạch.
  - Câu trả lời bị lặp ý khi ghép thêm mô tả tổng quát — đã sửa bằng cách
    tách câu, chỉ thêm nội dung thực sự mới. Đồng thời tăng độ chi tiết
    câu trả lời từ trung bình ~1.5 câu lên ~4.6 câu/câu trả lời.
  - `open_world_engine.py` và `visual_qa.py`: đã đọc toàn bộ, không phát
    hiện lỗi thêm.
- ✅ `practical_info.json` (V5.15 → V5.16, 26–27/9): **50/50** địa danh (V5.15: 14/50) có
  thông tin vé/giờ mở cửa kèm nguồn. Đối chiếu lại với trang CHÍNH THỨC thì mục cũ của Dinh Độc Lập sai
  giờ (ghi 7h30–17h có nghỉ trưa; trang dinhdoclap.gov.vn: 7h–18h hằng ngày) và thiếu
  bảng giá combo từ 1/8/2025 — đã sửa. Thêm giá vé 6 bảo tàng theo bảng giá HĐND
  TP.HCM thông qua ngày 27/8/2026 (Chứng tích, Mỹ thuật, Bảo tàng TP.HCM, Lịch sử:
  60.000đ; Bến Nhà Rồng – Bảo tàng Hồ Chí Minh chi nhánh TP.HCM, Tôn Đức Thắng, Phụ
  nữ Nam Bộ: 20.000đ) — bài báo không nêu ngày áp dụng và trang bán vé Bảo tàng Chứng
  tích vẫn ghi 40.000đ, nên câu trả lời nêu cả hai mốc và khuyên kiểm tra trước khi đi.
  Địa đạo Củ Chi: chỉ giá khách trong nước (35.000đ) khớp giữa các nguồn; giá khách
  nước ngoài các nguồn ghi khác nhau (85.000đ / 120.000đ) nên nói rõ là chưa thống nhất.
  Còn lấy từ trang tổng hợp, CHƯA đối chiếu được trang chính thức (trang không tải
  được): Bitexco Skydeck, Thảo Cầm Viên, Suối Tiên, Đầm Sen. Nhận thêm cách hỏi phí
  thường gặp ("vé vào cửa", "mất phí", "tốn tiền", "có miễn phí không") — tránh cụm bỏ
  dấu nhập nhằng như "mat tien" (= "mặt tiền") và "mien phi" đơn lẻ (= "wifi miễn phí").
  **V5.16 (27/9): 50/50 địa danh** (`archive/script_cu/scripts/practical_info_v516.py`, không ghi đè mục
  cũ). Kiểm tra lại: 36 địa danh còn lại KHÔNG có trang chính thức đăng giá/giờ, còn các
  trang du lịch thì ghi mâu thuẫn nhau (vd giờ Bưu điện 7h–19h hay 6h–22h), nên:
  không gian công cộng (phố, cầu, công viên, hồ, bến, cột cờ — 12 nơi) → "không bán vé";
  cơ sở tôn giáo (16 nơi) → "không bán vé tham quan" + lưu ý trang phục/ứng xử, KHÔNG ghi
  giờ; chợ (3) → không bán vé, giờ chưa thống nhất. Mục riêng có nguồn: Nhà thờ Đức Bà
  (đang trùng tu từ 7/2017, chỉ tham quan bên ngoài, bên trong vẫn sinh hoạt tôn giáo —
  Dân trí 21/3/2026), Trụ sở UBND (thường không mở cửa tham quan; lần đầu đón khách
  30/4/2023 — Wikipedia), Nhà hát (vé theo suất diễn), Bưu điện (không thu phí), Hội
  quán Ôn Lăng (6h15–17h — Wikipedia), Bảo tàng Áo dài (50.000/30.000đ, 8h30–17h30 —
  trang du lịch, ghi rõ chưa phải nguồn chính thức). 20/50 địa danh có URL nguồn riêng;
  30 địa danh còn lại chỉ có quy tắc theo loại địa điểm (ghi rõ trong `source_title`).
  Giờ mở cửa hỏi ở nơi chưa có nguồn vẫn trả lời "chưa có nguồn đáng tin" (không đoán).
  Nhận thêm "vé vào nhà thờ bao nhiêu tiền", "vào chợ có mất tiền không" (mẫu có ranh
  giới từ, kiểm tra trước ý định "vào bên trong"). Câu hỏi lượng khách/thời tiết ("chiều
  nay có đông không", "mai có mưa không" — từng khớp RAG sai) → nói thẳng hệ thống không
  có dữ liệu thời gian thực (`realtime_unavailable`); 0/512 câu kho + eval bị bắt nhầm.
- ✅ **Đánh giá tầng hỏi đáp**: tập kiểm thử paraphrase **212 câu, phủ đủ 50/50
  địa danh**, kèm script `evaluate_qa_retrieval.py` (3 cấu hình so sánh) và
  `build_qa_eval_set.py` (tái lập cách xây tập kiểm thử). Đã chạy thật cấu
  hình A: Hit@1 = 0.6462, Hit@3 = 0.9198, MRR = 0.7855.
- ✅ **Đã sửa lỗi dữ liệu**: `vqa_dataset.json` ghi ID `nhathoChatam` (chữ C
  hoa) trong khi `landmarks.json` ghi `nhathochatam` → 6 câu Q&A bị mồ côi và
  Nhà thờ Cha Tam tuy nhận diện được ảnh nhưng không bao giờ tìm thấy câu trả
  lời, luôn phải rơi xuống tra Wikipedia. Nay 50/50 địa danh đều đủ 6 câu.
- ✅ **Nâng cấp dữ liệu Q&A** (xong 26/9 ở V5.14 — 47/50 địa danh có Q&A thật; 3 địa
  danh không có nguồn giữ câu mẫu): ban đầu 35/50 địa danh chỉ có bộ 6 câu hỏi
  mẫu giống hệt nhau (sinh tự động). Đã thay bằng Q&A THẬT có tra cứu nguồn
  cho 6 địa danh (Nhà thờ Tân Định, Bảo tàng Mỹ thuật, Chợ Bình Tây, Chùa
  Vĩnh Nghiêm, Chùa Giác Lâm, Chùa Xá Lợi) — xem `archive/script_cu/scripts/upgrade_template_qa.py`.
  Việc này làm Hit@1 tăng từ 0.6462 lên 0.6651.
  V5.14 nâng thêm 26 địa danh từ bài vi.wikipedia (mục 2 "Kết quả thực nghiệm").
  Ngoài ra ở các địa danh chưa nâng cấp, câu "giới thiệu ngắn gọn" và "có gì
  nổi bật" trùng đáp án nhau — nên xem là 5 câu thực chất thay vì 6.
- ✅ **25/9 — chạy thật**: cấu hình B/C/D tầng hỏi đáp, pipeline nhận diện V5.7
  đầy đủ (390 ảnh sạch sau khi bỏ ảnh trùng + sai nhãn, 59 ảnh ngoài phạm vi,
  index CLIP, hiệu chỉnh ngưỡng, benchmark Test), và web app đầu cuối qua Flask
  test client (`/`, `/api/health`, `/api/answer` với ảnh Test thật: kiến trúc sư,
  giá vé/giờ mở cửa → `practical_info.json` hoặc "chưa có nguồn", câu hỏi chung,
  câu kho không có, câu ngoài phạm vi, ảnh lạ → open-world). Số liệu ở mục
  "Kết quả thực nghiệm".
- ✅ **V5.8 tầng hỏi đáp**: Hit@1 luồng web 0,6934 → 0,7783, trả lời nhầm câu
  ngoài kho 7,1% → 0,4%; sửa các lỗi trả lời sai nội dung khi tra Wikipedia (mục 2).
- ✅ **V5.9 dữ liệu ảnh**: +345 ảnh Commons đã xem từng tấm (735 ảnh, 0 nhóm trùng),
  chạy lại toàn bộ pipeline nhận diện; closed-set 0,67, top-5 0,90, nhưng từ chối
  ảnh lạ yếu đi (FPR 0,41) — xem "Cách đọc V5.9" ở mục 1.
- ✅ **V5.10 tốc độ + độ chính xác**: backbone truy hồi CLIP + DINOv2-small (Test:
  known accuracy 0,45 → 0,58, FPR 0,41 → 0,34, sai lớp 5,8% → 3,8%); QA luồng web
  Hit@1 0,7783 → 0,8113 (trả lời nhầm ngoài kho giữ 0,43%); request đầu 19 s →
  0,35 s, ảnh lạ 14–35 s → 4–6 s; sửa 3 đường trả lời sai nội dung (Wikipedia bằng
  mô tả ảnh, câu Wikipedia không liên quan câu hỏi, VLM CPU cho câu hỏi kiến thức).
  Kiểm thử `scripts/test_paraphrases.py` 15/15.
- ✅ **V5.11 tập mở (26/9)**: phát hiện tập ảnh lạ lỗi (26/59 ảnh là Dinh Độc Lập / Bến
  Thành lặp lại, ở cả Validation lẫn Test) → số liệu ảnh lạ V5.7–V5.10 không hợp lệ;
  thu lại 82 ảnh lạ đã xem + 283 ảnh lớp nền; audit trùng giữa các bộ ảnh (0 nhóm).
  V5.12 mở rộng tập ảnh lạ lên 95 + 93 ảnh (42 địa danh): Test FPR 0,075 (khoảng tin
  cậy 0,04–0,15), phát hiện ảnh lạ 0,92, nhận đúng 0,55; ablation: lớp nền giảm FPR
  0,118 → 0,075 (`scripts/ablation_open_set.py`).
- ✅ **V5.13 ảnh đã biết (26/9 tối)**: xem lại từng ảnh trong 390 ảnh gốc → loại 186
  (không nhận ra / gần trùng / 9 sai nhãn), thêm 211 ảnh Commons đã xem; 759 ảnh, chia
  lại. Test: closed-set 0,88, known accuracy 0,72, top-5 0,96, từ chối oan 0,25,
  FPR 0,16, AUROC 0,81/0,84.
- ✅ **V5.16 (27/9) — ảnh cho 5 địa danh chưa có ảnh** (`scripts/collect_web_images.py`):
  Commons đã hết nên lấy từ (1) Flickr CC qua Openverse (Bảo tàng Phụ nữ Nam Bộ — loại ảnh
  "Vietnamese Women's Museum" vì chụp ở HÀ NỘI; ảnh "lantern street" trên Flickr bị loại hết
  vì trang gốc cho thấy chụp ở Hội An / không rõ nơi) và (2) ảnh trong bài báo VnExpress,
  Thanh Niên, Tuổi Trẻ, PLO, SGGP viết riêng về địa danh — bản quyền của toà soạn: ghi
  `license = research-only`, CHỈ dùng nội bộ cho nghiên cứu, KHÔNG phân phối lại cùng
  dataset. Xem từng ảnh, loại ảnh hiện vật/chân dung/bản đồ: giữ 46/153 ảnh — Áo dài 9, Phụ
  nữ Nam Bộ 5, Công viên Thủ Thiêm 10, Nam Thiên Nhất Trụ 8, phố lồng đèn 11, Nhà thờ Thủ
  Đức +3. Tổng 805 ảnh, 0 nhóm trùng. `split_dataset.py --keep-existing` giữ nguyên tập của
  ảnh cũ, lớp MỚI có ảnh lần đầu thì chia bình thường. Test 110 ảnh đã biết + 93 ảnh lạ:
  closed-set 0,873, known accuracy 0,691, top-5 0,964, FPR 0,151 [0,09–0,24] (hàm dò chọn
  w = 0,5; T = 0,6811; M = 0,0446; B = −0,0209). Mỗi địa danh mới chỉ có 1 ảnh Test (2/5
  đúng) — quá ít để kết luận riêng cho nhóm này. Cùng ngày: `practical_info.json` 14 → 50/50
  địa danh, câu hỏi thời gian thực, tập kiểm thử QA độc lập (mẫu + script chấm, mục 8
  "Việc tiếp theo"). Sửa 1 câu trả lời SAI thông tin: hỏi "ai thiết kế" Bưu điện từng
  nhận câu Wikipedia "thiết kế bởi Gustave Eiffel" (nhầm lẫn phổ biến; vi.wikipedia mở đầu
  và en.wikipedia đều ghi Marie-Alfred Foulhoux) → thêm câu Q&A có nguồn
  (`archive/script_cu/scripts/qa_fix_v516.py`; thêm cả người thiết kế Nhà thờ Đức Bà — J. Bourard; kho 302
  câu) + nhận câu có/không "có phải X thiết kế không". Độ chính xác tầng hỏi đáp (mục 2
  "Kết quả thực nghiệm"): tập GIỮ RIÊNG 100 câu 0,67 → 0,70 (sửa luật) → **0,80** (thêm
  596 cách hỏi khác làm khoá phụ); nhầm ngoài kho 0,43% → 0,71%; `test_paraphrases.py` 15/15.
  29/9 (V5.16b): +19 ảnh Reference, sửa rò rỉ nhóm nguồn; Test (107 + 93, làm sạch) nhận đúng
  0,598 → 0,664, FPR 0,097 → 0,075, AUROC 0,768 → 0,803 (mục 1, đầu phần V5.16b).
  Nhận diện: câu hỏi nêu tên địa danh (nằm trong top-5 ảnh) giúp nhận đúng ảnh đã biết
  0,69 → 0,96 trên Test (mục 1, cuối phần nhận diện).
- ✅ **V5.15 (27/9)**: Q&A thật cho 3 địa danh cuối (50/50), `practical_info.json` 8 →
  14 địa danh và sửa giờ/giá Dinh Độc Lập theo trang chính thức (mục `practical_info`
  ở trên).
- ✅ **V5.14 Q&A (26/9)**: Q&A thật cho 26 địa danh (47/50 địa danh có Q&A thật); luồng
  web Hit@1 0,8160 trên tập kiểm thử mới, trả lời nhầm câu ngoài kho 0,43%; sửa 3 lỗi
  định tuyến (RAG bị chặn nhầm, câu nhận diện hút mọi câu, tiện ích/quy định) và 1 lỗi
  từ khoá ("cho ngôi" ≠ "chỗ ngồi"). Kiểm thử `scripts/test_paraphrases.py` 15/15.
- ✅ **V5.17 (2/10) — baseline BLIP (giai đoạn 1) chạy thật + đo đầu-cuối.** Máy có GPU
  RTX 3050 Laptop 4 GB (README cũ ghi "không GPU"); baseline chạy trong `.venv_gpu` (torch
  CUDA), web giữ torch CPU vì thấy CUDA thì `open_world_engine.py` chuyển sang Qwen3-VL. Code
  baseline cũ chưa từng chạy và có lỗi thiết kế (chia train/test theo địa danh → ≈ 0 do cách
  chia; đáp án cắt ở 16 token; token đầu `[CLS]` thay `[DEC]`; chấm khớp nguyên câu) — viết lại
  dùng chung split ảnh và cách chấm với hệ thống chính. Kết quả trên cùng 214 cặp Test: hệ
  thống chính 0,66 / BLIP 0,27 (0,47 chấm dễ dãi); ảnh lạ bị trả lời 7% / 100%; câu ngoài kho
  bị trả lời bằng kho 0,6% / 76% (mục 4 "Kết quả thực nghiệm").
- ✅ **V5.18 (4/10) — từ chối oan ở chùa/hội quán.** Validation cho thấy ảnh tôn giáo bị từ chối
  oan 45% (nhóm khác 16%), do margin nhỏ giữa các chùa giống nhau. Thử logistic regression thay
  kNN: kém hơn trên Validation → không dùng. Thêm 13 ảnh Reference đã xem (Flickr CC): Test nhận
  đúng 0,664 → 0,692, FPR 0,075 → 0,097 (trong sai số); bắt 3 lỗi nguồn (ảnh sai nơi, ảnh gắn
  nhầm tên, cùng tác giả với ảnh Test) — mục 1, đầu phần V5.18.
- ✅ **V5.19 (5/10) — fine-tune DINOv2-small: đã thử, chưa dùng.** Validation: nhận đúng 0,725 →
  0,802, closed-set 0,855 → 0,893, AUROC 0,78/0,85 → 0,84/0,87, nhưng FPR 0,063 → 0,105; cân bằng
  +0,017 < ngưỡng 0,02 đặt trước → giữ DINOv2 gốc, không chạy Test (mục 1, đầu phần V5.19). Từ
  5/10 Smart App Control chặn torch CUDA trong `.venv_gpu` → huấn luyện trên CPU (35 phút).
- ✅ **V5.39 (14/10) — giao diện: nhận diện Sài Gòn ngay khi vào web.** Đầu trang có đường chân trời Sài Gòn vẽ
  bằng SVG; dải 8 ảnh mẫu (Bến Thành, Đức Bà, Bưu điện, Dinh Độc Lập, Nhà hát, Bitexco, Landmark 81, chùa Ngọc
  Hoàng) bấm là hỏi "Đây là đâu?" ngay. Ảnh mẫu là ảnh TẬP TEST (không nằm trong chỉ mục), giấy phép mở
  (CC BY / BY-SA / CC0, ghi nguồn ở chân trang), chọn ảnh được nhận đúng qua `/api/answer` — đây là ảnh trình diễn,
  không phải số đo. `web_app.py` cho trang mở từ ổ đĩa tải `/samples/*`. Mô hình, dữ liệu, số liệu không đổi;
  `tests/test_frontend.cjs` 7/7.
  Sau đó (người dùng: "phân bổ hình ảnh sang 2 bên, đẩy phần chính lên", "mặc định 100% chia ảnh sang 2 bên và cân
  đối", "phóng to ảnh thêm 1 chút và không tự chạy câu trả lời"): phần chính lên ngay dưới đường chân trời; 8 ảnh mẫu
  chia hai cột hai bên (4 + 4) từ màn hình 1024 px (máy tính ở zoom 100%), rộng 124–156 px theo màn hình, ảnh thẳng
  hàng hai bên, khoảng cách CỐ ĐỊNH 24 px — bản đầu giãn cột theo chiều cao phần chính nên mỗi lần thêm câu trả lời
  ảnh lại xê dịch (người dùng: "nhảy ảnh nhiều quá gây khó chịu"); nay cột cao xấp xỉ khối ảnh + câu hỏi (lệch
  ≤ 35 px) và đo vị trí 8 ảnh trước / sau khi thêm 6 câu trả lời dài ở 1920 / 1536 / 1280 px: không đổi 1 px. Màn
  hình cao ≥ 820 px thì cột đứng yên bên cạnh lúc cuộn; màn hình hẹp hơn 1024 px thì ảnh mẫu nằm dưới phần chính.
- ✅ **V5.39 (15/10) — sửa các điểm khó dùng của web theo danh sách nhận xét (người dùng: "sửa đi").** Mạng yếu:
  ảnh > 1,5 MB thu nhỏ trong trình duyệt còn cạnh dài 1600 px (máy chủ chỉ cần ~1536 px), GIỮ thẻ EXIF của ảnh gốc
  (GPS; thẻ xoay đặt về 1 vì đã vẽ lại đúng chiều — thử ảnh JPEG thật: GPS đọc lại y hệt, ảnh không bị xoay hai lần);
  máy chủ giữ tạm ảnh trong bộ nhớ (≤ 64 MB, không ghi đĩa) và trả `image_id` — câu hỏi tiếp theo chỉ gửi mã ảnh, máy
  chủ đã bỏ ảnh thì trả 410 và web tự gửi lại (câu trả lời bằng mã ảnh giống hệt gửi ảnh). Lúc chờ có đếm giây và nút
  Huỷ; báo lỗi đúng nguyên nhân (quá 45 giây: mạng chậm hoặc máy chủ bận; không kết nối: máy chủ tắt hoặc mạng gián
  đoạn); đèn mất kết nối tự kiểm tra lại mỗi 10 giây. Máy 1366×768: đầu trang + đường chân trời thấp hơn, màn hình
  thấp thì ô ảnh thấp lại và ẩn hai nút chọn ảnh sau khi đã có ảnh (còn nút "Đổi ảnh") để thấy nút Hỏi, tên ảnh mẫu in
  trên ảnh để thấy đủ 4 ảnh mỗi bên. Điện thoại: lời nhắc "Chưa có ảnh? Xem ảnh mẫu" trong ô ảnh, bỏ "kéo thả" trên
  màn hình cảm ứng, mỗi dãy gợi ý một hàng vuốt ngang, nút ≥ 44 px; bỏ 2 nút gợi ý trùng tên. Câu trả lời dài mỗi câu
  một dòng, giá vé / giờ in đậm; nguồn bấm được (trang chính thức kèm ngày kiểm tra, hoặc bài Wikipedia). Ảnh chưa
  nhận ra: nói rõ hệ thống chỉ biết một số địa danh + danh sách tra ở chân trang (`/api/landmarks`). Thẻ "Góp ý" nhỏ ở
  mép phải màn hình, bấm mở bảng điền (`/api/feedback`, chỉ ghi câu hỏi / câu trả lời / góp ý, KHÔNG ảnh, vào
  `artifacts/user_feedback.jsonl` — không lên GitHub, không vào bản nộp). Chế độ tối bật bằng nút trên đầu trang (mặc
  định vẫn sáng). Theo ý người dùng: giữ câu hỏi dưới ảnh và tên địa điểm đầu cột phải như cũ; bỏ "Không phải nơi
  này?", sao chép / chia sẻ. Chưa làm: ảnh nhỏ trong nút gợi ý (ảnh dataset có ảnh research-only, không được phát lại),
  giao diện tiếng Anh (người dùng chọn chỉ tiếng Việt), tên tác giả / trường ở chân trang (cần người dùng cho).
  Kiểm thử: JS 12/12 (thêm 5), Python 62/62, hồi quy 15/15; web chạy lại 15/10, thử qua link công khai.
  Đợt sau (người dùng chọn giữ ảnh mẫu hai bên): cột phải thành một khung riêng cao bằng cột trái (hướng dẫn "Cách
  dùng" + "Có thể hỏi về", sau đó là câu trả lời); ô ảnh 16:9 thay 4:3 (thấp hơn 25%); nút Hỏi khi đủ ảnh + câu hỏi
  nền vàng đồng đậm với nhãn "Hỏi về địa điểm này", chưa đủ thì xám viền nét đứt; chữ phụ / viền / chữ gợi ý đậm hơn
  (--ink-soft #44525D, --muted #525E68, --line-strong #B1A487); nhãn "Thử với địa danh có sẵn" đầu mỗi cột ảnh mẫu.
  Máy 1366×768: thấy đủ ảnh, câu hỏi, nút Hỏi và 4 ảnh mẫu mỗi bên không cần cuộn.
  Sau đó (người dùng: "bớt bị nhận ra là AI"): bỏ các dấu hiệu giao diện làm sẵn trong phần người dùng thấy, không
  đổi bố cục: emoji (📷 🖼️ 📍 🌙 ◈) -> icon SVG nét mảnh / chữ "Nền tối"; bỏ gạch ngang dài "—" và giọng "mình" trong
  chữ giao diện và thông báo lỗi (cả thông báo của web_app.py); bỏ dòng thừa ("Câu trả lời sẽ hiện ở khung này."),
  tiêu đề chữ in hoa giãn; "Có thể hỏi về" thành bảng hai cột; bóng đổ nhẹ, bo góc 6–8 px, logo nền phẳng. Câu gửi lên
  máy chủ giữ nguyên ("<tên nơi> — <câu hỏi>"). Câu trả lời do máy chủ tạo (vd "Mình đã nhận diện…") CHƯA đổi — đổi
  phải đo lại hỏi đáp. JS 12/12. Sau đó người dùng muốn "vuông hẳn": mọi góc vuông (border-radius 0, cả logo).
  Rồi "icon giống người": vẽ lại 6 icon (logo tháp đồng hồ Bến Thành, máy ảnh, ảnh, ghim, dấu đóng) theo kiểu vẽ
  tay hợp với đường chân trời: nét hơi lượn, vòng tròn không khép kín, góc không đều; nút "Gửi góp ý".
  Thẻ địa điểm (người dùng thấy trang "thiếu thiếu"; mình đề xuất, người dùng đồng ý): khi đã nhận ra một nơi, dưới tên
  có loại di tích + quận, câu giới thiệu đầu tiên, vé / giờ mở cửa, nút "Chỉ đường" (Google Maps theo tên), 3 nơi cùng
  quận (mở bản đồ). Máy chủ (`web_app.place_card`, gửi kèm `place_card` trong /api/answer) chỉ rút gọn vé / giờ khi
  CHẮC: "Không bán vé" khi nguồn ghi không bán / không thu phí và không có giá nào (33 nơi), "Theo suất biểu diễn"
  (Nhà hát — trước đó quy tắc "miễn phí" bắt nhầm câu "chụp ảnh mặt tiền miễn phí"), giờ chỉ khi đúng một khung giờ
  (4 nơi; Landmark 81 có hai khung giờ -> không rút gọn); còn lại là nút "Xem" hỏi luôn câu đó để nhận câu trả lời đầy
  đủ có nguồn. Kiểm thử thêm: JS 13/13, Python 64/64 (thêm 2 về thẻ); web chạy lại 15/10, thử qua link công khai.
  (17/10) SỬA: trong 79 mục thông tin tham quan chỉ 32 mục có nguồn cụ thể (URL + ngày kiểm tra); 47 mục là "quy tắc
  chung theo loại địa điểm (không phải nguồn chính thức)". Trước đó thẻ ghi "Không bán vé" kèm "kiểm tra ngày…" cho cả
  các mục này, và câu trả lời ghi "Thông tin tham quan có nguồn xác minh". Nay: mục không có nguồn -> thẻ ghi "Thường
  không bán vé" (31 nơi; "Không bán vé" còn 2 nơi có nguồn: Nhà thờ Đức Bà, Bưu điện), không ghi ngày kiểm tra; câu trả
  lời ghi "Thông tin chung theo loại địa điểm, chưa có nguồn chính thức". JS 17/17, Python 64/64.
- ✅ **V5.39 (17–18/10) — báo cáo đồ án.** `docs/BAO_CAO_DO_AN_HCM_TourVQA.docx` (xuất từ bản soạn trên claude.ai): Chương 1–6
  + tài liệu tham khảo (29 mục; 10 mục đã đối chiếu lại tác giả / nơi đăng trên web), lưu đồ (Hình 3.1), ERD mô hình dữ liệu
  theo đúng tên trường các tệp JSON (Hình 4.1), biểu đồ đánh đổi ngưỡng (Biểu đồ 4.1), kiến trúc (Hình 5.1), ảnh giao diện,
  mục 4.1.4 quy trình xây dựng dữ liệu và 2.1.9 so sánh với sản phẩm thực tế (Google Lens, Apple Visual Look Up, trợ lý AI,
  GeoSpy, VietnamTravel). Số liệu lấy từ kết quả đo V5.39; các số lạc quan (tập đã dùng khi phát triển) đều ghi rõ. Bấm ảnh mẫu nay CHỈ nạp ảnh — người dùng tự gõ / chọn câu hỏi rồi bấm Hỏi. Bỏ dòng "62 địa danh".
  Chụp màn hình thử ở 1920 / 1536 / 1366 / 1280 / 1024 / 520 px; JS 7/7.
- ✅ **V5.39 (18/10) — gọn giao diện theo yêu cầu người dùng.** Bỏ dòng "kiểm tra ngày …" ở thẻ địa điểm và sau nguồn
  câu trả lời (máy chủ không gửi trường `verified` trong `place_card` nữa; dữ liệu `last_verified` vẫn giữ). Thẻ "Góp ý" về
  lại dạng thẻ dọc dính mép phải màn hình (trước đó đã thành chữ ở chân trang). Bỏ chân trang (lời nhắc kiểm tra giá vé,
  danh sách địa danh, nguồn ảnh mẫu, ghi chú ảnh / góp ý, dòng tên đồ án): danh sách địa danh nay mở ngay trong câu trả lời
  khi ảnh chưa nhận ra (nút "Xem danh sách địa danh"); nguồn + giấy phép 8 ảnh mẫu (CC BY / BY-SA bắt buộc ghi tác giả) thu
  vào chữ nhỏ "Nguồn ảnh" cạnh tiêu đề phần ảnh mẫu, bấm mới hiện. Báo cáo sửa theo (bỏ "ngày kiểm tra" ở phần giao diện và
  "chân trang"; số kiểm thử giao diện 13 → 17). JS 17/17, Python 64/64.
- ✅ **V5.39 (18/10) — Pylance strict 0 lỗi ở file cuối cùng.** `ai_engine.py` 489 lỗi -> 0, `web_app.py` 4 -> 0; chỉ thêm
  kiểu, không đổi hành vi. Bí danh `JsonDict`, `Vector`, `ImageIndex`, `ModelPack`, `RagPack`; kiểu cho mọi hàm và cache;
  lớp của transformers ép `Any` (khai báo kiểu của thư viện chưa đủ); sentence-transformers / easyocr nạp qua importlib
  trong cùng khối try (Pylance không thấy hai gói này); `max(best, key=best.get)` -> `key=lambda q: best[q]` (cùng kết
  quả); `qa_seconds` khởi tạo 0.0 thay cho `locals().get(...)`; bỏ hàm `_qa_similarity` không nơi nào dùng. So với bản
  gốc: 1.903 câu hỏi đáp giống hệt; 576 lượt nhận diện trên đặc trưng đã lưu (Test + Validation, có gợi ý tên trong câu
  hỏi) và 10 ảnh Test chạy THẬT qua CLIP/DINO + analyze() giống hệt (cả vector đặc trưng). Khác duy nhất: thứ tự các tên
  gọi cùng độ dài trong `LANDMARK_ALIASES` — vốn đổi theo mỗi lần chạy Python (sắp từ một set), không ảnh hưởng kết quả.
  Python 64/64, JS 17/17.
- ✅ **V5.39 (19/10) — rà soát độ chính xác của dữ liệu và báo cáo.** (1) 302 hỏi–đáp có trích dẫn (V5.34–V5.36):
  trích dẫn còn nguyên văn trong bài nguồn đã lưu, mọi con số trong câu trả lời nằm trong trích dẫn, kho khớp 100% bản soạn.
  (2) 303 hỏi–đáp gốc + mô tả 50 địa danh cũ: đối chiếu tự động con số / tên riêng với bài vi.wikipedia (tải bản mới, 48/50
  địa danh có bài) rồi duyệt tay các mục lệch và tra web cho phần Wikipedia không có. SAI đã sửa (7 địa danh, 12 mục):
  tháp Nhà thờ Tân Định "khoảng 58 m" -> 52,6 m (+ thánh giá 3 m); tháp Quán Thế Âm chùa Vĩnh Nghiêm "32 m" -> gần 40 m;
  chợ Bình Tây "xây 1928–1930" -> khai thị 28–30/9/1928 (ghi chú nguồn du lịch ghi 1928–1930); Bến Nhà Rồng "từ 1979 là
  Bảo tàng" -> 1979 khu lưu niệm, 1995 Bảo tàng HCM – Chi nhánh TP.HCM; phố lồng đèn "tên gọi có từ cuối thập niên 2010"
  (không nguồn) -> chưa có nguồn ghi mốc, "bị ghi sai" -> "thường được cho là viết chệch"; chùa Xá Lợi "gắn với sự kiện
  Thích Quảng Đức tự thiêu" -> trung tâm phong trào Phật giáo 1963, bị đột kích 21/8/1963, từng đặt trái tim ngài; Nhà
  hát "Gothic – Baroque" -> Flamboyant (Gothic rực rỡ) thời Đệ tam Cộng hòa. (3) Thông tin tham quan: 24/32 mục có nguồn
  khớp trang nguồn; sửa giờ Thảo Cầm Viên (nguồn ghi 7:00–17:30), giá / giờ / lối vào Landmark 81 SkyView (trang Vincom
  không còn bảng giá -> giá tham khảo mia.vn, bỏ giờ SkyView không còn nguồn), thay đường dẫn chết của Nhà hát, bỏ câu
  "cầu Ba Son người đi bộ nên ngắm từ hai bờ" (không nguồn). Sao lưu: `artifacts/archive/before_factcheck_1019/`.
  (4) Báo cáo: các số chính khớp kết quả đo; sửa chú thích bảng 4.4.1 (4 dòng là số V5.10 trên Validation nhỏ hơn); ví dụ
  3.10 tái hiện đúng (s₁ 0,963 / s₂ 0,870). Đo lại sau khi sửa dữ liệu: 212 / dev / giữ riêng 0,962 / 0,873 / 0,880,
  ngoài kho 0,35%, đầu–cuối 0,710 / 0,131 / 0,159 — không đổi (câu trả lời chợ Bình Tây được viết gọn lại sau khi bản
  đầu làm tập dev mất 1 câu do trùng từ "chợ… xây dựng"). Tập độc lập đóng băng không mở / không chạy lại.
- ✅ **V5.39 (20/10) — sắp xếp lại cấu trúc thư mục.** 7 module ở gốc chuyển vào gói `hcm_tourvqa/` (`ai_engine`,
  `recognition_core`, `fast_qa_engine`, `general_knowledge_engine`, `open_world_engine`, `visual_qa`, `web_app`; import
  tương đối trong gói, script / kiểm thử import `hcm_tourvqa.<module>`); gốc chỉ còn hai lối vào `start_ai.py` (chạy web
  bằng `python -m hcm_tourvqa.web_app`) và `run_pipeline.py`. `vqa_model/` -> `baseline_blip/` (mô hình đối chứng BLIP,
  checkpoint đi kèm). `requirements_web/lock/ocr.txt` -> `requirements.txt` / `requirements-lock.txt` /
  `requirements-ocr.txt`. Tệp tạm `artifacts/_qa_*_v537*.json` -> `artifacts/archive/`. KHÔNG đổi đường dẫn dữ liệu
  (`vqa_dataset/data/...`, `artifacts/...`) vì metadata, image index và cache đặc trưng ghi sẵn các đường dẫn này. Cập nhật
  Dockerfile (CMD `python -m hcm_tourvqa.web_app`), `make_submission.py` (thêm `hcm_tourvqa/`, `baseline_blip/`, kèm luôn
  `Dockerfile` vào ZIP), `.gitignore`, README (cây thư mục + bảng script theo nhóm), giao diện (nhắc lệnh
  `python start_ai.py`), báo cáo mục 5. Kiểm chứng: 64/64 + 17/17 kiểm thử (kiểm thử tráo engine giả đổi sang
  `sys.modules["hcm_tourvqa.ai_engine"]`); soát tĩnh 128 tên import vào gói; trước / sau khi dời: 1.903 câu hỏi đáp, 576
  lượt nhận diện và 10 ảnh analyze() thật giống hệt (khác duy nhất câu nhắc cài `requirements.txt`); chạy thử
  `start_ai.py` ở cổng 5057 (trang, API, hỏi tiếp bằng image_id) đạt; ZIP dry-run đúng thành phần. Trong nhật ký này,
  các mục trước 20/10 dùng đường dẫn cũ: `web_app.py` = `hcm_tourvqa/web_app.py` (tương tự 6 module kia),
  `vqa_model/` = `baseline_blip/`, `requirements_lock.txt` = `requirements-lock.txt`.
- ✅ **V5.39 (21/10) — chặn câu trả lời sai về ngày tháng, địa chỉ, đường đi.** Lỗi thấy khi thử web (không lấy từ
  tập đánh giá): "Ngày 30/4/1975 ở đây xảy ra gì?" (Dinh Độc Lập) nhận vụ ném bom 8/4/1975; "Năm 1911…" (Nhà thờ) nhận sự
  kiện 1959; "Địa chỉ ở đâu?" (Bến Thành, Nhà thờ, Dinh) nhận câu Wikipedia lạc đề (bộ lọc chỉ đòi hai tiếng "địa", "chỉ");
  "Đường đi tới đây?" ghép "Để đến X," với câu bất kỳ ("đường dây thép… 2000 km"). Sửa: (1) `fast_qa_engine.asked_date` /
  `mentions_asked_date` — câu hỏi nêu ngày / năm cụ thể (bỏ qua "trước / sau 1975" = giai đoạn) thì câu trả lời phải nói
  đúng mốc đó; không thì `ai_engine.local_date_answer` tìm trong kho của đúng địa danh (ưu tiên đáp án hỏi–đáp, ghép câu
  mô tả cùng mốc), Wikipedia cũng lọc theo mốc, vẫn không có thì web nói chưa có thông tin. (2) Hỏi địa chỉ: câu Wikipedia
  phải có tên đường / phường / "số n + đường" viết hoa ("Thành phố Hồ…", "thánh đường Đức Bà", "Quyết định số 1272" không
  tính), không kể vị trí cũ ("đầu tiên", "nay là", "năm 19xx"…); đường đi: phải nói phương tiện (xe buýt, taxi, metro…);
  chỉ lấy 1 câu. Không có câu phù hợp -> `local_location`: "<nơi> nằm ở <quận>, TP.HCM" + nút "Chỉ đường" (Google Maps).
  (3) Hỏi giờ mở cửa mà chưa có mục giờ: dùng ghi chú về giờ trong mục tham quan khác (Bến Thành, Bình Tây, Bưu điện).
  Soát 62 địa danh × 7 câu: 0 câu trả lời sai mốc; vị trí: 32 từ kho, 150 trả quận + chỉ đường, 4 câu địa chỉ thật. Đo lại:
  212 / dev / giữ riêng 0,962 / 0,873 -> 0,881 / 0,880, ngoài kho 0,35% — không giảm; đầu–cuối đúng 0,710 (giữ), SAI
  0,131 -> 0,121, không trả lời 0,159 -> 0,168. Hai lần đo trung gian làm 212 / dev mất 3 câu ("…trước 1975, nơi này mang
  tên gì?" bị coi là hỏi năm 1975; câu 30/4 lấy câu mô tả thay vì cặp hỏi–đáp) -> đã sửa trước khi chốt (hai tập này là
  tập phát triển). Tập độc lập đóng băng không chạy lại. 68/68 + 17/17 kiểm thử (thêm 4 kiểm thử cho các lỗi trên).
- ✅ **V5.39 (22/10) — gia cố bảo mật mức ưu tiên 1 + hình giao diện mới cho báo cáo.** Theo bảng rủi ro (câu 5–6):
  R1 giới hạn tần suất mỗi người dùng (`RATE_ANSWER_PER_MIN` 30, describe 10, góp ý 5/10 phút; qua Cloudflare đếm theo
  `CF-Connecting-IP`, chỉ tin header khi yêu cầu đến từ máy này) + tối đa 2 lượt suy luận đồng thời, chờ quá 20 s trả 503;
  R2 `Image.MAX_IMAGE_PIXELS` 64 triệu + cảnh báo bom giải nén thành lỗi (ảnh 48–50 MP vẫn nhận); R6/R7 mặc định không
  ghi câu hỏi / GPS (`LOG_UNKNOWN_UPLOADS` 0) và không gửi GPS cho Nominatim (`REVERSE_GEOCODE` 0); R8 `image_id` ngẫu
  nhiên (`secrets.token_urlsafe`) thay cho băm nội dung ảnh; R12 Origin "null" cho trang mở từ file tắt được
  (`ALLOW_FILE_ORIGIN=0`, Dockerfile đặt sẵn); R13 header `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`,
  `Permissions-Policy` và CSP (script chỉ của trang + băm SHA-256 đoạn nội tuyến chọn nền tối, font Google, ảnh `blob:`),
  kiểm bằng Edge: 0 vi phạm CSP. Không thêm thư viện. 75/75 + 17/17 kiểm thử (thêm 7 kiểm thử bảo mật). Web khởi động
  lại với toàn bộ sửa 21–22/10. Báo cáo: thay Hình 5.2 / 5.3 bằng ảnh chụp giao diện hiện tại (5.3 chạy thật: ảnh mẫu
  Dinh Độc Lập + "Giờ mở cửa và giá vé?"), thêm đoạn chốt chặn hỏi đáp (mục 3.9) và đoạn bảo mật (mục 5.4), số kiểm thử 75.
- ✅ **V5.39 (26/10) — dọn chú thích trong code.** Lịch sử thay đổi để ở nhật ký này, không để trong code: bỏ nhãn
  phiên bản / ngày ở đầu chú thích (`# V5.16:`, `(21/10)`...), bỏ chữ IN HOA nhấn mạnh, đổi ký tự kiểu chế bản
  (— … → ×) sang ASCII; sửa vài chú thích đã cũ (danh sách địa danh không còn ở chân trang, `--max-fpr` mặc định 0,20).
  Chỉ đổi chú thích / docstring (so AST trước–sau) và 2 dòng trợ giúp của `run_pipeline.py`; 75/75 + 17/17 kiểm thử.
  Tên luật V5.6 / V5.7 / V5.11 trong `recognition_core.py` giữ nguyên vì báo cáo dùng các tên này cho ablation.
- ✅ **V5.39 (26/10) — chỉnh giao diện web (máy tính).** Bỏ khẩu hiệu ("Sài Gòn, qua từng bức ảnh", "Thành phố lúc lên
  đèn", "Bạn đã ghé qua chưa?"), tiêu đề nói đúng việc; cả biểu mẫu nằm trong một màn hình 900 px. Thang chữ gọn
  (12/13/15/16 px + tiêu đề), không còn chữ 10–11 px. Khung kết quả: câu trả lời ngay dưới tên địa điểm, "Về nơi này"
  (giới thiệu, vé, giờ, chỉ đường) xuống dưới, "Lịch sử hỏi đáp" đổi thành "Câu hỏi trước" (khỏi nhầm với "Lịch sử của
  nơi này?"); khung cao bằng cột hỏi, trả lời dài cuộn bên trong. Ảnh mở đầu có nút "Thử với ảnh này" (nạp ảnh Landmark
  81 + điền câu hỏi, người dùng tự bấm Hỏi). Ảnh xem trước giữ đúng tỉ lệ; đang xử lý có thanh chạy + số giây + Huỷ;
  đèn mất kết nối câu ngắn không vỡ đầu trang; ảnh chưa nhận ra có câu giải thích + gợi ý. Code: ẩn/hiện thống nhất bằng
  `hidden`, biến màu đặt theo vai trò (`--accent`, `--link`, `--danger`), bỏ nút "Đổi ảnh" trùng chức năng, chú thích
  tiếng Việt. Không đổi API / AI / dữ liệu; đoạn script nội tuyến giữ nguyên nên băm CSP không đổi. 18/18 kiểm thử
  giao diện (thêm 1) + 75/75 Python; trang thật qua máy chủ: 0 lỗi JS, 0 vi phạm CSP.
- ✅ **V5.39 (27/10) — giao diện bớt kiểu "trang mẫu".** Bỏ font có chân Lora (chỉ còn Be Vietnam Pro), tiêu đề in đậm
  thường, không in nghiêng tô màu; tên trang "HCM TourVQA" thay logo vẽ tay + nhãn chữ in hoa; biểu mẫu chia bước
  "1. Chọn ảnh / 2. Đặt câu hỏi"; khung trống bên phải để ảnh Landmark 81 ở trên, chữ và nút hỏi thử ở dưới (không phủ
  lớp tối lên ảnh); biểu tượng máy ảnh / ảnh / ghim / đóng đổi sang nét hình học chuẩn; bỏ dấu "·" làm dấu ngăn cách.
  Giữ nền kem, đỏ đất, góc vuông, ảnh thật. 24/24 kiểm thử giao diện; trang thật: 0 lỗi JS, 0 vi phạm CSP.
- ✅ **V5.39 (27/10, tiếp) — giao diện mới, dọn Problems, bỏ chú thích.**
  - Giao diện (chỉ máy tính): tông xanh lá (nền trắng xám), font Roboto, thanh đầu trang màu xanh + biểu tượng tháp
    đồng hồ Bến Thành (cả favicon). Bố cục xếp dọc: "Địa danh hôm nay" (6 ảnh Reference giấy phép CC trong
    `web/featured/`, khác 8 ảnh mẫu; thông tin trích `landmarks.json`; nút "Xem trên bản đồ", không cho hỏi bằng ảnh
    này vì ảnh đã nằm trong chỉ mục) + giới thiệu "nhận ra 62 địa danh / Xem danh sách" → khung "Ảnh và câu hỏi" (ảnh
    trái, câu hỏi phải) → "Kết quả" (trả lời trái, "Về nơi này" phải) → "Ảnh mẫu". Gợi ý câu hỏi chọn theo thử thật trên
    8 ảnh mẫu: "Đây là đâu? / Xây dựng năm nào? / Giờ mở cửa và giá vé?"; "Hỏi thêm" bỏ câu đã hỏi (bỏ "Nằm ở quận
    nào?", "Ai thiết kế?" 5/8, "Có gì đáng xem?" 0/8). Trang tự nhảy tới kết quả khi kết quả nằm ngoài màn hình.
  - Problems của VS Code: workspace `D:\DACNTT\.vscode\settings.json` dùng Pylance `standard` (strict báo ~2.540 "kiểu
    không xác định" cho numpy/torch/PIL), bật từ điển tiếng Việt cho cSpell; sửa ~90 lỗi thật trong script / kiểm thử
    (`reconfigure` trên `TextIO`, giá trị `None` từ `load_image_index` / `get_dino` / `auroc` / `wilson_ci`, kiểu dict,
    biến `ci` trùng hàm `ci()`, `Image.Resampling.BICUBIC`). Pyright `standard` trên 49 file Python: 0 lỗi.
  - Bỏ toàn bộ comment và docstring trong code (49 file Python, JS, CSS, HTML, Dockerfile) theo yêu cầu; so AST trước /
    sau: phần lệnh không đổi. Script thí nghiệm sẽ tính lại cache đặc trưng một lần (dấu vân tay mã nguồn đổi).
  - Kiểm thử: 75/75 Python, 27/27 giao diện. Link công khai qua Cloudflare chạy được (link đổi mỗi lần mở lại).
- ✅ **V5.39 (03/11) — số tầng / chiều cao / chiều dài lấy từ mô tả; công cụ đo tập Test mới.**
  - Hỏi số tầng, chiều cao, chiều dài mà kho hỏi–đáp không có câu phù hợp: lấy câu trong mô tả `landmarks.json` có
    đúng con số + đơn vị (`68 tầng`, `cao 262,5m`, `dài khoảng 1,5 km`), nguồn `local_description`. Câu tìm kiếm ngữ
    nghĩa chỉ được nhận khi có đúng đơn vị (trước đây "cao bao nhiêu mét?" ở Bến Thành / Thảo Cầm Viên / Suối Tiên /
    Đầm Sen nhận diện tích "13.056 m²", "20 ha"); câu soạn sẵn trong kho vẫn ưu tiên trước mô tả. Probe 62 địa danh × 4
    câu: Bitexco 68 tầng / 262,5 m, Cầu Ba Son 113 m, Hồ Bán Nguyệt 1,5 km; 6 câu trả lời diện tích nay báo chưa có.
  - Đo lại: đầu-cuối đúng 0,710 → **0,724**, sai 0,121 → **0,107** (3 cặp "Tòa tháp cao mấy tầng?" của Landmark 81 trước
    trả "461,2 mét", nay "81 tầng"); tập giữ riêng 0,880 → 0,890; 212 câu 0,962, phát triển 0,881, ngoài kho 3/868,
    câu địa danh mới 168/168 + 21/24 không đổi (README trước ghi 22/24 cho bộ 24 câu — số đo hiện tại là 21/24).
    Thêm 3 kiểm thử (`MeasureQuestionTests`): 78/78 Python.
  - `scripts/evaluate_new_test.py`: đo nhận diện trên ảnh trong `vqa_dataset/data/new_test/<mã địa danh>/` và
    `new_test/_unknown/` bằng đúng mô hình + ngưỡng của web (không hiệu chỉnh), tự loại ảnh trùng dataset (dHash ≤ 4),
    ghi `artifacts/benchmark_new_test.json`; `new_test/` không vào git / ZIP. Ảnh: mục "V5.39 (03/11, tiếp)".
- ✅ **V5.39 (03/11, tiếp) — Tập Test mới từ ảnh web (không tự chụp được).**
  - `scripts/collect_new_test_web.py`, quy tắc cố định trước khi chạy mô hình: Flickr CC qua Openverse (tên tiếng
    Anh, rồi tên không dấu / tên gọi khác; tiêu đề hoặc tag chứa tên; mỗi tác giả 1 ảnh; cạnh ngắn ≥ 500 px; tối đa 3)
    và `--official` cho 14 trang chính thức (ảnh theo thứ tự trang, robots.txt; ảnh không có giấy phép mở nên chỉ đo
    trên máy). Loại ảnh trùng dataset dHash ≤ 4 (0 ảnh trùng lọt vào số đo).
  - Kiểm nhãn bằng mắt TRƯỚC khi chạy mô hình: 169 ảnh tải về, giữ 79, loại 81 (cận cảnh hiện vật / con vật / đồ ăn,
    người là đối tượng chính, công trình khác — "Crescent Lake" ra hồ ở Disney và Oregon, "Bảo tàng Lịch sử" ra bảo
    tàng Hà Nội, trang Chùa Xá Lợi có ảnh Chùa Trắng Thái Lan —, bìa sách, logo), 9 ảnh trang chính thức dư khi địa
    danh đã đủ 3. Lý do từng ảnh: `artifacts/new_test_sources.jsonl` (`label_check`, `removed_reason`).
  - Kết quả (79 ảnh, 33/62 địa danh): tự nhận đúng **0,633** [0,52–0,73], nhận sai **0,101** [0,05–0,19], từ chối
    0,266, top-5 0,949; tập Test cũ (đã dùng chọn phiên bản) là 0,745 / 0,028 / 0,227 / 0,972. Ảnh Flickr 45/67,
    trang chính thức 5/12. 3/8 lần nhận sai là ảnh có địa danh khác cùng khung (Nguyễn Huệ ↔ UBND, Cầu Ánh Sao ↔ Hồ
    Bán Nguyệt). Kết luận: tỉ lệ nhận sai thật cao hơn số trên tập cũ khoảng 3 lần; chưa sửa mô hình theo tập này.
  - Giới hạn: n nhỏ, 29 địa danh chưa có ảnh (chùa, hội quán, phố nhỏ ít ảnh CC), nhãn do người làm đồ án tự kiểm,
    chưa có ảnh `_unknown/` (tỉ lệ nhận nhầm ảnh lạ vẫn lấy từ tập unknown cũ 0,215).
- ✅ **V5.39 (05/11) — thử chấm điểm lại khi nhận diện: không dùng.** `scripts/compare_rerank.py` thử mở rộng truy
  vấn (QE, k = 1/3/5/10, α = 1/3), làm mượt cơ sở ảnh (DBA, k = 2/3/5) và kNN + điểm trung bình lớp (prototype,
  b = 0,25/0,5) trên đúng đặc trưng hiện tại; mỗi biến thể dò lại ngưỡng trên Validation (FPR ≤ 0,20). Quy tắc đặt
  trước: chỉ dùng nếu hơn bản hiện tại ≥ 0,02 trên Validation. Kết quả: không biến thể nào hơn (DBA k=2 hoà 0,744,
  các biến thể khác 0,589–0,738) → giữ nguyên. Vài biến thể cao hơn trên Test mới (prototype b=0,25: 0,658) nhưng
  không chọn theo tập Test. Số: `artifacts/rerank_comparison.json`.
- ✅ **V5.40 (11/11) — tách `ai_engine.py`, thu hẹp bắt lỗi, chặn đo thiếu tầng ngữ nghĩa.** `ai_engine.py` (1.348
  dòng) tách nguyên văn theo khoảng dòng thành `project_data.py` (đường dẫn, kiểu dữ liệu, địa danh, kho hỏi–đáp),
  `image_recognition.py` (nạp CLIP / DINOv2, đặc trưng, image index, bộ đệm) và `local_qa.py` (hỏi đáp trên kho);
  `ai_engine.py` còn OCR, GPS, tên địa danh trong câu hỏi và `analyze()`, đồng thời xuất lại các tên cũ nên script
  vẫn gọi `ai_engine.<tên>`. Kiểm thử phải patch ở module chứa hàm (ba file test đổi đích patch).
  `reload_thresholds()` sửa hai dict ngưỡng tại chỗ để nơi nào đã import cũng thấy ngưỡng mới. 23 chỗ
  `except Exception` thu về đúng loại lỗi (đọc JSON: `OSError, ValueError`; Wikipedia:
  `requests.RequestException, ValueError`…); 17 chỗ giữ nguyên có chủ đích (ranh giới yêu cầu web, lời gọi mô
  hình, EXIF hỏng).
  - Lỗi thật lộ ra khi làm: ngày 11/11 Smart App Control lại chặn `torch_python.dll`; `_get_rag` nuốt lỗi nên tầng
    tìm kiếm ngữ nghĩa lặng lẽ biến mất và script đánh giá vẫn ghi số (tập giữ riêng 0,64 thay vì 0,89). Giờ
    `_get_rag` in cảnh báo kèm lý do; `evaluate_qa_retrieval`, `evaluate_independent_qa`, `evaluate_end_to_end`
    dừng ngay qua `require_semantic_rag()`.
  - Kiểm chứng: tắt kiểm chứng chéo (mục dưới) thì mã sau khi tách cho đúng từng câu như kết quả đã lưu ngày 03/11
    (446/446 câu của ba bộ: nguồn trả lời, đúng/sai, câu khớp; ngoài kho 3/868). Chạy lại pipeline: mọi số nhận
    diện trùng V5.39 (0,745 / 0,215 / 0,950, cùng ngưỡng).
- ✅ **V5.40 (11–13/11) — kiểm chứng chéo cho hỏi đáp: bớt trả lời bịa khi kho không có dữ kiện.**
  - Chẩn đoán trên bộ độc lập (12/10): trong 42 câu sai, 24 câu từ tầng tìm kiếm ngữ nghĩa (tầng này đúng 11, sai
    24), 13 câu từ tầng luật theo ý định. Ví dụ "trong chợ có chỗ sạc xe đạp điện không" khớp vào "Chợ thường
    bán những mặt hàng gì?".
  - Đo bằng chính kho (`scripts/calibrate_qa_abstention.py`, leave-one-out): bỏ hẳn một cặp hỏi–đáp rồi hỏi các câu
    hỏi của nó (958 câu kho không còn đáp án) → trả lời bịa 70,6%, trong đó 79% từ tầng ngữ nghĩa; bỏ riêng một
    cách hỏi phụ rồi hỏi đúng câu đó (598 câu) → đúng 75,6%, sai 21,1%. Điểm cosine không tách được hai loại:
    câu bịa vẫn có cosine 0,75–0,90 với một câu hỏi lân cận của cùng địa danh, nên nâng ngưỡng cosine không giải
    quyết được; không vùng "cosine cao + cách biệt lớn" nào đủ tin để cho qua khi thiếu từ khoá (các đề xuất bị
    bác chỉ đúng khoảng 8%).
  - Luật mới trong `local_qa.py`: tầng ngữ nghĩa bị bác khi lạc đề (dòng kho nhắc < 20% từ khoá của câu hỏi và có
    ≥ 2 từ không được nhắc) hoặc không nổi trội (hơn dòng đứng nhì < 0,10 cosine và không cách hỏi nào có ≥ 50%
    từ khoá nằm trong câu hỏi); câu hỏi nhận diện được miễn; tầng khớp từ khoá cần cosine ≥ 0,65 (bỏ qua với câu
    gõ không dấu, vì mô hình câu cho cosine 0,07–0,5 giữa câu không dấu và khoá có dấu dù cùng nội dung).
  - Chọn ngưỡng: lưới 6.912 cấu hình, lấy độ phủ cao nhất dưới mỗi mức giới hạn bịa; script tính lại được chính
    xác quyết định của hệ thống từ bốn lượt chạy (tự kiểm: 0 câu lệch) và ước lượng chéo 5 phần theo địa danh.
    Quy tắc đặt trước là mức 0,20 (bịa 0,197 / phủ 0,664); sau khi so trên ba bộ phát triển chuyển sang mức 0,25
    (bịa 0,245 / phủ 0,681) vì giữ thêm 6 câu đúng trên tập giữ riêng và 17 câu trên tập paraphrase. Quyết định có
    nhìn ba bộ phát triển, không dựa vào bộ độc lập (hai mức gần như bằng nhau trên bộ đó).
  - Số V5.40 (pipeline 13/11, Python hệ thống bản CPU đúng `requirements-lock.txt`): giữ riêng 0,890 → 0,860, phát
    triển 0,881 → 0,851, paraphrase 0,962 → 0,910, ngoài kho 3/868 → 1/868, đầu-cuối đúng / sai / không trả lời
    0,724 / 0,107 / 0,168 → 0,701 / 0,093 / 0,206. Bộ độc lập (offline, cùng ngày): đúng / từ chối / sai 0,597 /
    0,156 / 0,247 → 0,586 / 0,237 / 0,177; 10 câu kho không có: bịa 6 → 2. Nhận diện trùng từng số với V5.39.
  - Còn lại: hai tầng luật (khớp từ khoá 0,077, theo ý định 0,038 trên câu thử) chưa có bước kiểm chứng; luật từ
    khoá không nhận ra từ đồng nghĩa nên từ chối oan một số câu diễn đạt lại; bộ độc lập đã dùng trong phát triển
    nên vẫn chỉ là số chẩn đoán. 88 kiểm thử Python (thêm `tests/test_qa_abstention.py`), 27 kiểm thử giao diện.
  - Công cụ: khi PyTorch bị chặn, bộ mã hoá câu MiniLM viết lại bằng numpy từ `model.safetensors` + `tokenizer.json`
    cho vector trùng sentence-transformers (lệch tối đa 2e-7 trên 1.287 khoá) — đủ để phân tích tầng hỏi đáp mà
    không cần PyTorch; chưa đưa vào repo.
- ✅ **V5.40 (11–13/11) — báo cáo đồ án theo số mới.** `docs/BAO_CAO_DO_AN_HCM_TourVQA.docx`: thêm mục 4.4.8 (tập
  Test mới, 11/11) và 4.4.9 (kiểm chứng chéo, 13/11); mô tả bước kiểm chứng chéo ở 3.9; thêm dòng ở bảng 4.1.3 và
  4.2, độ đo ở 4.3; số hỏi đáp và đầu–cuối ở 1.5, 4.4.6, 4.4.7, 4.5 và Chương 6 đổi sang V5.40. Các số trong báo
  cáo được đối chiếu tự động với `artifacts/pipeline_summary.json`, `qa_abstention_calibration.json` và
  `independent_qa_eval.json`. Sửa trực tiếp `word/document.xml`; đã mở bằng Word (31 trang) và xem ảnh các trang
  có thay đổi (12, 21, 23, 24).
- ✅ **V5.40 (18/11) — chấm bộ độc lập thứ hai.** `qa_test_independent_v2.json` (209 câu, 62 địa danh, phiên Claude
  riêng viết mù 13/11) khoá ngày 18/11 (`frozen_at`, SHA-256 `8007a692a41b0480…`), chấm một lần bằng
  `scripts/evaluate_independent_qa.py --set v2` (thêm tuỳ chọn `--set`, cột `subset`, SHA-256 trong kết quả; bộ gốc
  không chạy lại), offline (`ALLOW_EXTERNAL_LOOKUP=0`), Python hệ thống bản CPU. 156 câu trả lời được: đúng / từ chối
  / sai 0,628 / 0,263 / 0,109 (tự động: 0,635 / 0,263 / 0,103); 53 câu không có nguồn: từ chối đúng 46, bịa 7; sai
  mà tự tin 24/209. Theo nhóm định nghĩa trước: overlap_v1 64/14/11, near_v1 4/4/0, new_facts 30/23/6. Soát tay 23
  câu bị chấm sai (không đổi câu nào sang đúng) và các câu chấm đúng có từ khoá ngắn: j018 đổi sang sai. Lỗi chính:
  câu hỏi địa chỉ trả lời ở mức quận, định tuyến nhầm sang vị trí, câu hỏi tên cũ / tên gọi khác nhận "Đây là …".
  Chưa sửa hệ thống theo bộ này.
- ✅ **V5.45 chốt làm bản nộp (25/11).** Không thêm dữ liệu sau V5.45.
  - Đo lại trên V5.45 (offline, Python hệ thống bản CPU). Tập Test ảnh web trùng V5.44: 49/79 = 0,620, nhận sai 8/79,
    từ chối 22, đúng hoặc trong 5 gợi ý 67/79, top-5 73/79; 35/68 địa danh chưa có ảnh. Bộ độc lập thứ hai ghi ra tệp
    riêng `artifacts/independent_qa_v2_*_V545.*` (thêm `--tag` cho `evaluate_independent_qa.py`; kết quả V5.40 giữ
    nguyên): 156 câu trả lời được 0,712 / 0,224 / 0,064 (áp cùng soát tay j018), 53 câu không nguồn từ chối 47 / bịa 6,
    new_facts 34 / 21 / 4 — chỉ là chẩn đoán, lạc quan (V5.41 thiết kế sau khi xem lỗi bộ này; kho V5.43–V5.45 thêm
    dữ kiện từ cùng nguồn Wikipedia, ví dụ "chùa Gò" của chùa Phụng Sơn). Leave-one-out trên kho 829 cặp với ngưỡng
    đang dùng: bịa 0,259, phủ 0,674 (không kiểm chứng 0,736 / 0,758); lưới chọn ra bộ ngưỡng khác nhưng không đổi để
    giữ bản chốt.
  - Báo cáo `docs/BAO_CAO_DO_AN_HCM_TourVQA.docx` theo V5.45 (bản cũ:
    `artifacts/archive/before_v545/BAO_CAO_DO_AN_HCM_TourVQA_V5.40.docx`): bìa và bìa lót theo mẫu báo cáo giữa kỳ,
    mục lục, số trang (bìa không đánh số), khổ A4, Times New Roman 13; bỏ dòng "Oct 15, 2026 · @Vit"; số liệu chương 1,
    2.1.8, 3.5–3.6, 4.1–4.2, 4.4.4, 4.4.6–4.4.9, 4.5, 5.2, 5.4 và 6 theo V5.45; thêm mục 4.4.10 (bộ độc lập thứ hai:
    V5.39 tắt kiểm chứng / V5.40 lần đầu / V5.45 chẩn đoán). PDF `docs/BAO_CAO_DO_AN_HCM_TourVQA.pdf` (46 trang) xuất bằng
    Word. Chưa có: logo trường (giữ ô "[ Chèn logo … ]" như mẫu), lời cảm ơn.
  - Xoá 17 docstring + 34 comment thêm ở V5.40 (`local_qa.py`, `fast_qa_engine.py`, `ai_engine.py`,
    `image_recognition.py`, `project_data.py`, `calibrate_qa_abstention.py`, `tests/test_qa_abstention.py`); 93 kiểm
    thử đạt, pyright 0 lỗi (viết lại `Traces(*passes, …)` cho đúng kiểu). ZIP nộp và GitHub chưa cập nhật.
- ✅ **Sau khi chốt V5.45 (25/11, theo yêu cầu "tăng độ chính xác" và "thêm bộ dữ liệu tiếng Anh").** Hệ thống và số
  liệu giữ nguyên V5.45.
  - Thử fine-tune lại DINOv2-small trên cả 68 địa danh (`finetune_dino.py --baseline artifacts/dinov2_ft --max-fpr 0.20`,
    cấu hình V5.19 không đổi; 1.295 ảnh Reference + 241 ảnh nền; CPU 32,7 phút). Quy tắc đặt trước trong script: đổi
    khi nhận đúng Validation (FPR ≤ 0,20) hơn mốc ≥ 0,02. Validation: 0,708 → 0,730 (+0,022, tức 4/185 ảnh), FPR
    0,194 → 0,182, AUROC điểm/độ chênh 0,817/0,810 → 0,848/0,838 → đạt. Dựng lại index và hiệu chỉnh lại trên
    Validation (w = 0; T = 0,6357; M = 0,0257; B = −0,0334; nhận đúng 0,751, FPR 0,194), đo Test một lần: tự nhận đúng
    0,753 → 0,741, ảnh lạ bị nhận nhầm 0,140 → 0,237, nhận sai địa danh 0,032 → 0,044, đúng hoặc trong 5 gợi ý 0,943
    → 0,924 (AUROC điểm 0,817 → 0,850). **Không dùng**: khôi phục index, ngưỡng và cache V5.45 từ
    `artifacts/archive/before_v546/` (đo lại Test trùng từng số). Quyết định này có nhìn Test; tập Test ảnh web không
    chạy với mô hình thử. Mô hình và báo cáo: `artifacts/archive/dinov2_ft_v2_khong_dung/`,
    `artifacts/archive/dino_finetune_v546_68diadanh.json`.
  - Thử kiểm chứng hình học (người dùng đặt mục tiêu tự nhận đúng 80–82%): SIFT 1.000 điểm ở cạnh 768, RootSIFT,
    tỉ lệ Lowe 0,8, homography USAC_MAGSAC 8 px; với 5 lớp đầu, đếm inlier với 3 ảnh mẫu Reference gần nhất của mỗi lớp;
    luật nhận thêm / đổi lớp / bác theo số inlier, lưới chọn trên Validation (FPR ≤ 0,20). Quy tắc đặt trước: Validation
    tăng ≥ 0,03, rồi Test không giảm và FPR Test không tăng quá 0,02. Mốc Validation tái lập đúng 0,724 / 0,188; không
    bộ tham số nào hơn mốc (tăng 0,000), inlier của lớp đúng trung vị 7, của ảnh lạ cũng trung vị 7 (ảnh Commons cùng
    địa danh khác góc chụp quá xa), thêm 0,67 giây/ảnh → dừng ở Validation, không đo Test. OpenCV chỉ cài vào thư mục
    tạm, không thêm vào requirements.
  - Thêm ảnh Reference (người dùng chọn hướng "thêm dữ liệu"). Quy tắc ghi TRƯỚC khi tải ảnh:
    - (C1) Chỉ Reference tăng; Validation/Test giữ nguyên (`split_dataset.py --keep-existing`, so manifest).
    - (C2) Chọn địa danh theo Validation, không theo Test: 15 địa danh nhiều ảnh Validation chưa tự nhận đúng nhất
      (bằng nhau thì ít ảnh Reference hơn) — chùa Phụng Sơn 6/7, Tao Đàn 4/4, Lê Thị Riêng 4/4, Ôn Lăng 3/3, Nghĩa An
      2/2, Lê Quý Đôn 2/2, Việt Nam Quốc Tự 2/3, Rex 2/4, Chứng tích 2/3, Giác Lâm 2/3, Phụ nữ Nam Bộ, Caravelle, Áo
      dài, Hải Thượng Lãn Ông, Hồ Con Rùa. Nguồn chỉ Wikimedia Commons (không dùng Flickr vì tập Test ảnh web lấy từ
      Flickr); Phụ nữ Nam Bộ và Áo dài không có danh mục, Nghĩa An / Lê Quý Đôn / Hải Thượng Lãn Ông đã hết ảnh. Thêm
      danh mục con "Interior of Chùa Phụng Sơn"; không dùng "Hùng Kings Temple (Tao Dan Park)" và "Château d'eau de
      Saigon" (công trình khác với địa danh). Mục tiêu 60 ảnh sạch mỗi địa danh.
    - (C3) `collect --skip-validation-creators`; xem từng lưới, loại như V5.43; bỏ ảnh cùng tác giả với ảnh tập Test
      ảnh web của cùng địa danh; `audit_duplicates` 0 trùng; dHash ≤ 4 với tập Test ảnh web: 0 ảnh (kiểm bằng script
      riêng, không chạy mô hình trên tập này).
    - (C4) Validation (hiệu chỉnh lại, FPR ≤ 0,20): tự nhận đúng ≥ 138/185 (mốc 134); không đạt thì không dùng, không
      bỏ bớt từng địa danh để đo lại.
    - (C5) Test một lần: tự nhận đúng ≥ 119/158 và ảnh lạ bị nhận nhầm ≤ 14/93; không đạt thì khôi phục V5.45.
    - (C6) Đạt thì mới đo tập Test ảnh web (lần thứ ba trên tập này) và đầu–cuối; VERSION → V5.46.
    - Kết quả: `collect --target 60 --skip-validation-creators` chỉ tải được 97 ảnh cho 4 địa danh (quy tắc khác tác giả
      loại 250 ảnh Giác Lâm, 59 Việt Nam Quốc Tự, 17 nội thất Phụng Sơn…); 0 ảnh trùng hoặc cùng tác giả với tập Test
      ảnh web. Xem 6 lưới, loại 42 (Chứng tích 29/37: cận hiện vật — vũ khí cũng trưng bày ở Bảo tàng Chiến dịch, bảng
      chữ, đông người, ảnh hỏng, 1 ảnh Dinh Độc Lập; Tao Đàn 7: cổng Đền Hùng, ảnh chỉ có tán cây; Lê Thị Riêng 6),
      nhận 51 ảnh vào Reference (Chứng tích 8, Tao Đàn 26, Lê Thị Riêng 14, Giác Lâm 3); Validation/Test giữ nguyên;
      `audit_duplicates` 0. Index 1.772 vectơ, hiệu chỉnh lại: Validation 133/185 = 0,719, FPR 0,194 (mốc 134/185)
      → C4 không đạt, không đo Test. Ảnh chuyển sang `vqa_dataset/data/_quarantine/v546_khong_dung/`; metadata,
      index, ngưỡng, cache khôi phục từ `artifacts/archive/before_v546/` (index báo "còn mới", 1.638 ảnh, báo cáo trùng
      lặp giống hệt V5.45). Kết luận: với ảnh Commons và quy tắc chống rò rỉ hiện có, nhận diện dừng quanh 0,72–0,75;
      muốn tăng cần ảnh tự chụp tại các địa danh hay lẫn (tác giả mới, gần ảnh người dùng thật).
  - Thử lấy ảnh Reference từ trang chính thức của địa danh trong danh sách C2 (người dùng yêu cầu), bỏ 7 trang đã
    dùng cho tập Test ảnh web. Chùa Phụng Sơn, Việt Nam Quốc Tự, hai hội quán, hai công viên, Hồ Con Rùa không có
    trang riêng; Bảo tàng Áo dài không truy cập được; trang Bảo tàng Chứng tích chỉ hiển thị bằng JavaScript (không
    dò API); robots.txt của chùa Giác Lâm chặn mục ảnh. Tải về thư mục tạm (robots.txt được tôn trọng, cạnh ngắn
    ≥ 400 px, dHash > 4 với toàn bộ dữ liệu, tập Test ảnh web và ảnh cách ly): Rex 9, Lê Quý Đôn 25, Phụ nữ Nam Bộ 54.
    Sau khi xem, chỉ 4 ảnh đạt (Phụ nữ Nam Bộ 2 ảnh mặt tiền, sân thượng Rex 1, tượng Lê Quý Đôn 1); phần còn lại là
    phòng, món ăn, poster, sự kiện đông người, hiện vật cận cảnh, ảnh dựng 3D, ảnh bảo tàng khác. Ba địa danh này chỉ
    có 7 ảnh Validation nên 4 ảnh không thể đạt C4 (+4) → không đưa vào dữ liệu, không chạy lại.
  - Thử ảnh Reference từ bài báo / trang du lịch (người dùng chọn). Quy tắc ghi TRƯỚC khi tải ảnh (đây là lần thứ ba
    hôm nay Validation được dùng để quyết định; Test chỉ đo nếu qua Validation):
    - (D1) Chỉ Reference tăng; Validation/Test giữ nguyên (`split_dataset.py --keep-existing`, so manifest).
    - (D2) Cùng 15 địa danh của C2. Với mỗi địa danh, tìm web "<tên địa danh> TP.HCM", lấy tối đa 4 bài đầu tiên
      theo thứ tự kết quả, bỏ: Wikipedia/Commons, Flickr, mạng xã hội, trang đặt phòng/đánh giá (ảnh người dùng
      tải lên), 7 trang chính thức đã dùng cho tập Test ảnh web, và tên miền đã có ảnh Validation/Test của chính
      địa danh đó (vnexpress.net với Bảo tàng Áo dài). Lấy ảnh trong trang như `collect_new_test_web.py`, tôn trọng
      robots.txt, cạnh ngắn ≥ 400 px, tỉ lệ ≤ 2,2, tối đa 60 ứng viên mỗi địa danh.
    - (D3) Chống rò rỉ: loại nếu dHash ≤ 4 với bất kỳ ảnh nào trong dữ liệu, tập Test ảnh web, ảnh cách ly; loại nếu
      cosin đặc trưng nhận diện (CLIP + DINOv2, `retrieval_embedding`) > 0,92 (= `CROSSFIT_DUP`) với bất kỳ ảnh
      Validation, Test, Test ảnh web, ảnh lạ hay Reference nào; 0,85–0,92 thì đặt cạnh ảnh gần nhất và loại nếu là
      cùng một tấm ảnh.
    - (D4) Xem từng lưới, loại như C3 (không phải địa danh, cận hiện vật / bảng chữ, đông người, ảnh dựng, poster).
    - (D5) = C4: Validation ≥ 138/185 (FPR ≤ 0,20 sau khi hiệu chỉnh lại); không đạt thì không dùng, không bỏ bớt
      từng địa danh để đo lại.
    - (D6) = C5: Test một lần ≥ 119/158 và ảnh lạ bị nhận nhầm ≤ 14/93; không đạt thì khôi phục V5.45.
    - (D7) = C6. Ảnh nhận vào ghi giấy phép research-only (ảnh báo / trang du lịch, không phân phối lại), thêm vào
      `research_only_excluded.json`, không có trong ZIP và GitHub.
    - Kết quả: 51 bài dùng được (khi kiểm, tên địa danh xuất hiện ≥ 2 lần trong bài; chỉ lấy ảnh trong thân bài, bỏ
      mục "bài liên quan"), 260 ảnh ứng viên; dHash loại 101 ảnh trùng (nhiều trang đăng lại ảnh Commons đã có trong
      dữ liệu); D3 loại 3 ảnh (cosin > 0,92 với ảnh Reference Áo dài), 11 cặp 0,85–0,92 đều là ảnh khác cùng góc chụp.
      Xem lưới (có hàng ảnh Reference để so): giữ 61/257. Loại: ảnh địa danh khác chèn trong bài (Nhà thờ Đức Bà,
      Dinh Độc Lập, Bưu điện, chợ Bến Thành… trong bài Tao Đàn / Việt Nam Quốc Tự), quảng cáo, bản đồ, phòng / nhà
      hàng khách sạn, sự kiện đông người, cận hiện vật, ảnh ghép hoặc có khung đồ hoạ, giàn giáo khi cải tạo Hồ Con
      Rùa, cảnh công viên chung chung (chỉ lối đi, cây — blog hay dùng ảnh minh hoạ không rõ nơi chụp), ảnh không
      chắc đúng địa danh (Giác Lâm giữ 0). Giữ: Việt Nam Quốc Tự 13, Hồ Con Rùa 12, Áo dài 7, Lê Thị Riêng 6, Ôn Lăng
      4, Nghĩa An 4, Phố Đông y 4, Rex 3, Tao Đàn 2, Caravelle 2, Phụng Sơn 1, Lê Quý Đôn 1, Phụ nữ Nam Bộ 1, Chứng
      tích 1. `split_dataset --keep-existing`: Validation/Test giữ nguyên, Reference 1.295 → 1.356; `audit_duplicates`
      0 nhóm rò rỉ. Index 1.782 vectơ; hiệu chỉnh `--max-fpr 0.2` (lần chạy đầu quên tham số này, ra điểm cân bằng
      0,654 / FPR 0,053 — không dùng): Validation 135/185 = 0,730, FPR 0,194, AUROC điểm 0,837 (V5.45: 134/185,
      0,817) → D5 không đạt (cần ≥ 138), không đo Test. 61 ảnh chuyển sang
      `vqa_dataset/data/_quarantine/v546_bao_khong_dung/`; index, ngưỡng, cache Validation, `duplicate_audit.json`,
      `split_manifest.json`, `image_sources.jsonl` khôi phục từ `artifacts/archive/before_v546/` (index báo còn mới,
      1.638 ảnh, 96 kiểm thử đạt).
  - Tăng bộ dữ liệu lên 1.800–2.000 ảnh (người dùng yêu cầu; mục tiêu là kích thước, không phải độ chính xác).
    Quy tắc ghi TRƯỚC khi tải:
    - (E1) Chỉ Reference tăng; Validation/Test giữ nguyên (`split_dataset.py --keep-existing`, so manifest).
    - (E2) Nguồn chỉ Wikimedia Commons (giấy phép mở, được phân phối trong ZIP): `collect --target 45 --overfetch 1.2
      --skip-validation-creators` cho cả 68 địa danh (địa danh lớn đang 40 ảnh chỉ thêm tối đa 5; địa danh nhỏ lấp
      đến hết ứng viên); cộng 55 ảnh đã duyệt đạt còn trong `_staging` và 51 ảnh Commons đã duyệt của lần thử trước
      (`_quarantine/v546_khong_dung/`, trả lại `_staging`). Không dùng ảnh bài báo (research-only).
    - (E3) Chống rò rỉ: như C3 (khác tác giả ảnh Validation/Test; xem từng lưới) + D3 (cosin đặc trưng > 0,92 với
      ảnh Validation, Test, Test ảnh web, ảnh lạ thì loại) + bỏ ảnh cùng tác giả hoặc dHash ≤ 4 với tập Test ảnh web;
      `audit_duplicates` 0 nhóm rò rỉ.
    - (E4) Không kém đi trên Validation (`--max-fpr 0.2`): tự nhận đúng ≥ 132/185 (mốc 134 − 2) và FPR ≤ 0,20.
    - (E5) Test một lần: tự nhận đúng ≥ 116/158 (mốc 119 − 3) và ảnh lạ bị nhận nhầm ≤ 15/93 (mốc 13 + 2); không
      đạt thì khôi phục V5.45 và hỏi người dùng (đánh đổi kích thước / độ chính xác).
    - (E6) Đạt thì đo lại tập Test ảnh web (lần thứ ba) và đầu–cuối, VERSION → V5.46, cập nhật README / báo cáo.
    - Sửa E2 (sau lượt tải đầu, TRƯỚC mọi lần đo): `--target 45` chỉ tải được 103 ảnh mới (đa số địa danh nhỏ hết
      ứng viên hoặc chỉ còn ảnh cùng tác giả với ảnh Validation/Test) → không đủ 1.800. Chạy thêm lượt `--target 55`
      cùng tham số; promote `--target 55`.
    - Thu thập: lượt 45 tải 103 ảnh, giữ 56; lượt 55 tải 202 ảnh, giữ 107 (Commons giới hạn tốc độ 429, lần chạy
      đầu của lượt 55 dừng ở bước liệt kê, chạy lại hôm sau). Loại khi xem: cận thú / hoa (Thảo Cầm Viên), cận bàn
      thờ, lư hương, phù điêu (Đền Trần Hưng Đạo), xe tăng / vũ khí (Chứng tích, Bảo tàng TP.HCM — trùng Bảo tàng
      Chiến dịch), xe hoa lễ hội và trò chơi (Đầm Sen), bảng chữ, đám đông, ảnh có địa danh khác chiếm phần lớn
      (Nhà hát + Caravelle, Majestic + Bitexco), ảnh xoay sai chiều. E3 loại 2 ảnh Nhà thờ (cosin 0,950 với một ảnh
      Validation; 0,920 với một ảnh Test ảnh web); không ảnh nào trùng tác giả / dHash với tập Test ảnh web. Promote
      nhận 259 ảnh, trong đó 14 ảnh thuộc 4 lớp NỀN (cầu Calmette, cầu Chà Và, cầu Khánh Hội, Thánh đường Sài Gòn —
      có danh mục trong `commons_categories.json` để lấy ảnh nền) bị đưa nhầm vào `images/`, và 1 ảnh Bitexco trùng
      một ảnh nền cầu Khánh Hội → trả 15 ảnh về `_staging` (ảnh Bitexco ghi vào `staging_reject.json`), xoá 15 dòng
      nguồn. Kết quả: 1.882 ảnh (Reference 1.295 → 1.539; Validation 185, Test 158 giữ nguyên), `audit_duplicates`
      0 nhóm rò rỉ, 0 nhóm trùng giữa các bộ.
    - Đo: index 1.965 vectơ; `calibrate --max-fpr 0.2`: w 0,5, T 0,6065, M 0,0573, B −0,0111; Validation 134/185 =
      0,724, FPR 31/170 = 0,182 (mốc 134 / 0,188) → E4 đạt. Test một lần (`evaluate_landmark_50.py`): tự nhận đúng
      119/158 = 0,753 [0,68–0,81], ảnh lạ bị nhận nhầm 15/93 = 0,161 (mốc 13/93), nhận sai 0,038, từ chối oan 0,209,
      đúng hoặc trong 5 gợi ý 0,943, top-5 0,981, AUROC 0,822 → E5 đạt (ảnh lạ ở đúng mức biên). E6: tập Test ảnh web
      (lần đo thứ ba) 0,620 → 0,633 (50/79), nhận sai 0,101 → 0,063, từ chối 0,278 → 0,304; đầu-cuối (`--tag
      current`) đúng 0,720 → 0,729, sai 0,089 → 0,093, không trả lời 0,192 → 0,178, ảnh lạ bị trả lời 0,111 → 0,129;
      `evaluate_question_mention`: nêu đúng tên 0,975 → 0,981, ảnh lạ + tên ngẫu nhiên 0,215 → 0,237. Bộ (ảnh, câu
      hỏi, đáp án) song ngữ không đổi (`build_image_qa_dataset --check`), 96 kiểm thử đạt. **VERSION → V5.46**;
      README cập nhật. Chưa làm: báo cáo docx/pdf, ZIP nộp khoa, GitHub, khởi động lại web (index đã đổi), Azure.
- ✅ **V5.47 — hỏi đáp bằng tiếng Anh (26/11, người dùng hỏi vì sao dữ liệu tiếng Anh chưa dùng được trên web).**
  Bộ tiếng Anh 25/11 chỉ là tệp dữ liệu; web từ chối mọi câu tiếng Anh (luật ý định viết cho tiếng Việt, kiểm chứng
  chéo V5.40 đòi từ khoá tiếng Việt, đáp án tiếng Việt). Quy tắc ghi TRƯỚC khi viết mã và hiệu chỉnh:
  - (F1) Nhánh tiếng Việt không đổi: 0 câu trong mọi bộ đánh giá tiếng Việt (kể cả câu không dấu) bị nhận là tiếng
    Anh; hỏi đáp giữ riêng / phát triển / 212 câu / ngoài kho và đầu-cuối trùng từng số với V5.46.
  - (F2) Kho tiếng Anh đủ 829 cặp: dịch nốt 460 cặp (AI — Claude), mọi số trong đáp án tiếng Việt phải có trong bản
    tiếng Anh (`build_image_qa_dataset --check`).
  - (F3) Bộ đánh giá tiếng Anh = bản dịch các bộ tiếng Việt đã có, dịch TRƯỚC khi hiệu chỉnh và không sửa sau đó:
    phát triển `qa_dev_v521` (134 câu) và ngoài kho `qa_calib_out_of_kb_v516` (26) để hiệu chỉnh; giữ riêng
    `qa_eval_heldout_v516` (100) và ngoài kho `qa_eval_out_of_kb` (14) chỉ đo một lần sau khi chốt ngưỡng.
  - (F4) Ngưỡng tiếng Anh (điểm tối thiểu, độ hỗ trợ từ khoá, margin, khớp câu khoá) chọn theo đúng luật V5.40:
    độ phủ câu diễn đạt lại (bộ phát triển) cao nhất với tỉ lệ trả lời bịa ≤ 0,25 trên các câu không có đáp án
    (leave-one-out trên kho tiếng Anh + 26 câu ngoài kho).
  - (F5) Giao diện giữ tiếng Việt; chỉ câu trả lời (và thông báo không trả lời được) bằng tiếng Anh khi câu hỏi tiếng
    Anh. Câu hỏi về giá vé / giờ mở cửa / nội dung nhìn thấy trả lời "chưa có nguồn" như nhánh tiếng Việt.
  - (F6) Báo cáo: bản dịch và bộ đánh giá tiếng Anh do AI dịch, chưa có người soát; số tiếng Anh là số tham khảo.
  - Bộ đánh giá tiếng Anh đã dịch và khoá trước khi viết mã (SHA-256 16 ký tự đầu): `qa_dev_en.json` 83ccb4df8750c58b
    (134), `qa_eval_heldout_en.json` 2f20e4615c77c200 (100), `qa_out_of_kb_en.json` 43160af7d9542ac5 (calib 26, eval
    14).
  - Kho: dịch nốt 460 cặp (0 cặp thiếu số) → `qa_translations_en.json` đủ 829/829; dịch thêm 598 câu hỏi thay thế
    (`qa_alt_questions.json`) vào trường `alt_questions`. `build_image_qa_dataset --check` không đổi (966 / 510).
  - Mã `hcm_tourvqa/english_qa.py`: nhận câu tiếng Anh (không có dấu tiếng Việt; bắt đầu bằng từ để hỏi tiếng Anh
    hoặc có ≥ 2 từ chức năng tiếng Anh; "do/can" chỉ tính khi từ sau là chủ ngữ tiếng Anh) — 0/2.281 câu tiếng Việt
    (kể cả không dấu) bị nhận nhầm, 989/989 câu tiếng Anh nhận đúng. Luồng: hỏi tên → câu nhận diện đã dịch; giá vé /
    giờ mở cửa / tiện ích → "chưa có nguồn" trừ khi kho khớp ≥ 0,70 (= `RAG_STRICT_MIN`); hỏi chi tiết trong ảnh →
    chưa hỗ trợ; còn lại → tìm trong kho tiếng Anh của địa danh đã nhận ra, rồi qua cổng kiểm chứng cùng cấu trúc V5.40
    (điểm, độ hỗ trợ từ khoá, margin, khớp câu khoá). Từ khoá luồng thực tế lấy từ câu mẫu thực tế tiếng Việt
    (`PRACTICAL_ANCHOR_QUESTIONS`) và 26 câu ngoài kho dùng hiệu chỉnh; bản nháp đầu có vài từ lấy từ 14 câu ngoài kho
    giữ riêng (đã đọc khi dịch) — đã bỏ trước khi hiệu chỉnh, nhưng số "ngoài kho giữ riêng" vẫn chỉ nên xem là tham khảo.
  - Phát triển trên bộ phát triển (không đụng bộ giữ riêng): chỉ dùng embedding, ứng viên đầu đúng 0,485 (so sánh:
    câu tiếng Việt chỉ dùng embedding 0,313 — nhánh tiếng Việt mạnh nhờ khớp từ khoá và luật ý định); cộng điểm từ
    khoá (Jaccard câu hỏi × 1,0 + độ phủ câu hỏi+đáp án × 0,25, chọn trên bộ phát triển) → 0,649; thêm câu thay thế làm
    khoá → tắt cổng đúng 0,799. Hiệu chỉnh F4 (`scripts/calibrate_english_qa.py`, 4.860 bộ ngưỡng): điểm ≥ 0,9, hỗ trợ
    0,25 / thiếu ≥ 1, margin 0,2, khớp khoá 0,75 → bộ phát triển đúng 0,716 / sai 0,067 / từ chối 0,216; trả lời bịa
    leave-one-out 0,250 (≤ 0,25), ngoài kho 0,002. Đặt làm mặc định trong mã (`artifacts/english_qa_calibration.json`).
  - Đo một lần trên bộ giữ riêng (`scripts/evaluate_english_qa.py` → `artifacts/benchmark_qa_english.json`): 100 câu
    giữ riêng (biết địa danh) đúng 0,76 / sai 0,08 / không trả lời 0,16; 14 câu ngoài kho × 68 địa danh bị trả lời
    bằng kho 0,003; đầu-cuối 214 cặp ảnh Test đúng 0,617 / sai 0,079 / không trả lời 0,304 (nhận đúng địa danh 0,813);
    ảnh lạ × 3 câu chung tiếng Anh bị trả lời 0,158; câu nguyên văn trong kho 0,989. F1: hỏi đáp giữ riêng / phát
    triển / 212 câu và đầu-cuối tiếng Việt chạy lại trùng từng số với V5.46. Sau khi đo, kiểm thử mới phát hiện câu
    ngoài kho giữ riêng "Will I be told off for wearing shorts?" không được nhận là tiếng Anh (bắt đầu bằng trợ động
    từ) → thêm will/would/should/could/shall/has/have/had vào nhóm từ mở đầu; số đo không đổi vì script đánh giá gọi
    thẳng nhánh tiếng Anh. `tests/test_english_qa.py` (8 kiểm thử: nhận ngôn ngữ hai chiều, kho đủ và đủ số, câu thay
    thế song song, bộ đánh giá giữ mã và đáp án chuẩn, luồng, cổng, ngưỡng trong mã = tệp hiệu chỉnh); 104 kiểm thử đạt,
    pyright 0 lỗi. Thử `analyze` với ảnh Test: câu tiếng Anh về Nhà hát / chợ Bến Thành / Nhà thờ trả lời đúng bằng
    tiếng Anh, câu tiếng Việt không đổi. **VERSION → V5.47**; README cập nhật. Chưa làm: báo cáo, ZIP, GitHub.
  - Thêm bộ (ảnh, câu hỏi, đáp án) — `scripts/build_image_qa_dataset.py`: `vqa_image_qa_vi.json` 966 mục (339 ảnh
    Validation/Test, 3 ảnh Reference cho Cầu Ánh Sao và Nhà thờ Thủ Đức; 64 địa danh — 4 nơi chỉ có ảnh
    research-only): 838 câu tri thức lấy nguyên văn từ kho, xoay vòng theo ảnh, ưu tiên câu không nêu tên địa danh, và
    128 câu về nội dung nhìn thấy (`visual_questions.json`, Claude soạn khi xem 64 ảnh, mỗi địa danh 2 câu).
    `vqa_image_qa_en.json` 510 mục song song (382 câu tri thức đủ ba nhóm + 128 câu nhìn thấy); bản dịch 369 cặp
    (`qa_translations_en.json`) do AI (Claude) làm, kiểm tự động mọi con số trong đáp án tiếng Việt có trong bản tiếng
    Anh (đổi tên tháng tiếng Anh ra số). Câu nhìn thấy và bản dịch chưa được người soát. Đây là bộ dữ liệu, không phải
    tập đánh giá độc lập: câu tri thức có sẵn trong kho. Thêm 3 kiểm thử (`ImageQADatasetTests`).
- ✅ **V5.48 — sửa theo nhận xét (27/11).** Nhận xét đã kiểm lại, đúng cả ba ý: (1) 67/158 ảnh Test cùng tác giả (tên đã chuẩn
  hoá) với ảnh Reference của cùng địa danh, 7 địa danh không có ảnh Test, số ảnh mỗi nơi 2–55 (vd 7 ảnh Nhà thờ Đức
  Bà của Diego Delso nằm ở cả Reference, Validation và Test); (2) ảnh Test `nhathochatam/0009_wikimedi_cffe5da764.jpg`
  là Nhà thờ Huyện Sỹ — tiêu đề Commons "Nha Tho Cha Tam, Ton That Tung, q1" nhưng số 1 Tôn Thất Tùng, Quận 1 là địa
  chỉ Nhà thờ Huyện Sỹ (Cha Tam ở Chợ Lớn), ảnh là nhà thờ đá xám một tháp nhọn; ảnh vào dữ liệu qua tìm kiếm Commons;
  (3) câu hỏi nhìn ảnh 128/966, 42 câu Có/Không thì 41 câu đáp "Có". Quy tắc sửa (ghi trước khi làm):
  - (G1) Rà nhãn toàn bộ 343 ảnh Validation + Test: so tiêu đề / mô tả nguồn với tên và địa chỉ các địa danh, và xem
    từng ảnh cạnh ảnh Reference. Chỉ đổi nhãn khi bằng chứng rõ (địa chỉ / tên / hình); không chắc thì đưa ra khỏi
    tập (cách ly), không đoán. Sửa ảnh Test không đổi index; sửa ảnh Validation thì dựng lại index, hiệu chỉnh lại.
    Sau khi sửa đo lại Test và đầu-cuối, báo cả số cũ và mới.
  - (G2) Giữ nguyên cách chia tập (để so được với các phiên bản trước) nhưng thêm phép đo Test "không cùng tác giả":
    với mỗi ảnh Test, bỏ khỏi index mọi ảnh Reference / Validation cùng tác giả (mọi địa danh) rồi mới quyết định —
    ngưỡng giữ nguyên; báo thêm tập con ảnh Test có tác giả không xuất hiện trong index. Ghi rõ 7 địa danh không có
    ảnh Test và phân bố số ảnh.
  - (G3) Câu hỏi nhìn ảnh: thêm mỗi ảnh một câu Có/Không (64 câu) sao cho tổng số câu Có/Không cân bằng (≈ một nửa
    "Không"); đáp án xác định khi xem ảnh. Bản tiếng Anh song song. Bộ (ảnh, câu hỏi, đáp án) dựng lại.
  - Việc người soát lại câu nhìn ảnh và bản dịch: chỉ người làm đồ án làm được — ghi rõ trong README và báo cáo.
  - Kết quả G1: rà 343 ảnh Validation/Test (tiêu đề / mô tả so với tên + địa chỉ, xem từng ảnh) và quét chữ trên cả
    1.882 ảnh. Đổi nhãn 1 ảnh Test (Cha Tam → Huyện Sỹ, vẫn ở Test: `nhathohuyensi/0022_wikimedi_cffe5da764.jpg`; xem
    ảnh gốc: thân màu kem, tháp có mảng đá xám, mái ngói đỏ, chụp từ phía hậu cung). Cách ly 7 ảnh (`_quarantine/`,
    `quarantine_log.json`): 1 ảnh Test hỏng (Tân Định, 1/3 ảnh là khối xám, bản trên Commons cũng hỏng); 2 ảnh
    Validation (Caravelle: Sheraton chiếm phần lớn ảnh; Nhà hát: trùng một ảnh Validation khác cùng tác giả); 4 ảnh
    Reference (ảnh "Nhà hát" mà toà Caravelle chiếm phần lớn; ảnh Thiên Hậu có tiêu đề Nhị Phủ; 2 ảnh nội thất Ôn Lăng có
    tiêu đề Thiên Hậu). Còn 1.875 ảnh (Reference 1.535 / Validation 183 / Test 157); `label_review.json` 56 → 62 mục.
  - Từ 27/11 Smart App Control chặn `scipy/special/_specfun` của Python hệ thống (transformers nạp scipy khi nạp CLIP)
    nên không trích được đặc trưng mới; không vượt SAC. Đặc trưng nhận diện đã lưu là tích vô hướng ảnh × từng vectơ
    index, nên index mới = index 26/11 bỏ 6 vectơ của ảnh cách ly (các vectơ khác giữ nguyên), bộ đệm `features_*.npz`
    bỏ đúng các cột / dòng đó, ảnh đổi nhãn giữ đặc trưng, chỉ đổi nhãn — kết quả như trích lại. Ghi trong
    `image_index_info.json` (`derived_from`). Bản cũ: `artifacts/archive/before_v548/`.
  - Hiệu chỉnh lại (`--max-fpr 0.2`): T 0,6065 → 0,6061, M 0,0573 → 0,0574; Validation nhận đúng 0,724 → 0,727, FPR
    0,182 không đổi. Test: tự nhận đúng 0,753 (158 ảnh) → 0,758 (157 ảnh), nhận sai lớp 0,038 → 0,032, top-5 0,981,
    FPR ảnh lạ 0,161 không đổi, AUROC 0,822 → 0,821.
  - Kết quả G2 (`evaluate_landmark_50.py`, mục `creator_disjoint` / `test_coverage` trong `benchmark_landmark_50.json`):
    140/157 ảnh Test cùng tác giả với ít nhất một ảnh trong index, 74 ảnh cùng tác giả + cùng địa danh (tên không phải
    chữ Latin so nguyên chuỗi, nên nhiều hơn con số 67 của nhận xét). Giữ ngưỡng, bỏ khỏi index mọi ảnh cùng tác giả khi
    chấm từng ảnh: tự nhận đúng 0,694 [0,62–0,76], nhận sai lớp 0,045, top-5 0,962; chỉ bỏ ảnh cùng tác giả + cùng địa
    danh: 0,675 [0,60–0,74]; 17 ảnh có tác giả không xuất hiện trong index: 0,529 [0,31–0,74]. → 0,758 cao hơn thực tế
    khoảng 6–8 điểm do trùng tác giả; số nên báo kèm là 0,69. Phủ Test: 61/68 địa danh có ảnh Test (1–9 ảnh, trung vị
    2; tổng ảnh mỗi nơi 2–55). 7 nơi không có Test: causanhsao (2 ảnh), nhathothuduc (5), congvienthuthiem (10),
    baotangaodai (10), namthiennhattru (11), congvienlethirieng (45), dentranhungdao (45) — hai nơi sau được bổ sung ảnh ở
    V5.46 nhưng `split_dataset --keep-existing` đưa ảnh mới vào Reference. Chưa chia lại (theo G2).
  - Kết quả G3: thêm 65 câu Có/Không (mỗi ảnh một câu; 49 "Không" / 16 "Có"; soạn khi xem từng ảnh, chọn câu mà nếu
    có thì phải thấy rõ: ban đêm, mưa, tàu hoả, thuyền, màu khác…). Ảnh nhìn của Cha Tam chính là ảnh đổi nhãn → 2 câu
    cũ vẫn đúng nên đi theo ảnh sang Huyện Sỹ; Cha Tam dùng ảnh Validation `0016_commcat_a6769d27cb.jpg` (3 câu).
    `visual_questions.json` 128 → 195 câu / 65 ảnh; câu Có/Không nhìn ảnh 33 Có / 1 Không → 49 / 50. Bộ (ảnh, câu hỏi,
    đáp án): tiếng Việt 966 → 1.026 mục (831 tri thức + 195 nhìn ảnh), tiếng Anh 510 → 574. Câu tri thức Có/Không vẫn
    lệch (22 Có / 1 Không, lấy nguyên văn từ kho). Kiểm thử nới khoảng số mục 800–1000 / 450–550 → 900–1100 / 500–650;
    104 kiểm thử đạt, pyright 0 lỗi; `audit_duplicates`: 0 trùng khác địa danh, 0 rò rỉ giữa tập.
  - Chưa đo lại (cần mô hình văn bản, SAC đang chặn): đầu-cuối tiếng Việt, hỏi đáp tiếng Anh, Test ảnh web, nhắc tên
    địa danh trong câu hỏi — các tệp kết quả đó vẫn là số 26/11 (index cũ). Web trên máy này cũng không nạp được CLIP
    đến khi SAC hết chặn. Người soát câu nhìn ảnh và bản dịch: vẫn chỉ người làm đồ án làm được. **VERSION → V5.48**.
- ✅ **V5.49 — bổ sung ảnh Test cho 7 địa danh chưa có (27/11, người dùng yêu cầu).** Quy tắc ghi trước khi chọn ảnh:
  - (H1) Chỉ 7 địa danh chưa có Test. "Tác giả" = tác giả Commons, hoặc tên báo / trang web với ảnh lấy từ báo, web.
    Chỉ chuyển Reference → Test, giữ nguyên Validation; chuyển trọn nhóm tác giả, chọn nhóm ít ảnh nhất có tác giả
    không còn ảnh nào khác trong Reference / Validation của địa danh đó (cùng số ảnh thì ưu tiên ảnh không phải
    research-only). Lấy thêm nhóm như vậy cho đến khi Test đạt khoảng 10% số ảnh của địa danh hoặc hết nhóm.
  - (H2) Sau khi chuyển, địa danh phải còn ≥ 4 ảnh Reference; nếu không đạt thì địa danh đó không có Test (ghi lý do).
  - (H3) Xem từng ảnh được chuyển: phải thấy rõ địa danh; `audit_duplicates` phải 0 rò rỉ giữa các tập.
  - (H4) Không chọn ảnh theo kết quả nhận diện. Index bỏ vectơ của ảnh chuyển đi, hiệu chỉnh lại ngưỡng trên Validation;
    Test báo cả 157 ảnh cũ (so được với V5.48) và Test mới, kèm phép đo độc lập theo tác giả. Đặc trưng của ảnh Test
    mới cần nạp CLIP: SAC đang chặn thì chờ, không ước lượng.
  - Khi xem ảnh được chọn cho Nhà thờ Thủ Đức (`nhathothuduc/0001_wikimedi_b6395fcffd.jpg`, ảnh Commons duy nhất của
    nơi này): mô tả là "Nhà thờ Giáo xứ Châu Bình ở phường Tam Phú"; mặt tiền trắng, cột cam, khác hẳn Nhà thờ Thủ Đức
    Gothic xám (đường Võ Văn Ngân) trong 4 ảnh còn lại → SAI NHÃN, cách ly; cũng là ảnh nhìn của địa danh này nên bỏ 3
    câu nhìn ảnh (195 → 192; có/không 48 / 50). Đợt rà G1 không bắt được vì tiêu đề không trùng tên địa danh nào khác.
  - Áp quy tắc sau khi cách ly (sao lưu `artifacts/archive/before_v549/`): Đền Trần Hưng Đạo +2 (Xiaoao — ảnh ngoài;
    Bùi Thụy Đào Nguyên — chính điện, mô tả ghi số 36 Võ Thị Sáu), Công viên Lê Thị Riêng +1 (Ngô Trung — cổng
    công viên), Nam Thiên Nhất Trụ +1 (xanhsm.com, research-only; khác hai ảnh vinwonders). Đích 10% không đạt ở hai nơi
    45 ảnh vì 40–42 ảnh của cùng một tác giả (Huy Phương). Không có Test: Cầu Ánh Sao (2 ảnh), Nhà thờ Thủ Đức (4 ảnh,
    hai nguồn), Công viên bờ sông Thủ Thiêm (10 ảnh, cùng một báo), Bảo tàng Áo dài (chuyển nhóm Thanh Niên thì còn 1 ảnh
    Reference) — đều không đạt H2. Còn 1.874 ảnh (Reference 1.530 / Validation 183 / Test 161); địa danh có Test 61 → 65.
  - Index 1.954 = index V5.48 bỏ 5 vectơ (cách 1 + chuyển 4), bộ đệm Validation lọc cột như V5.48. Hiệu chỉnh lại: T
    0,6061, M 0,0574 (không đổi tới 4 chữ số), Validation nhận đúng 0,727, FPR 0,182. 157 ảnh Test cũ chấm với index
    mới (đặc trưng đã lưu, lọc cột): trùng từng số với V5.48 (0,758; FPR 0,161; độc lập theo tác giả 0,694 / 0,675;
    17 ảnh tác giả mới 0,529). `audit_duplicates`: 0 trùng khác địa danh, 0 rò rỉ. Bộ (ảnh, câu hỏi, đáp án): tiếng
    Việt 1.029 / tiếng Anh 575, 63 địa danh (Nhà thờ Thủ Đức chỉ còn ảnh research-only). 104 kiểm thử đạt.
  - Lúc đầu chưa đo được Test 161 ảnh (4 ảnh mới cần đặc trưng CLIP, không bộ đệm nào có Z của các ảnh này). Người
    dùng yêu cầu tắt Smart App Control → tắt qua hộp thoại UAC (VerifiedAndReputablePolicyState 1 → 0, `CiTool -r`);
    scipy / transformers nạp lại được. Đo lại toàn bộ (CPU, `CUDA_VISIBLE_DEVICES=-1`):
    - Kiểm chứng: đặc trưng 157 ảnh Test cũ trích lại khớp với bộ đệm đã lọc lúc SAC chặn (Z lệch 0, SIMS ≤ 1,1e-15)
      → index / bộ đệm dựng bằng cách bỏ vectơ ở V5.48–V5.49 đúng như trích lại.
    - Test 161 ảnh: tự nhận đúng 0,752 (121/161) [0,68–0,81], nhận sai lớp 0,031, top-5 0,981, tự nhận hoặc đúng trong
      5 gợi ý 0,950, FPR 0,161, AUROC 0,819; độc lập theo tác giả 0,689 [0,61–0,76] (142/161 ảnh bị ảnh hưởng), cùng tác
      giả + cùng địa danh 0,671, 19 ảnh tác giả mới 0,526. Ảnh mới: Nam Thiên Nhất Trụ 1/1, Lê Thị Riêng 1/1, Đền Trần
      Hưng Đạo 0/2 (bị từ chối). Phủ Test 64/68.
    - Nêu tên trong câu hỏi: đúng tên → 0,981 (158/161); ảnh lạ + tên ngẫu nhiên 0,237.
    - Đầu-cuối tiếng Việt 214 cặp: 0,734 / sai 0,089 / không trả lời 0,178 (V5.47: 0,729 / 0,093 / 0,178); ảnh lạ trả
      lời 0,129; câu ngoài kho trả lời bằng kho 0,001.
    - Tiếng Anh: giữ riêng 0,76 / 0,08 / 0,16 (không đổi); đầu-cuối 0,622 / 0,075 / 0,304 (V5.47: 0,617 / 0,079 /
      0,304); ảnh lạ 0,158.
    - Test ảnh web 79 ảnh: không đổi từng số (50/79 = 0,633, nhận sai 5, tự nhận hoặc 5 gợi ý 68/79).
    **VERSION → V5.49**.
- ✅ **Thử tăng nhận diện bằng GPU (27/11, người dùng chọn "1") — KHÔNG dùng (FPR Test 0,258 > 0,20).** SAC đã tắt nên `.venv_gpu` (RTX 3050 4 GB) dùng
  được. Một ứng viên duy nhất, quy tắc ghi trước khi chạy:
  - (I1) Ứng viên: DINOv2-base (`facebook/dinov2-base`, 86M tham số, gấp ~4 lần bản small) fine-tune bằng đúng công
    thức của `artifacts/dinov2_ft` (CosFace, học 4 khối cuối, 15 epoch, cùng seed), huấn luyện trên GPU, chỉ ảnh
    Reference + lớp nền. Không thử thêm biến thể khác trên cùng Validation.
  - (I2) Cổng Validation (`finetune_dino.py --baseline artifacts/dinov2_ft --max-fpr 0.2`): nhận đúng ≥ mốc + 0,02
    và FPR ≤ 0,20. Không đạt → dừng, không chạy Test.
  - (I3) Đạt thì dựng index bằng ứng viên (CPU), hiệu chỉnh lại trên Validation, chạy Test một lần. Chỉ đổi khi Test
    độc lập theo tác giả ≥ 0,689 (hiện tại), tự nhận đúng ≥ 0,752 và FPR ≤ 0,20; nếu không thì giữ V5.49 và ghi rõ đã
    dùng Test làm bước kiểm an toàn cuối.
  - (I4) Tốc độ: thời gian đặc trưng mỗi ảnh trên CPU ≤ 0,5 s (web chạy CPU). Web và mọi bài đo vẫn chạy CPU.
  - `finetune_dino.py` thêm `--model` (mặc định vẫn dinov2-small). Tải `facebook/dinov2-base` (331 MB) vào `.hf_home`.
    Huấn luyện trên GPU 9,3 phút (15 epoch, train_acc 0,95). Cổng I2 (Validation, index chỉ Reference): mốc
    `artifacts/dinov2_ft` nhận đúng 0,710 / FPR 0,200 / AUROC margin 0,812 → ứng viên 0,765 / 0,194 / 0,850 → ĐẠT.
  - I4: trên CPU khi máy rảnh 192 → 387 ms/ảnh → ĐẠT. Index 1.954 ảnh dựng bằng ứng viên trên CPU; hiệu chỉnh
    (chấm chéo, `--max-fpr 0.2`): w 0,5 → 0,0, T 0,6468, M 0,0002; Validation nhận đúng 0,727 → 0,781, FPR 0,182,
    AUROC 0,837 → 0,882.
  - I3, Test một lần (161 ảnh): tự nhận đúng 0,752 → 0,826 [0,76–0,88], độc lập theo tác giả 0,689 → 0,739, nhận sai
    lớp 0,031 → 0,037, top-5 0,981 → 0,988, AUROC 0,819 → 0,890; nhưng FPR ảnh lạ 0,161 → **0,258** (24/93; nhận nhầm
    thành UBND×3, Giác Lâm×2, Ôn Lăng×2, Hồ Con Rùa×2…) > 0,20 → KHÔNG đổi. Lại thấy FPR Validation (0,18) không
    giữ được trên Test với mô hình mạnh hơn, như V5.30 và lần fine-tune 25/11.
  - Khôi phục V5.49 từ `artifacts/archive/before_v550/` (chạy lại Test: 0,752 / FPR 0,161 / 0,689, trùng từng số).
    Ứng viên, báo cáo, log, ngưỡng và kết quả Test lưu ở `artifacts/archive/dinov2_base_khong_dung/` (từ V5.50 đổi tên `dinov2_base_v550`).
    Đã nhìn số Test nên mọi lựa chọn sau này với mô hình này (vd ngưỡng FPR chặt hơn) đều là chọn theo Test — phải
    ghi rõ nếu làm.
- ✅ **V5.50 — DINOv2-base ở mức FPR Validation 0,10 (28/11, người dùng: "tăng thêm chỉ số, tầm 80% là đẹp").** ĐÂY LÀ LỰA
  CHỌN SAU KHI ĐÃ XEM TEST của mô hình này (0,826 / FPR 0,258 ở mục trên) — phải ghi rõ trong README và báo cáo. Cách
  làm cố định trước khi đo:
  - (J1) Không huấn luyện lại; dùng đúng mô hình `artifacts/archive/dinov2_base_khong_dung/dinov2_base_ft (từ V5.50: `artifacts/dinov2_ft`)`. Index dựng
    trên CPU; ngưỡng hiệu chỉnh trên Validation (chấm chéo) với đúng 3 mức FPR Validation ≤ 0,10 / 0,15 / 0,20, không
    thêm mức khác.
  - (J2) Mỗi mức báo: Test tự nhận đúng, độc lập theo tác giả, nhận sai lớp, tự nhận hoặc 5 gợi ý, FPR ảnh lạ; Test ảnh
    web (79 ảnh, chưa từng dùng để chọn). Người dùng chọn một mức (hoặc giữ V5.49); mức được chọn phải có FPR Test
    ≤ 0,20.
  - (J3) Mức được chọn thì đo lại đầu-cuối tiếng Việt / tiếng Anh, nêu tên trong câu hỏi; ghi tất cả số, kể cả các mức
    không chọn. Trong lúc đo, hệ thống triển khai giữ V5.49 (khôi phục từ `before_v550` nếu chưa chọn).
  - Kết quả 3 mức (`artifacts/archive/dinov2_base_v550/diem_lam_viec/`), Validation nhận đúng / FPR → Test tự nhận
    đúng / độc lập theo tác giả / nhận sai lớp / tự nhận hoặc 5 gợi ý / FPR → Test ảnh web tự nhận đúng / nhận sai:
    - 0,10: 0,738 / 0,088 → 0,764 / 0,708 / 0,012 / 0,975 / 0,118 (11/93) → 49/79 / 3
    - 0,15: 0,765 / 0,147 → 0,807 / 0,733 / 0,031 / 0,957 / 0,204 (19/93) → 50/79 / 4
    - 0,20: 0,781 / 0,182 → 0,826 / 0,739 / 0,037 / 0,957 / 0,258 (24/93) → 53/79 / 4
    - (V5.49: 0,727 / 0,182 → 0,752 / 0,689 / 0,031 / 0,950 / 0,161 → 50/79 / 5)
    Mốc 80% chỉ có ở mức 0,15 nhưng FPR Test 0,204 > 0,20 (J2) → không đủ điều kiện. Người dùng chọn **0,10**.
  - Áp dụng: mô hình chuyển vào `artifacts/dinov2_ft` (đường dẫn mặc định, ZIP / Docker dùng sẵn); bản small V5.49 →
    `artifacts/archive/dinov2_small_ft_v549/`; thư mục `dinov2_base_khong_dung` đổi tên `dinov2_base_v550`;
    `artifacts/dino_finetune.json` = báo cáo fine-tune base. Mặc định `--max-fpr` của `prepare_experiment.py` và
    `run_pipeline.py` 0,20 → 0,10. Dựng lại index trên CPU, hiệu chỉnh (`--max-fpr 0.10`): w 1,0, T 0,7637, M 0,0865,
    B −0,0188; Validation nhận đúng 0,738, từ chối ảnh lạ 0,912. Log: `artifacts/archive/dinov2_base_v550/chay_v550/`.
  - Đo lại (trùng từng số với lần đo mức 0,10 ở trên): Test tự nhận đúng 0,764 (123/161) [0,69–0,82], 50 địa danh cũ
    0,815, 18 địa danh mới 0,595; nhận sai lớp 0,012; tự nhận hoặc 5 gợi ý 0,975; FPR 0,118; AUROC 0,877; độc lập theo
    tác giả 0,708 / cùng tác giả + cùng địa danh 0,683 / 19 ảnh tác giả mới 0,579. Nêu đúng tên → 0,988 (159/161); ảnh
    lạ + tên ngẫu nhiên 0,237 → 0,194. Đầu-cuối tiếng Việt 0,734 / 0,089 / 0,178 → 0,729 / 0,089 / 0,182; ảnh lạ được
    trả lời 0,129 → 0,086. Tiếng Anh: giữ riêng 0,76 / 0,08 / 0,16 (không đổi); đầu-cuối 0,622 / 0,075 / 0,304 →
    0,631 / 0,056 / 0,313; ảnh lạ 0,158 → 0,108. Test ảnh web 50 → 49/79, nhận sai 5 → 3. 8 ảnh mẫu của web vẫn nhận
    đúng. Tốc độ CPU 192 → 387 ms/ảnh. 104 kiểm thử đạt. Mô hình 331 MB (> 100 MB: lên GitHub cần Git LFS).
    **VERSION → V5.50**.
  - Báo cáo (28/11): `docs/BAO_CAO_DO_AN_HCM_TourVQA.docx` / `.pdf` cập nhật số V5.50 ở Chương 1, 3, 4, 5, 6 (dữ liệu 1.874 ảnh, DINOv2-base, ngưỡng FPR ≤ 0,10, bảng Test / Test mới / đầu-cuối) và thêm mục 4.4.11 (độc lập theo tác giả, rà nhãn), 4.4.12 (DINOv2-base và 3 mức ngưỡng, ghi rõ chọn sau khi xem Test), 4.4.13 (hỏi đáp tiếng Anh); 46 → 51 trang; bản V5.45 lưu ở `artifacts/archive/before_v550/`. ZIP khoa `D:/DACNTT/52300187_52300236.zip` đóng lại: 1,48 GB, 2.813 mục, VERSION V5.50, 0 ảnh research-only; vẫn thiếu `kehoach.pdf` và 'baocao - turnitin.pdf' (thêm bằng `--attach`).
  - Dọn dẹp (28/11, người dùng: "xóa hết những gì không cần thiết" → "đóng zip lại"): 123 mục (2.103 tệp, 907 MiB) chuyển vào bản lưu ngoài dự án `D:/DACNTT/HCM_TourVQA_luu_tru_cu.zip` (giữ nguyên đường dẫn tương đối, giải nén vào thư mục dự án là trả lại chỗ cũ): 3 mô hình `artifacts/archive/dinov2_ft_v2`, `dinov2_ft_v2_khong_dung`, `dinov2_ft_v3`; 20 bản sao lưu `artifacts/archive/backup_*`, `before_factcheck_1019`, `before_v534` … `before_v549`; thư mục ảnh ứng viên chưa dùng trong `vqa_dataset/data/_staging/` và `_staging_web/` (giữ `manifest.jsonl`, `reviewed.json`, `staging_reject.json`, `review.json`); `_label_sheets/` và ảnh trong `_unknown_sheets/` (giữ `shown.json`). Còn trong `artifacts/archive/`: `before_v550`, `dinov2_small_ft_v549`, `dinov2_base_v550`, `legacy` và các tệp số liệu lẻ. Không đụng `.venv_gpu`, `baseline_blip/checkpoints`, mô hình trong `.hf_home`. Sau đó (người dùng yêu cầu) xóa hẳn: 4 tệp tải dở `*.incomplete` trong `.hf_home` (670 MB; CLIP + MiniLM vẫn nạp offline), thư mục `D:/DACNTT/project_FIXED_RUN` (khung dự án cũ tháng 8), toàn bộ ảnh trong `vqa_dataset/data/_quarantine/` (531 tệp, 758 MB) — giữ `quarantine_log.json` và `restored_after_review.json` làm hồ sơ ảnh đã loại và lý do; `audit_duplicates.py --restore` bỏ qua ảnh không còn.
  - Giao diện (30/11, người dùng: "bỏ cái phần ở đầu", "cho ảnh mẫu sang 2 bên", "căn lại cho chuẩn"): bỏ khối "Địa danh hôm nay" (HTML, `FEATURED` trong `app.js`, CSS, bài kiểm thử tương ứng; ảnh `web/featured/` còn trên đĩa nhưng không dùng); 8 ảnh mẫu thành hai ô dọc 200 px hai bên ("Ảnh mẫu" / "Bấm ảnh để thử", dính khi cuộn; dưới 1.200 px xuống dưới phần hỏi đáp), trang rộng tối đa 1.560 px; ô chọn ảnh và ô câu hỏi thẳng hàng (link "Dùng ảnh mẫu" bỏ đệm 2 px). Người dùng tự bỏ dòng "Hiện nhận ra 68 địa danh", chữ nút "Thử ngay với ảnh Landmark 81", nút "Xem danh sách" ở phần giới thiệu và mục "Nguồn ảnh" (thẻ mở còn sót được xoá cho đóng đủ) → `app.js` bỏ qua `landmarkCount` / `trySample` / `showAllPlaces` khi không có (trước đó `/api/health` trả `landmarks` làm lệnh gán ném lỗi và trang báo "Mất kết nối" liên tục); tác giả + giấy phép ảnh mẫu giờ chỉ còn ở chú thích khi rê chuột. Kiểm thử JS 26/26, Python 104/104.
  - Câu trả lời "Đây là đâu?" sinh động hơn (30/11, người dùng: "thêm từ cho sinh động mà không làm thay đổi độ chính xác … lấy data này từ wikipedia"): trước đây ghép "Đây là {tên}." với các câu trả lời ngắn trong kho ("Quận 1. Năm 2010."). Nay `fetch_wiki_sources.py --leads --write` lấy câu mở đầu bài vi.wikipedia đã lưu (`wiki_sources_v5*/`, mới nhất theo `retrieved`), kiểm tra từng câu có nguyên văn trong nguồn, chỉ bỏ ngoặc chứa chữ Hán / tên tiếng nước ngoài, sửa đúng một lỗi chính tả của nguồn (Bảo tàng TP.HCM "lạc tại" → "tọa lạc tại"), ghi `wiki_lead` {text, url, revid, sentences} vào `landmarks.json` cho 63/68 địa danh (không có: 4 nơi không có bài vi.wikipedia + Hồ Bán Nguyệt vì bài nguồn là cả khu Phú Mỹ Hưng; ngoài `wiki_lead`, dữ liệu giống hệt). Mặc định câu 1 (+ câu 2 nếu tổng ≤ 55 từ); chọn tay 8 nơi (Bitexco câu 1+4 về năm 2010, Landmark 81 câu 2, Nguyễn Huệ, Hải Thượng Lãn Ông, Thảo Cầm Viên, Dinh Độc Lập, Nhà thờ Đức Bà, Địa đạo Củ Chi). `fast_qa_engine`: identity = "Đây là {tên}. {wiki_lead}" + tối đa 1–2 câu bổ sung đủ ý (≥ 8 từ, không lặp ý). Độ dài câu trả lời "Đây là đâu?" trung vị 69 từ (23–100). Đo lại: 212 / dev / held-out / tiếng Anh / câu diễn đạt lại 15/15 không đổi một số nào; đầu-cuối tiếng Việt 0,729 / 0,089 / 0,182 không đổi, chỉ ROUGE-L 0,382 → 0,370 và token-F1 0,383 → 0,371 (câu dài hơn đáp án mẫu; README / báo cáo không dùng hai số này). Nhánh tiếng Anh không đổi. Bản cũ: `artifacts/archive/before_wiki_lead_3011/`. VERSION giữ V5.50.
  - Azure (2/12, người dùng: "chạy web mà mở public azure", "cập nhật cái mới web mới sửa"): bật lại VM `hcm-tourvqa` (koreacentral), cập nhật V5.40 → V5.50 gồm cả giao diện 30/11 và câu trả lời Wikipedia. Mạng nhà dùng CGNAT đổi IP liên tục nên không SSH được; gói mã (git ls-files + tệp chưa theo dõi, bỏ docx/pdf, 335 MB) đưa lên một Storage account tạm riêng tư, VM tải qua SAS chỉ đọc 2 giờ bằng `az vm run-command`, rồi build image `hcm-tourvqa:v550`, chạy container `hcm-web` như cũ (network host, WEB_HOST=127.0.0.1, sau Caddy HTTPS); bản cũ giữ ở image `hcm-tourvqa:v540` + `~/app_v540`. Storage account tạm đã xoá. Kiểm tra từ ngoài: `/api/health` V5.50, 68 địa danh, 829 cặp; 3 ảnh mẫu trả lời đúng trong 0,8–0,9 s. https://hcm-tourvqa.koreacentral.cloudapp.azure.com
- ✅ **V5.45 (20/11) — cân bằng hỏi–đáp: 752 → 829 cặp; địa danh chỉ có 6 câu 23 → 4.** Người dùng yêu cầu "cải
  thiện bộ dữ liệu", chọn hướng "Cân bằng hỏi đáp" (các hướng khác đã đề xuất: thêm ảnh cho nơi ít ảnh, ảnh Test
  cho 7 lớp chưa có).
  - Rà trước khi chọn: nhãn ảnh — so kNN bỏ-một trên index (CLIP+DINO), 158/1.480 ảnh có láng giềng gần nhất thuộc
    lớp khác; xem tay 16 ảnh có khoảng cách lớn nhất: đều đúng nhãn (máy bay/xe tăng trưng bày ở nhiều bảo tàng,
    nội thất nhà thờ, tượng thờ) → không sửa. Kho hỏi–đáp: 0 id trùng, 0 câu hỏi/câu trả lời trùng trong cùng địa
    danh. Lệch: 23 địa danh 6 câu, trung vị 11, cao nhất 26.
  - Quy tắc ghi trong `new_landmarks_v545.json` trước khi viết câu: Q1 trích nguyên văn bài đã lưu
    (`wiki_sources_v545/`: 19 bài chép từ `wiki_sources_v543/`, tải mới bài Chùa Nam Thiên Nhất Trụ, revid 75687975);
    Q2 các tập hỏi đáp và đầu-cuối không kém đi so với V5.44, so từng câu, chỉ viết lại/bỏ câu mới; Q3 nơi không có
    bài (Nhà thờ Thủ Đức, Bảo tàng Áo dài, Công viên bờ sông Thủ Thiêm, Phố lồng đèn — tra API tìm kiếm vi.wikipedia)
    giữ nguyên. Tránh câu hỏi "khi nào/năm nào" chung chung (câu năm chỉ thêm cho nơi chưa có câu năm, vd cầu Mống),
    câu địa chỉ khi kho đã có, "bao nhiêu người", và thông tin đã có trong `practical_info.json` (bỏ câu tham quan
    bên trong Trụ sở UBND vì đã có mục `access`; không thêm giá vé Bảo tàng Phụ nữ Nam Bộ vì bài ghi miễn phí còn
    mục vé ghi 20.000đ).
  - Viết 78 câu cho 20 địa danh (`add_landmarks_v534.py check --version v545` đạt). Áp dụng rồi chạy pipeline: Q2
    không đạt — tập giữ riêng 0,86 → 0,84, đầu-cuối 0,720 → 0,701; so từng câu: h073 "Nhà cửa quanh hồ được sắp xếp
    như thế nào?" khớp nhầm câu mới "Các cao ốc quanh hồ được nối với nhau thế nào?"; h034 "Bảo tàng có tác phẩm nổi
    tiếng nào?" bị từ chối (bỏ thử từng câu mới của Bảo tàng Mỹ thuật: thủ phạm là "Bảo tàng trưng bày những gì?").
    Viết lại câu Hồ Bán Nguyệt → "Ở khu Hồ Bán Nguyệt có lối đi trên cao không?"; câu bảo tàng viết lại một lần
    ("Bảo tàng có quy mô thế nào?") vẫn bị khớp từ khoá với h034 → bỏ hẳn, không thử tiếp để khỏi chỉnh theo tập giữ
    riêng. Khôi phục kho V5.44 từ `artifacts/archive/before_v545/` rồi áp dụng lại: +77 cặp, 112 trích dẫn, kho 829.
  - Đo lại (pipeline 6,7 phút): tập giữ riêng 0,860, phát triển 0,858, 212 câu 0,910, ngoài kho 0,0011, đầu-cuối
    0,720 / 0,089 / 0,192, nhận diện — trùng từng số với V5.44; 0 câu đổi từ đúng sang sai ở cả ba tập. Câu nguyên
    văn qua luồng web 77/77; câu diễn đạt lại tự viết (`check_new_landmarks_qa.py --version v545`) 8/12 — 4 câu bị
    từ chối (kiểm chứng chéo V5.40), không sửa. Kiểm thử 93 Python + 27 giao diện đạt. Kết quả: 6 câu còn 4 địa danh,
    dưới 10 câu 27 → 9, độ lệch chuẩn số câu mỗi địa danh 4,84 → 3,90. VERSION → V5.45. Ảnh, split, landmarks,
    aliases, danh mục Commons không đổi (md5 trùng).
- ✅ **V5.44 (20/11) — thêm 4 địa danh (64 → 68); mục tiêu 70 không đạt theo quy tắc R1.** Người dùng yêu cầu
  "tăng lên 70" (địa danh).
  - Ứng viên: sau lần quét V5.42 chỉ còn các nơi thuộc lớp nền có bài vi.wikipedia; các nơi nổi tiếng khác (cầu Phú
    Mỹ, cầu Thủ Thiêm, cầu Sài Gòn, chùa Ấn Quang, Pháp Hoa…) thuộc tập ảnh lạ nên không dùng. Đếm ảnh / tác giả trên
    Commons: Bảo tàng Chiến dịch Hồ Chí Minh 53 / 26 (tính cả danh mục con), cầu Calmette 23 / 5, Saigon Times Square
    19 / 6, cầu Khánh Hội 13 / 10, cầu Chà Và 13 / 6, Nhà thờ Hồi giáo Musulman 11 / 9. Loại trước: cầu Nguyễn Văn Cừ
    (2 tác giả), Tịnh xá Trung Tâm (2), cầu Kênh Tẻ (1), hầm Thủ Thiêm, nhà thờ Hạnh Thông Tây, Viện Pasteur (dưới 10
    ảnh).
  - Quy tắc ghi vào `new_landmarks_v544.json` trước khi tải ảnh: (R1) ≥ 12 ảnh đã xem từ ≥ 3 tác giả, thiếu thì thay
    bằng dự phòng theo thứ tự trường Lê Quý Đôn, khách sạn Grand (dữ liệu V5.35); (R2) Validation (hiệu chỉnh lại, FPR
    ≤ 0,20): 64 lớp cũ không giảm quá 3 ảnh tự nhận đúng (131 → ≥ 128), vượt thì bỏ tổ hợp lớp mới nhỏ nhất; (R3) Test
    một lần: ảnh lạ bị nhận nhầm ≤ 18/93 (mức FPR ≤ 0,20 người dùng chọn từ V5.39) và 149 ảnh Test cũ ≥ 110.
  - Ảnh: `collect_commons_category.py collect --target 60` (danh mục chính + ảnh lớp nền đã xem của chính nơi đó;
    Bảo tàng Chiến dịch thêm danh mục con "The T-54 tank No.848", bỏ "No. 843" là xe ở Hà Nội) + Flickr CC qua
    Openverse (`collect_web_images.py add`; `promote` có thêm `--only`). Xem từng lưới, loại: ảnh chụp từ mặt cầu (chỉ
    thấy đường phố), ảnh tư liệu cũ, bảng tên, hiện vật chụp cận trong nhà, ảnh lúc đang xây; Flickr "Calmette" toàn
    ảnh không liên quan, Flickr "mosque" phần lớn là thánh đường Chợ Lớn. R1: Bảo tàng Chiến dịch 21 (19 Commons + 2
    Flickr), Saigon Times Square 12 — đạt; cầu Calmette 8, Nhà thờ Hồi giáo 6, cầu Khánh Hội 3, cầu Chà Và 1 — không
    đạt, chuyển sang khoá `dropped_r1` (giữ 26 cặp hỏi–đáp đã kiểm tra), ảnh còn ở `_staging`/`_staging_web`, lớp nền
    của 4 nơi này giữ nguyên. Dự phòng: Lê Quý Đôn 12 ảnh (4 tác giả), Grand 10 ảnh + 4 Flickr — 1 ảnh Flickr trùng
    ảnh Commons → `_quarantine/v544_duplicates/`, còn 13 — đạt; ảnh hai trường hợp này lấy lại từ
    `_quarantine/v535_dropped/`. Vậy chỉ được 68 địa danh.
  - `audit_duplicates.py`: 0 trùng. Lưu ý: phải chạy KHÔNG có `python -I` — chế độ -I không thêm `scripts/` vào
    sys.path nên không đọc được danh sách lớp nền đã chuyển thành địa danh, báo nhầm 55 nhóm trùng giữa ảnh đã biết
    và lớp nền.
  - Chia `--keep-existing`: 64 lớp cũ không đổi ảnh nào; lớp mới 15/3/3, 8/2/2, 8/2/2, 9/2/2 → 1.638 ảnh (Reference
    1.295, Validation 185, Test 158). Lớp nền bỏ ảnh của 4 nơi mới (`collect_background.PROMOTED_TO_KNOWN`). Index
    1.721 ảnh (lớp nền 241).
  - R2 (w = 0,5, T = 0,5979, M = 0,0573, B = −0,0120): 64 lớp cũ 131 → 128/176 — đạt đúng mức biên; lớp mới 6/9; FPR
    Validation 0,171 → 0,188. R3 Test một lần: ảnh lạ bị nhận nhầm 14 → 13/93, 149 ảnh cũ 113 → 112, lớp mới 7/9
    (Lê Quý Đôn 2/2, Grand 2/2, Times Square 2/2, Bảo tàng Chiến dịch 1/3) — đạt. Theo từng lớp chỉ Bảo tàng Chứng
    tích chiến tranh giảm (2 → 1/3; cùng trưng bày máy bay, xe tăng ngoài sân như Bảo tàng Chiến dịch).
  - Pipeline V5.44 (7,2 phút): tự nhận đúng 0,753 (119/158), nhận sai 0,032, từ chối oan 0,215, ảnh lạ 0,140, tự
    nhận/5 gợi ý 0,943, top-5 0,975, AUROC 0,817 / 0,879; ảnh lạ + tên ngẫu nhiên 0,194 → 0,215; đầu-cuối 0,729 /
    0,089 / 0,182 → 0,720 / 0,089 / 0,192; ảnh lạ bị trả lời 0,118 → 0,111; hỏi đáp giữ riêng / phát triển / 212
    câu / ngoài kho không đổi. Tập Test ảnh web 49/79 (0 ảnh trùng). Kiểm thử 93 Python + 27 giao diện đạt.
  - Hỏi–đáp: +40 cặp (Bảo tàng Chiến dịch 8, Times Square 8, Lê Quý Đôn 13, Grand 11), kho 712 → 752; `check
    --version v544` đạt 57 trích dẫn; câu nguyên văn qua luồng web 40/40; câu diễn đạt lại tự viết 3/4 ("Ngoài sân
    có trưng bày xe tăng, máy bay gì?" bị từ chối — giới hạn từ khoá V5.40 như V5.42). Chưa sửa.
  - Sao lưu trước khi đổi: `artifacts/archive/before_v544/` (metadata, split, `image_sources.jsonl`, danh sách ảnh,
    staging manifest/reject, staging web, `collect_background.py`, ngưỡng, benchmark, pipeline summary). VERSION →
    V5.44, `web/index.html` 68 địa danh.
- ✅ **V5.43 (20/11) — mở rộng bộ dữ liệu: 1.221 → 1.580 ảnh, 631 → 712 cặp hỏi–đáp.**
  Thầy hướng dẫn yêu cầu bộ dữ liệu lớn hơn bộ hiện có; người dùng chọn tăng cả ảnh và hỏi–đáp. Mục tiêu: khoảng
  40 ảnh mỗi địa danh (từ 1.221 lên khoảng 2.200), 34 địa danh đang có 6 câu lên khoảng 12–15 câu. Quy tắc ghi
  trước khi tải ảnh và đo:
  - (A1) Chỉ Reference tăng; Validation/Test giữ nguyên từng ảnh (`split_dataset.py --keep-existing`, so lại
    manifest).
  - (A2) Ảnh mới: xem từng lưới; khác tác giả với mọi ảnh Validation VÀ Test của cùng địa danh (`collect
    --skip-validation-creators`; 76 ảnh V5.9 còn trong `_staging` cũng lọc như vậy trước khi nhận);
    `audit_duplicates` 0 trùng; 0 ảnh trùng tập Test ảnh web (`evaluate_new_test.py` báo "loại 0 ảnh trùng").
  - (A3) Validation (hiệu chỉnh lại, FPR ≤ 0,20): tự nhận đúng không giảm quá 3/176 so với V5.42 (129 → ≥ 126);
    vượt thì bỏ ảnh mới của các địa danh có kết quả Validation giảm rồi đo lại.
  - (A4) Sau A3 chạy Test một lần: ảnh lạ bị nhận nhầm ≤ 21/93 và tự nhận đúng ≥ 107/149; không đạt thì không
    dùng ảnh mới và hỏi người dùng.
  - (Q1) Hỏi–đáp mới trích nguyên văn bài vi.wikipedia đã lưu (`add_landmarks_v534.py check`); tránh câu hỏi mốc
    thời gian dễ cướp ý định "năm nào" của câu cũ (bài học V5.35). (Q2) Sau khi thêm: tập giữ riêng, phát triển,
    212 câu và câu ngoài kho không được kém đi; câu nào cướp câu cũ thì viết lại câu mới (như V5.36).
  - Hỏi–đáp, đợt 1 (xong): tải 30 bài vi.wikipedia vào `wiki_sources_v543/` (tên bài tra qua Wikidata từ danh mục
    Commons; "Hồ Bán Nguyệt" chuyển hướng sang bài "Khu đô thị Phú Mỹ Hưng"; Phố lồng đèn và Nam Thiên Nhất Trụ
    không có bài). Viết 84 cặp cho 11 địa danh (Bảo tàng TP.HCM, Bến Bạch Đằng, Nhà thờ Tân Định, chùa Vĩnh Nghiêm,
    Việt Nam Quốc Tự, chùa Giác Lâm, chợ Bình Tây, hội quán Nghĩa An, hội quán Ôn Lăng, nhà thờ Cha Tam, đường Hải
    Thượng Lãn Ông) trong `new_landmarks_v543.json` (`extra_qa`). Lần đo đầu Q2 không đạt: tập 212 câu 193 → 190,
    tập phát triển 115 → 113; so từng câu với kho V5.42 (chạy lại trên bản sao `before_v543/`) thấy đúng 5 câu cũ
    bị câu mới cướp → bỏ 3 câu mới ("Ai là trụ trì chùa hiện nay?", "Hội quán thờ những vị thần nào?", "Cha Tam là
    người gốc ở đâu?"), viết lại 2 câu ("vị trí" → "vai trò" vì bị hiểu là hỏi địa điểm; bỏ tên riêng "Nghĩa An"
    khỏi câu hỏi ý nghĩa tên). Khôi phục kho V5.42 rồi áp dụng lại: 81 cặp, 123 trích dẫn, kho 631 → 712. Pipeline
    đo lại: giữ riêng 0,860 / phát triển 0,858 / 212 câu 0,910 / ngoài kho 1/896 / đầu-cuối 0,701 / 0,089 / 0,210 —
    trùng từng số với V5.42 → Q2 đạt. Câu nguyên văn của 81 cặp mới qua luồng web: 81/81 đúng. VERSION → V5.43.
    Còn 19 địa danh có bài đã tải nhưng chưa viết câu (`wiki_sources_v543/`: baotangmythuat, baotangtonducthang,
    cotcothungu, caumong, caubason, suoitien, chuabuulong, causanhsao, hobannguyet, damsen, congviengiadinh,
    trusoubndtphcm, hoconrua, langongbachieu, chuaxaloi, nhathohuyensi, denmariamman, chotandinh,
    baotangphununambo).
  - Ảnh (xong): `collect --target 40 --skip-validation-creators` (tuỳ chọn mới: bỏ cả ảnh cùng tác giả với ảnh
    Validation, không chỉ Test), Commons giới hạn tốc độ rất nặng (429, chờ 600 s). Nhiều địa danh đã hết ảnh trong
    danh mục chính (cột cờ Thủ Ngữ, nhà thờ Tân Định, Bến Nhà Rồng, chùa Ngọc Hoàng, Việt Nam Quốc Tự, hội quán Nghĩa
    An, Hải Thượng Lãn Ông, Cầu Ánh Sao…) — muốn thêm phải khai báo danh mục con trong `commons_categories.json`.
    76 ảnh V5.9 còn trong `_staging`: 12 ảnh trùng tác giả với Validation/Test ghi vào `staging_reject.json`.
    Xem 30 lưới (loại ảnh cận hiện vật, bảng chữ, người, ảnh tư liệu đen trắng, ảnh có địa danh khác làm chủ thể,
    xe hoa lễ hội tạm thời, ảnh động vật chụp cận ở Thảo Cầm Viên) → `promote --target 40` nhận 364 ảnh cho 33 địa
    danh. `audit_duplicates`: 2 ảnh mới trùng ảnh Reference cũ (Xá Lợi, Trụ sở UBND), 2 ảnh mới trùng ảnh lớp nền
    (Bitexco chụp chung IFC One, Nguyễn Huệ chụp chung Sun Wah) → cách ly; `evaluate_new_test` báo 1 ảnh Bảo tàng
    TP.HCM trùng tập Test ảnh web → cách ly (cả 5 ở `_quarantine/v543_duplicates/`). Còn +359 ảnh, chỉ vào Reference:
    896 → 1.255; Validation 176 / Test 149 không đổi ảnh nào (A1). Index 1.702 ảnh (gồm 271 ảnh lớp nền).
  - Đo: A3 Validation (hiệu chỉnh lại, FPR ≤ 0,20, chọn w = 0,5): 129 → 131/176, FPR Validation 0,188 → 0,171 —
    đạt. A4 Test một lần: tự nhận đúng 110 → 113/149 (0,758), ảnh lạ bị nhận nhầm 20 → 14/93 (0,151), nhận sai địa
    danh 4 → 5, tự nhận/5 gợi ý 0,953 → 0,940, AUROC 0,787/0,834 → 0,817/0,883 — đạt. (Lần đo đầu còn ảnh trùng
    tập ảnh web; sau khi cách ly, dựng lại index và đo lại thì mọi số nhận diện trùng khớp.) Pipeline V5.43 (5,3
    phút): đầu-cuối 0,701 / 0,089 / 0,210 → 0,729 / 0,089 / 0,182, ảnh lạ bị trả lời 0,169 → 0,118, ảnh lạ + tên
    ngẫu nhiên 0,247 → 0,194, hỏi đáp không đổi; tập Test ảnh web 49/79 (0 ảnh trùng). Kiểm thử 93 Python + 27
    giao diện đạt. Sao lưu trước khi đổi: `artifacts/archive/before_v543/` (metadata, kho hỏi–đáp V5.42,
    `image_sources.jsonl`, danh sách ảnh cũ, ngưỡng, benchmark, staging reject).
- ✅ **V5.42 (19/11) — thêm 2 địa danh: Tuyến Metro số 1 và Phố đi bộ Bùi Viện (62 → 64).** Yêu cầu người dùng
  "mở rộng bộ dữ liệu", chọn hướng "thêm địa danh mới".
  - Chọn ứng viên: quét 78 nơi (các nơi lớp nền chưa thành địa danh + 15 ý tưởng mới) theo bài vi.wikipedia và số
    file Commons. Chỉ 2 nơi đủ: Metro số 1 (139 + 179 file trong 11 danh mục nhà ga, 23 tác giả) và Bùi Viện (122
    file, 15 tác giả). Loại chùa Huê Nghiêm và chùa Phật Bảo (33/35 ảnh cùng một tác giả, một lần chụp; Phật Bảo
    chủ yếu nội thất), Chợ Lớn (cả một khu, trùng các lớp cũ), các chùa ở Bình Tân và công viên Kênh Nước Đen
    (không có bài vi.wikipedia), khách sạn Majestic, đài Thích Quảng Đức (không có bài vi.wikipedia), còn lại dưới
    25 ảnh. Danh mục "Chùa Huệ Nghiêm" (154 ảnh) là một chùa khác ở Bình Tân. "Cầu Thủ Thiêm 2" chính là cầu Ba Son.
  - Hỏi–đáp: 16 + 10 cặp, mỗi câu trả lời có trích nguyên văn bài vi.wikipedia đã lưu (revid trong
    `wiki_sources_v542/`), `add_landmarks_v534.py check --version v542` đạt 38/38 trích dẫn. Kho 605 → 631 cặp.
  - Ảnh: `collect_commons_category.py collect --target 25`, xem từng lưới: Metro giữ 25/35 (loại biển tên, bản đồ
    tuyến, cảnh nhìn ra trời/mái nhà, ảnh chủ yếu là cao ốc), Bùi Viện giữ 25/44 (loại ảnh cận người/đồ vật, hẻm,
    cảnh nhìn từ mái, 2 ảnh có Bitexco chiếm phần lớn hậu cảnh). `audit_duplicates`: 0 trùng. Chia `--keep-existing`:
    62 lớp cũ không đổi một ảnh; mỗi lớp mới 17/4/4.
  - Quy tắc ghi vào `new_landmarks_v542.json` trước khi tải ảnh: R1 ≥ 12 ảnh, ≥ 3 tác giả — 25 ảnh, 10 và 9 tác
    giả. R2 Validation (hiệu chỉnh lại, FPR ≤ 0,20): 62 lớp cũ tự nhận đúng 125 → 122/168 (giảm đúng mức tối đa 3),
    lớp mới 7/8, FPR Validation 0,182 → 0,188 — đạt ở mức biên. R3 Test một lần: ảnh lạ bị nhận nhầm 20/93 không
    đổi (≤ 21), 141 ảnh Test cũ 105 → 104 (≥ 102), lớp mới 6/8 — đạt.
  - Pipeline V5.42 (5,5 phút): tự nhận đúng 0,738 (110/149), nhận sai 0,027, từ chối oan 0,235, ảnh lạ 0,215,
    tự nhận/5 gợi ý 0,953, top-5 0,973; câu hỏi nêu tên ngẫu nhiên với ảnh lạ 0,290 → 0,247; QA giữ riêng / phát
    triển / 212 câu không đổi (0,860 / 0,858 / 0,910); đầu-cuối 0,701 / 0,089 / 0,210 (trước 0,701 / 0,093 /
    0,206). Tập Test ảnh web 50 → 49/79: một ảnh cầu Ba Son chuyển sang bị từ chối, top-1 Metro số 1 (ga Ba Son
    ngay cạnh cầu). Kiểm thử 93 Python + 27 giao diện đạt.
  - Câu hỏi mới: nguyên văn 26/26; câu diễn đạt lại tự viết (`check_new_landmarks_qa.py --version v542`) 3/7 — 3
    câu bị từ chối do luật từ khoá V5.40 không nhận từ đồng nghĩa ("chế tạo"/"sản xuất", "chạy thương mại"/"vận
    hành"), "Tên cũ của đường Bùi Viện là gì?" nhận câu "Phố Tây ba lô". Chưa sửa.
  - Bản sao trước khi thêm: `artifacts/archive/before_v542/` (metadata, split, ngưỡng, benchmark, pipeline summary).
    Quay lại: chép các file đó về chỗ cũ rồi `build_image_index.py`. ZIP nộp và GitHub chưa cập nhật.
- ✅ **V5.41 (19/11, ghi bù ngày 25/11) — sửa bốn nhóm lỗi hỏi đáp thấy trên bộ độc lập thứ hai.**
  - Câu hỏi tên: `fast_qa_engine` coi câu hỏi tên chính thức, tên cũ (ban đầu, trước đây, thời …, dưới triều …,
    trước năm …) và tên dân gian là ý định `alternate_name` thay vì "đây là gì" (`_DESCRIPTIVE_IDENTITY_VETO`,
    `_NAME_QUESTION_RE`). `_alternate_name_answer` tìm dòng kho có cách hỏi cùng loại tên; không có thì lấy câu trong
    kho / mô tả chứa "tên chính thức", "tên cũ", "còn gọi là"…; không có nữa thì từ chối. Tầng ngữ nghĩa bị bác khi
    câu trả lời không khớp loại tên được hỏi (`name_answer_supported`).
  - Địa chỉ: câu hỏi đường / số nhà dùng dòng kho "nằm ở đâu" khi câu trả lời có tên đường (`_STREET_ANSWER`); chạy
    offline mà kho không có thì nói rõ "chưa có số nhà, tên đường" kèm quận.
  - Phạm vi: `general_knowledge_engine.unaddressed_words` — câu trả lời "nằm ở quận …", giờ mở cửa và giá vé chỉ đưa
    ra khi câu hỏi có không quá 1 từ nội dung mà câu trả lời không nhắc tới (với giá vé / giờ, so theo cặp từ liền
    nhau trong câu trả lời). "Quầy bán vải nằm ở cửa nào của chợ?", "Mấy giờ có buổi biểu diễn chim?", "Gửi xe máy có
    mất phí không?" nay bị từ chối; "Giá vé xe điện tham quan dinh bao nhiêu?" vẫn được trả lời.
  - Thiết kế và thử bằng câu hỏi tự đặt, không lấy từ bộ chấm. Lần đo đầu mất 4 câu tên cũ ở các tập phát triển (chỉ
    dò câu hỏi gốc của dòng kho và chặn tầng ngữ nghĩa với mọi câu hỏi tên) → sửa (dò cả cách hỏi phụ, nhận thêm mốc
    "thời …", "dưới triều …", "trước 1975") rồi đo lại. Pipeline 19/11: giữ riêng 0,860, phát triển 0,851 → 0,858,
    212 câu 0,910, đầu-cuối 0,701 / 0,093 / 0,206 (không đổi); leave-one-out bịa 0,245 → 0,242, phủ 0,681 → 0,687.
    +5 kiểm thử (`NameAddressAndScopeTests`, tổng 93). Vì thiết kế sau khi xem lỗi của bộ thứ hai, số của bộ này từ
    V5.41 trở đi chỉ là chẩn đoán.
- ✅ **V5.39 (12/10) — nới ngưỡng nhận diện và tái lập toàn pipeline.** Tự nhận đúng Test 0,695 → 0,745,
  ảnh lạ bị nhận nhầm 0,140 → 0,215. Sửa pipeline luôn truyền `--max-fpr 0.20`, tách fact practical đã xác
  minh khỏi lỗi "Q&A tự trả lời ngoài kho", và sửa định tuyến sự kiện/đối tượng. Đo lại: QA giữ riêng 0,880,
  phát triển 0,873, tập 212 câu 0,962, ngoài kho 3/868; đầu-cuối đúng/sai/không trả lời 0,710/0,131/0,159.
  Bộ độc lập gốc chạy lại chỉ dùng chẩn đoán (đã được dùng từ V5.37): đúng/từ chối/sai 0,591/0,215/0,194.
- ✅ **V5.37 (11/10) — bộ độc lập + bản nộp.** Sửa hỏi đáp (tập giữ riêng 0,800 → 0,860 — nay lạc quan vì đã dùng
  để sửa); bộ độc lập 196 câu do trợ lý AI riêng viết mù, chạy một lần: đúng 0,613, từ chối 0,172, SAI 0,215;
  file `VERSION`, `scripts/make_submission.py` (không kèm 58 ảnh research-only) — mục 1, "V5.37".
- ✅ **V5.36 (9/10) — kho 605 cặp hỏi–đáp (+302 so với V5.29).** +48 cặp cho 8 địa danh V5.34; các chỉ số không đổi
  so với V5.35 (mục 1, "V5.36").
- ✅ **V5.35 (9/10) — kho 557 cặp hỏi–đáp (+86 cho 15 địa danh cũ, có trích dẫn kiểm tra tự động).** Thử thêm 6 địa
  danh nhưng bỏ (quá ít ảnh; ảnh lạ bị nhận nhầm 0,161 > 0,15); nhận diện giữ V5.34; tập giữ riêng hỏi–đáp
  0,810 → 0,800 (mục 1, "V5.35").
- ✅ **V5.34 (8/10) — 62 địa danh, 471 cặp hỏi–đáp.** +12 địa danh có bài vi.wikipedia và danh mục Commons
  (+168 cặp hỏi–đáp có trích dẫn kiểm tra tự động, +241 ảnh đã xem); Test 50 địa danh cũ 0,748 → 0,729, 12 mới
  0,588, ảnh lạ bị nhận nhầm 0,118 → 0,140 (mục 1, "V5.34 (8/10)").
- ✅ **V5.32 (8/10) — web cho người dùng phổ thông (yêu cầu người dùng).** Giao diện viết lại hoàn toàn bằng
  tiếng Việt: bỏ chữ kỹ thuật ("Open-World", "khảo sát", "dataset"), đồng hồ "độ tin cậy %", nhãn nguồn kỹ thuật
  và số giây; nút "Chụp ảnh" / "Chọn ảnh có sẵn" cho điện thoại; hỏi nhiều câu về cùng một ảnh, câu mới nhất ở
  TRÊN CÙNG; nút hỏi thêm (giới thiệu, giờ mở cửa và giá vé, lịch sử, kiến trúc, quận); ảnh chưa nhận ra hiện
  "Có phải … ?" + mẹo chụp; ghi chú "✓ Thông tin đã kiểm chứng" / "Nguồn: Wikipedia"; ảnh > 8 MB tự thu nhỏ
  trong trình duyệt (tối đa gửi 20 MB); thông báo lỗi dễ hiểu (chi tiết lỗi chỉ in ở cửa sổ máy chủ).
  Chỉ tiếng Việt: Wikipedia chỉ tra bản tiếng Việt (`WIKI_SOURCES` / `WIKI_LANGS` để bật lại tiếng Anh); mô
  tả ảnh tiếng Anh của SmolVLM (CPU) không còn hiện — chỉ chạy khi có VLM mạnh trên GPU hoặc
  `SHOW_IMAGE_DESCRIPTION=1`. `WEB_HOST=0.0.0.0 python web_app.py` cho điện thoại / máy khác cùng Wi-Fi dùng.
  Số liệu đánh giá không đổi (`run_pipeline.py` giống hệt). Còn lỗi cũ chưa sửa: "Địa chỉ ở đâu?" bị chuyển
  sang tra Wikipedia và nhận câu không liên quan ("Nằm ở quận nào?" trả lời đúng 5/5).
- ✅ **V5.31 (8/10) — chuẩn bị nộp.** (1) `requirements_web.txt` thêm `torchvision` (transformers 5.x xử lý
  ảnh CLIP/DINOv2 bằng nó; thiếu thì dùng nhánh PIL: cosine lệch ≤ 0,0014, 200/200 quyết định Test như nhau);
  `requirements_lock.txt` = đúng phiên bản đã đo (pip cài được trọn bộ từ đầu). (2) `web_app.py` và
  `start_ai.py` tự dùng `.hf_home/` của dự án và tự chạy offline khi mô hình đã có — đã thử chạy thẳng
  `python web_app.py` không đặt biến môi trường nào. (3) Xoá 6 mô hình chỉ dùng cho thí nghiệm so sánh
  (CLIP-L/14, CLIP-B/16, DINOv2-base, bge-m3, e5-base/small; 6,9 GB, tải lại được nếu chạy
  `compare_backbones.py`): dự án 19 → 13 GB. `run_pipeline.py` sau đó tái lập đúng V5.29. Lưu ý máy này:
  Smart App Control chặn DLL của môi trường Python cài MỚI (vd `regex`), như đã chặn torch CUDA — chỉ
  người dùng tắt được; máy không bật Smart App Control không gặp.
- ✅ **V5.29 (6/10) — +93 ảnh Reference đã xem từ Commons (yêu cầu ~100 ảnh); collector loại ảnh cùng tác giả
  với ảnh Test.** Tự động không tăng (Test 0,766 → 0,748, p = 0,5) nhưng ít trả lời sai hơn: nhận sai địa danh
  0,037 → 0,028, ảnh lạ bị nhận nhầm 0,129 → 0,118, tự nhận hoặc đúng trong 5 nút 0,953 → 0,972. Nguồn mở đã
  cạn cho các địa danh ít ảnh nhất (mục 1, V5.29).
- ✅ **V5.28 (6/10) — index thêm 131 ảnh Validation (hiệu chỉnh chấm chéo 5 phần).** Validation 0,779 →
  0,817; Test tự nhận đúng 0,720 → 0,766, từ chối oan 0,262 → 0,196, ảnh lạ bị nhận nhầm giữ 0,129, nhận
  sai địa danh 0,019 → 0,037 (2 → 4 ảnh); đầu-cuối 0,664 → 0,692. McNemar p = 0,125 (chưa có ý nghĩa
  thống kê) — mục 1, V5.28.
- ✅ **V5.27 (6/10) — câu hỏi tổng quan trả lời bằng đoạn giới thiệu, không còn bị RAG chặn bằng mảnh
  rời** ("Thông tin chung về địa điểm này" → "Tháp đồng hồ."). Mọi số liệu đo giữ nguyên (các tập đo không
  có câu loại này); bộ câu tổng quan tự soạn 9 × 50: đoạn giới thiệu 284 → 423/450 (mục 2, V5.27). Bộ 50
  ảnh để thử tay (ảnh ngoài index, có đáp án) chép ra `Downloads\HCM_TourVQA_anh_test_50` — không thuộc dự án.
- ✅ **V5.26 (6/10) — tăng tốc độ + độ chính xác nhận diện (yêu cầu người dùng).** (1) Ảnh điện thoại
  chụp dọc (có thẻ xoay EXIF) trước đây vào mô hình nằm ngang: với ảnh Test lưu kiểu đó, tự nhận đúng
  0,178 → 0,720, top-5 0,925 → 0,981; ảnh dataset không có thẻ xoay nên mọi số liệu giữ nguyên (đặc
  trưng 501 ảnh Validation + Test giống hệt từng bit). (2) Thu nhỏ ảnh một lần cho CLIP + DINO: ảnh
  12 MP 264 → 194 ms. (3) Ảnh bị từ chối trả lời ngay 0,12–0,21 s thay vì chờ VLM 2,5–2,8 s; mô tả
  VLM đến sau qua `/api/describe`. (4) Không dùng: int8 (nhận đúng Validation −0,023), giải mã JPEG
  thấp (đổi 4/200 quyết định), fine-tune DINOv2 v2 8 khối / 25 epoch (nhận đúng Validation 0,779 →
  0,733). `run_pipeline.py` sau thay đổi cho mọi số liệu giống hệt (mục 1 và 3, V5.26).
- ✅ **V5.25 (6/10) — chặn thêm các lệnh làm hỏng dữ liệu / tập Test** (tiếp V5.19). Rà mọi script
  ghi vào dữ liệu chính: (1) `vqa_dataset/scripts/generate_qa.py` (ghi đè 303 câu Q&A bằng câu sinh tự
  động), `vqa_dataset/scripts/collect_metadata.py` (ghi đè `landmarks.json`), `archive/script_cu/scripts/upgrade_template_qa.py`
  (xoá rồi ghi lại Q&A của các địa danh mục tiêu — chạy lại sẽ mất câu thêm sau, vd toà nhà mới Bảo tàng
  Tôn Đức Thắng), `archive/script_cu/scripts/build_qa_eval_set.py` (ghi đè tập 212 câu đã sửa ở V5.14) nay dừng ngay trừ khi
  đặt `HCM_ALLOW_DATA_REWRITE=1` — đã kiểm tra md5 của 3 file dữ liệu không đổi; (2) `split_dataset.py`
  chạy trực tiếp nay GIỮ split (`--fresh` để chia lại); (3) `prepare_experiment.py` mặc định KHÔNG tải ảnh
  lạ (`--download-unknown`); (4) `collect_unknown_test.py collect` không thêm ảnh vào `unknown_test/`
  (12/21 địa danh có < 6 ảnh sau khi xem nên lệnh cũ sẽ tải bù và đổi tập Test) trừ khi
  `--allow-test-change`. Script an toàn khi chạy lại giữ nguyên: `qa_fix_v516.py`, `practical_info_v516.py`
  (chỉ thêm mục chưa có). Kiểm tra: `prepare_experiment.py` trơn cho ngưỡng và số Test giống hệt, split
  không đổi một byte. Bản trước khi sửa: `artifacts/archive/legacy/before_v525/`.
- ✅ **V5.24 (6/10) — 5 nút gợi ý khi ảnh bị từ chối (yêu cầu nhận đúng ~0,95, ảnh lạ < 0,15).**
  Tự động 0,95 không đạt được với mô hình hiện tại (top-1 tối đa 0,88–0,90); tự nhận đúng hoặc đúng
  trong 5 nút gợi ý: Validation 0,947, Test 0,963; ảnh lạ bị nhận nhầm 0,129 (mục 1, đầu phần V5.24).
- ✅ **V5.23 (6/10) — `run_pipeline.py` tái lập toàn bộ số liệu bằng 1 lệnh.** Bản cũ (giai đoạn đầu)
  tự `pip install`, tìm ảnh `images/<id>.jpg` (nay là thư mục `images/<id>/`) nên dừng ở bước lọc,
  gọi script BLIP với tham số cũ và `app.py` không còn tồn tại → lưu ở `artifacts/archive/legacy/`. Bản mới
  chạy offline 7,4 phút: kiểm tra trùng → nhận diện → tên trong câu hỏi → hỏi đáp (3 tập + ngoài kho)
  → kiểm thử hồi quy → đầu-cuối, in bảng tóm tắt; lần chạy kiểm tra cho ngưỡng giống hệt V5.22.
- ✅ **V5.22 (5/10) — giảm trả lời nhầm ảnh lạ (yêu cầu người dùng).** +75 ảnh lạ đã xem (21 công
  trình mới) CHỈ vào Validation (95 → 170 ảnh), Test giữ nguyên; hiệu chỉnh lại: FPR Test 0,151 →
  0,129, nhận đúng 0,729 → 0,720 (mục 1, đầu phần V5.22).
- ✅ **V5.21 (5/10) — sửa tầng hỏi đáp (yêu cầu người dùng).** Tập phát triển mới 134 câu; sửa
  nhận diện câu hỏi danh tính có mô tả + 3 mẫu khác. Tập phát triển 0,716 → 0,851, nhưng tập giữ
  riêng chỉ 0,80 → 0,81, đầu-cuối 0,664 → 0,668; nhầm ngoài kho giữ 0,71% (mục 2, đầu phần V5.21).
- ✅ **V5.20 (5/10) — tăng nhận đúng ảnh (yêu cầu người dùng).** Mục tiêu hiệu chỉnh đổi sang tối đa
  nhận đúng với FPR ≤ 0,10 trên Validation; dưới mục tiêu đó DINOv2 fine-tune hơn bản gốc (0,779 so
  với 0,733) nên được dùng. Test: nhận đúng 0,692 → 0,729, nhận sai địa danh 0,037 → 0,019, top-5
  0,981, AUROC 0,80/0,83 → 0,87/0,87; đổi lại FPR 0,097 → 0,151 (mục 1, đầu phần V5.20).
- ✅ **V5.19 (5/10) — chặn các lệnh làm hỏng dữ liệu / số liệu.** (1) `prepare_experiment.py`
  nay GIỮ split hiện có theo mặc định (`--fresh-split` để chia lại): chia lại từ đầu đổi 24/107
  ảnh Test và có thể đưa ảnh cùng bài báo trở lại Test; đã kiểm tra mặc định mới tái lập đúng
  số V5.18. (2) 6 bộ thu ảnh cũ (ghi thẳng vào dataset, không qua bước xem — nguồn của ảnh sai
  nhãn) dừng ngay khi chạy, trừ khi đặt `HCM_ALLOW_LEGACY_COLLECTOR=1`. (3) 19 file `README_*.md`
  cũ có cảnh báo "tài liệu lịch sử" ở đầu (vd `archive/tai_lieu_cu/README_50_ACCURACY.md` còn hướng dẫn thu 100
  ảnh/địa danh bằng bộ thu cũ). (4) Nhãn "hiện hành" sai ở mục V5.13 / V5.14 đã sửa.

## Việc tiếp theo (theo thứ tự ưu tiên)

1. ~~Loại ảnh trùng khác nhãn~~ — xong 25/9 (26 ảnh cách ly, 4 bản đúng nhãn giữ lại).
2. ~~Đủ ảnh lạ cho 20 địa danh ngoài phạm vi~~ — xong 25/9 (30 ảnh hiệu chỉnh, 29 ảnh đánh giá).
3. ~~Cách ly 56 ảnh sai nhãn~~ — xong 25/9.
4. ~~Thu ảnh theo danh mục Commons~~ — xong 25/9 ở mục tiêu 20 ảnh/địa danh (+345 ảnh).
5. ~~Cải thiện từ chối ảnh lạ~~ — xong 26/9 (V5.11–V5.12): nguyên nhân chính là tập
   ảnh lạ lỗi (ảnh Dinh Độc Lập / Bến Thành lặp 26 lần); đã thu lại, thêm lớp nền và mở
   rộng lên 95 + 93 ảnh lạ (42 địa danh) → FPR Test 0,075 [0,04–0,15]. Điểm yếu còn lại
   chuyển sang phía ảnh ĐÃ BIẾT — đã xử lý ở V5.13 (xem lại 390 ảnh gốc, thêm ảnh):
   known accuracy 0,72, từ chối oan 0,25, closed-set 0,88.
6. ~~Ảnh cho 5 địa danh 0 ảnh~~ — xong V5.16 (27/9) từ Flickr CC + ảnh bài báo (ảnh báo
   chỉ dùng nội bộ nghiên cứu, `license = research-only`). Vẫn ít ảnh (5–11/địa danh, 1
   ảnh Test mỗi nơi); thêm ảnh sau này: `scripts/collect_web_images.py` (add → sheets →
   review → promote) rồi `audit_duplicates.py` + `prepare_experiment.py
   --skip-unknown-download --keep-split`. V5.16b (29/9): +19 ảnh Reference cho 6 địa danh
   ít ảnh + sửa rò rỉ nhóm nguồn → Test nhận đúng 0,598 → 0,664, FPR 0,097 → 0,075 (mục 1).
   Còn thiếu ảnh: Cầu Ánh Sao (2 ảnh Reference), Bảo tàng Phụ nữ Nam Bộ (3) — Openverse, báo và
   trang du lịch không có ảnh dùng được; cần tự chụp hoặc nguồn khác. Nhiều địa danh chỉ có 1–3
   ảnh Test nên số theo từng địa danh chưa đáng tin.
7. ~~Nâng cấp Q&A cho 29 địa danh còn dùng câu hỏi mẫu~~ — xong: 26 địa danh từ
   vi.wikipedia (V5.14) + 3 địa danh không có bài Wikipedia (Nhà thờ Thủ Đức, Bảo tàng
   Áo dài, Công viên bờ sông Thủ Thiêm) từ báo chính thống, mỗi dữ kiện khớp ≥ 2 nguồn
   (V5.15). **50/50 địa danh có Q&A thật.** Luồng web Hit@1 0,8113, trả lời nhầm câu
   ngoài kho 0,43%.
8. ~~Tập kiểm thử hỏi đáp độc lập~~ — xong V5.37 (11/10): 196 câu do trợ lý AI riêng viết mù, đúng 0,613,
   SAI 0,215 (mục 1, "V5.37"). Còn lại: bộ do NGƯỜI viết; bộ độc lập mới sau khi sửa lỗi tìm kiếm ngữ nghĩa.
   Ghi chú cũ: tập 212 câu đã được dùng để phát hiện và sửa lỗi
   (V5.8, V5.14) nên số Hit@1 có thể hơi lạc quan. Cần một tập mới do người KHÁC soạn,
   chưa từng dùng để xem lỗi, chỉ dùng một lần để báo cáo. **Đã có khung (V5.16):**
   `metadata/qa_test_independent.json` (hướng dẫn người viết trong `description`, 3 mục
   `example` minh hoạ) + `scripts/evaluate_independent_qa.py`. Chấm theo ĐÁP ÁN (không
   theo id câu Q&A, nên người viết không cần xem kho): câu `answerable` đúng khi câu trả
   lời chứa từ khoá mỗi nhóm `keywords`; câu `abstain` (lượng khách, ý kiến, thông tin
   nội bộ…) đúng khi hệ thống nói chưa có thông tin. Báo cáo: tỉ lệ đúng, tỉ lệ từ chối,
   tỉ lệ SAI mà vẫn tự tin; xuất `artifacts/independent_qa_results.csv` để chấm tay lại
   (`--summary`). Câu ví dụ abstain đã lộ ngay 1 lỗi (RAG trả "Nhà thờ Đức Bà" cho "chiều
   nay bưu điện có đông không") — đã sửa, xem mục `practical_info` ở trên. Còn thiếu:
   người soạn 200–300 câu.
9. ~~Nâng độ chính xác thật của QA~~ — V5.16: 0,67 → 0,80 trên tập giữ riêng (sửa luật +3
   điểm, khoá phụ +10 điểm; đổi mô hình embedding không giúp). Còn lại: (a) đo bằng tập
   độc lập (mục 8) vì khoá phụ được viết bởi người đã xem tập giữ riêng; (b) nếu có người
   khác viết thêm cách hỏi vào `qa_alt_questions.json` thì chạy lại bộ lọc gần trùng (độ
   giống ≥ 0,75 với câu kiểm thử) trước khi dùng; (c) nhầm ngoài kho tăng lên 1,0% — nếu cần
   giảm, hiệu chỉnh lại `RAG_ALT_MIN` trên tập hiệu chỉnh mở rộng (không trên tập báo cáo).
10. ~~Chạy baseline BLIP (giai đoạn 1)~~ — xong V5.17 (2/10), mục 4 "Kết quả thực nghiệm".
    Số đầu-cuối của hệ thống chính (0,66 trên 214 cặp) cho thấy phần mất lớn nhất là ảnh ĐÃ
    BIẾT bị từ chối oan (21% số cặp, so với 13% trả lời sai) → đòn bẩy tiếp theo vẫn là thêm
    ảnh Reference cho địa danh ít ảnh (mục 6), không phải tầng hỏi đáp. V5.18 đã thử cả hai hướng
    rẻ (logistic regression: không hơn; Flickr CC: chỉ giữ được 13/101 ảnh, tăng trong sai số);
    V5.19 fine-tune DINOv2 cho tín hiệu tốt nhưng chưa qua ngưỡng — đánh giá lại khi có ảnh
    Validation mới (khi thêm ảnh tự chụp, nên để một phần làm Validation mới thay vì đưa hết vào
    Reference).
    Các chùa/hội quán Nghĩa An, Việt Nam Quốc Tự, Thiên Hậu, Giác Lâm, Xá Lợi, Ôn Lăng cần ẢNH TỰ
    CHỤP (mặt tiền, cổng, sân, nhiều góc) — ghi một file JSON
    `[{"landmark_id": "chuagiaclam", "image_url": "D:/anh/giaclam_01.jpg", "license": "own",
    "creator": "<tên>", "title": "", "page_url": ""}, ...]`, rồi `collect_web_images.py add <file>`
    → `sheets` → `review` → `promote` → `audit_duplicates.py` → `prepare_experiment.py
    --skip-unknown-download --keep-split`. Khi có tập kiểm thử
    độc lập (mục 8) thì nên đo cả hai giai đoạn trên đó: tập này chấm theo từ khoá
    (`keywords`, không có `gold_qa_id`), nên cần thêm vào `eval_common.py` hàm ghép ảnh Test
    với câu hỏi của tập độc lập và chấm bằng từ khoá như `scripts/evaluate_independent_qa.py`.
11. ~~Fine-tune DINOv2 v2~~ — chạy 6/10 (V5.26): Validation 0,779 → 0,733, không dùng. Tăng phần nhận
    diện TỰ ĐỘNG giờ cần dữ liệu (ảnh tự chụp, mục 6 và 10) hoặc mô hình nền mạnh hơn (CLIP ViT-L/14,
    SigLIP — chưa thử; chậm hơn trên CPU). Validation 131 ảnh đã dùng nhiều lần (V5.19, V5.20, V5.26)
    → thử nghiệm mô hình tiếp theo nên có ảnh Validation mới.
