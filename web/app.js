// Hỏi đáp địa danh Sài Gòn (HCM TourVQA). V5.32: giao diện cho người dùng phổ thông.

const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone"), previewImg = $("previewImg"), retakeBtn = $("retakeBtn");
const fileInput = $("fileInput"), cameraInput = $("cameraInput");
const questionInput = $("question"), askBtn = $("askBtn"), askHint = $("askHint");
const emptyState = $("emptyState"), resultCard = $("resultCard"), loadingState = $("loadingState");
const errorBox = $("errorBox"), placeName = $("placeName"), placeMeta = $("placeMeta");
const qaLog = $("qaLog"), followBox = $("followBox");

const MAX_SEND_BYTES = 8 * 1024 * 1024;  // ảnh lớn hơn được thu nhỏ trong trình duyệt trước khi gửi
const MAX_SIDE = 3000;                    // vẫn đủ lớn để máy chủ thu nhỏ như ảnh gốc

let photo = null;          // File/Blob đang hỏi
let photoSeq = 0;          // đổi ảnh -> bỏ kết quả của ảnh cũ còn đang chờ
let busy = false;
let fileSelection = 0;
let previewUrl = null;
let activeRequest = null;
const pendingDescriptions = new Set();
const REQUEST_TIMEOUT_MS = 45000;

// Giao diện ở thư mục web/ (index.html + style.css + app.js): mở qua máy chủ (http://…:5000) thì gọi cùng địa chỉ; mở thẳng từ ổ đĩa (file://)
// thì gọi máy chủ AI theo ô "Máy chủ AI" (mặc định máy này, cổng 5000). Phần AI luôn chạy ở web_app.py.
const OPENED_FROM_FILE = typeof location !== "undefined" && location.protocol === "file:";
const DEFAULT_SERVER = "http://127.0.0.1:5000";
const SERVER_KEY = "tourvqa.server";
let apiBase = "";
const api = (path) => apiBase + path;
function savedServer() {
  try { return localStorage.getItem(SERVER_KEY) || DEFAULT_SERVER; } catch (e) { return DEFAULT_SERVER; }
}
function normalizeServer(text) {
  let s = (text || "").trim().replace(/\/+$/, "");
  if (!s) return DEFAULT_SERVER;
  if (!/^https?:\/\//i.test(s)) s = "http://" + s;
  return s;
}

// Nguồn câu trả lời -> ghi chú ngắn cho người dùng (không hiện tên kỹ thuật)
const LOCAL_SOURCES = new Set(["fast_exact_qa", "fast_direct_fact", "fast_lexical_qa", "fast_intent_qa",
  "fast_focus_summary", "verified_practical_kb", "local_description"]);
function sourceNote(src) {
  if (src === "verified_practical_kb") return "Thông tin tham quan có nguồn xác minh";
  if (LOCAL_SOURCES.has(src)) return "Theo kho thông tin của địa điểm";
  if (src === "semantic_rag_local") return "Câu trả lời gần nhất trong kho thông tin của địa điểm";
  if (src === "external_landmark_rag" || src === "open_world_vlm_wikipedia") return "Nguồn: Wikipedia";
  return "";
}

// ---- Kết nối máy chủ ----
function checkServer() {
  $("statusPill").hidden = true;
  fetch(api("/api/health")).then((r) => r.json()).then((d) => {
    if (d.status !== "ok") throw new Error();
  }).catch(() => {
    $("statusText").textContent = OPENED_FROM_FILE
      ? "Không kết nối được máy chủ AI — chạy python web_app.py rồi bấm Kết nối"
      : "Không kết nối được máy chủ";
    $("statusPill").hidden = false;
  });
}
if (OPENED_FROM_FILE) {
  apiBase = savedServer();
  $("serverInput").value = apiBase;
  $("serverBar").hidden = false;
  $("serverBtn").addEventListener("click", () => {
    apiBase = normalizeServer($("serverInput").value);
    $("serverInput").value = apiBase;
    try { localStorage.setItem(SERVER_KEY, apiBase); } catch (e) { /* trình duyệt chặn lưu: vẫn dùng địa chỉ này */ }
    checkServer();
  });
}
checkServer();


// ---- Chọn ảnh ----
dropzone.addEventListener("click", (e) => { if (e.target !== retakeBtn) fileInput.click(); });
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
retakeBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
$("galleryBtn").addEventListener("click", () => fileInput.click());
$("cameraBtn").addEventListener("click", () => cameraInput.click());
for (const input of [fileInput, cameraInput]) {
  input.addEventListener("change", () => {
    if (input.files.length) handleFile(input.files[0]);
    input.value = "";  // chọn lại cùng một ảnh vẫn kích hoạt
  });
}

async function shrink(file) {
  // Ảnh quá lớn: vẽ lại (đúng chiều xoay) ở cạnh dài tối đa 3000 px, JPEG chất lượng cao
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bmp.width * k);
  canvas.height = Math.round(bmp.height * k);
  canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
  bmp.close();
  return new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.92));
}

async function handleFile(file) {
  const selection = ++fileSelection;
  hideError();
  if (!file.type.startsWith("image/")) {
    showError("File này không phải ảnh — hãy chọn ảnh JPG hoặc PNG.");
    return;
  }
  let use = file;
  if (file.size > MAX_SEND_BYTES) {
    try { use = await shrink(file); } catch (e) { use = null; }
    if (selection !== fileSelection) return;
    if (!use) { showError("Không mở được ảnh này — hãy thử một ảnh JPG hoặc PNG khác."); return; }
  }
  if (selection !== fileSelection) return;
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  for (const controller of pendingDescriptions) controller.abort();
  pendingDescriptions.clear();
  busy = false;
  loadingState.style.display = "none";
  photo = use;
  photoSeq++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(use);
  previewImg.src = previewUrl;
  dropzone.classList.add("has-image");
  resetResults();
  updateAskButton();
  questionInput.focus();
}

function resetResults() {
  qaLog.innerHTML = "";
  resultCard.style.display = "none";
  followBox.hidden = true;
  emptyState.style.display = "block";
}

// ---- Câu hỏi ----
$("chips").addEventListener("click", (e) => {
  if (!e.target.classList.contains("chip")) return;
  questionInput.value = e.target.textContent;
  updateAskButton();
  if (photo) ask(questionInput.value);
});
$("followChips").addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) ask(e.target.textContent);
});
questionInput.addEventListener("input", updateAskButton);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!askBtn.disabled) askBtn.click(); }
});
askBtn.addEventListener("click", () => ask(questionInput.value));

function updateAskButton() {
  const q = questionInput.value.trim();
  askBtn.disabled = busy || !(photo && q);
  askHint.textContent = !photo ? "Chọn ảnh và nhập câu hỏi để bắt đầu."
    : (!q ? "Nhập câu hỏi hoặc bấm một câu gợi ý." : "Nhấn Enter hoặc bấm Hỏi.");
}

// ---- Gửi câu hỏi ----
async function ask(question, opts = {}) {
  question = (question || "").trim();
  if (!photo || !question || busy) return;
  const originalQuestion = opts.originalQuestion || question;
  const seq = photoSeq;
  const controller = new AbortController();
  activeRequest = controller;
  let timedOut = false;
  const timeout = setTimeout(() => { timedOut = true; controller.abort(); }, REQUEST_TIMEOUT_MS);
  busy = true;
  updateAskButton();
  hideError();
  emptyState.style.display = "none";
  // Câu đang hỏi luôn nằm TRÊN CÙNG (câu đã hỏi xếp xuống dưới): hiện ngay câu hỏi + "Đang trả lời…"
  const item = newItem(opts.display || question);
  item.dataset.originalQuestion = originalQuestion;
  if (resultCard.style.display === "block") {
    qaLog.prepend(item);
    item.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {
    loadingState.style.display = "block";  // câu đầu tiên: thẻ kết quả chưa hiện
  }

  const fd = new FormData();
  fd.append("image", photo, "photo.jpg");
  fd.append("question", question);
  try {
    const res = await fetch(api("/api/answer"), { method: "POST", body: fd, signal: controller.signal });
    const data = await res.json().catch(() => ({}));
    if (seq !== photoSeq) return;  // người dùng đã đổi ảnh
    if (!res.ok) {
      item.remove();
      showError(data.error || "Có lỗi xảy ra, bạn thử lại nhé.");
    } else {
      render(data, item);
    }
  } catch (e) {
    item.remove();
    if (seq === photoSeq) showError(timedOut
      ? "Máy chủ trả lời quá lâu — bạn thử lại sau nhé."
      : (OPENED_FROM_FILE ? "Không kết nối được máy chủ AI — hãy chạy python web_app.py rồi thử lại."
        : "Không kết nối được máy chủ — kiểm tra mạng rồi thử lại."));
  } finally {
    clearTimeout(timeout);
    if (activeRequest === controller) {
      activeRequest = null;
      busy = false;
      loadingState.style.display = "none";
      if (!qaLog.children.length) emptyState.style.display = "block";
      updateAskButton();
    }
  }
}

function newItem(shownQuestion) {
  const item = document.createElement("div");
  item.className = "qa-item";
  const q = document.createElement("div");
  q.className = "qa-q";
  q.textContent = shownQuestion;
  const a = document.createElement("p");
  a.className = "qa-a qa-pending";
  a.innerHTML = 'Đang trả lời<span class="dots"></span>';
  item.append(q, a);
  return item;
}

function render(data, item) {
  const known = Boolean(data.known);
  resultCard.style.display = "block";
  if (known) {
    placeName.textContent = data.landmark;
    placeMeta.textContent = [data.district, data.category_group].filter(Boolean).join(" · ");
  } else if (data.open_world_resolved && data.landmark) {
    placeName.textContent = `Có thể là: ${data.landmark}`;
    placeMeta.textContent = "Ngoài danh sách địa điểm mình biết rõ";
  } else {
    placeName.textContent = "Chưa nhận ra chắc chắn";
    placeMeta.textContent = "";
  }
  followBox.hidden = !known;

  const a = item.querySelector(".qa-a");
  a.classList.remove("qa-pending");

  if (known) {
    a.textContent = data.answer || "Mình chưa có câu trả lời cho câu hỏi này.";
    const note = sourceNote(data.answer_source);
    if (note) {
      const n = document.createElement("div");
      n.className = "qa-note";
      n.textContent = note;
      item.appendChild(n);
    }
  } else {
    a.textContent = data.open_world_resolved ? data.answer
      : "Mình chưa nhận ra chắc chắn địa điểm trong ảnh.";
    const n = Number.isInteger(data.suggestion_count) ? data.suggestion_count : 5;
    const cands = Array.isArray(data.top3) ? data.top3.slice(0, n) : [];
    if (cands.length) {
      const originalQuestion = item.dataset.originalQuestion || data.question || "Đây là đâu?";
      const label = document.createElement("div");
      label.className = "qa-note";
      label.textContent = "Có phải một trong những nơi này không? Bấm để hỏi lại:";
      const box = document.createElement("div");
      box.className = "chips";
      for (const c of cands) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip chip-suggest";
        b.textContent = `${c.landmark}?`;
        b.addEventListener("click", () => ask(`${c.landmark} — ${originalQuestion}`,
          { originalQuestion, display: `Là ${c.landmark} — ${originalQuestion}` }));
        box.appendChild(b);
      }
      item.append(label, box);
    }
    const tip = document.createElement("div");
    tip.className = "qa-tip";
    tip.textContent = "Mẹo: chụp rõ mặt tiền hoặc toàn cảnh công trình, tránh để người hay xe che khuất.";
    item.appendChild(tip);
    if (data.open_world_pending) describe(a, data);
  }
  if (!item.isConnected) qaLog.prepend(item);  // câu đầu tiên: chưa nằm trong danh sách
  item.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// Ảnh chưa nhận ra: mô tả thêm bằng mô hình thị giác (chỉ khi máy chủ bật — thường là máy có GPU)
async function describe(answerEl, first) {
  const seq = photoSeq;
  const controller = new AbortController();
  pendingDescriptions.add(controller);
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const fd = new FormData();
  fd.append("image", photo, "photo.jpg");
  fd.append("question", first.question || "");
  try {
    const res = await fetch(api("/api/describe"), { method: "POST", body: fd, signal: controller.signal });
    const d = await res.json();
    if (seq !== photoSeq || !answerEl.isConnected || !res.ok || !d.answer) return;
    answerEl.textContent = d.answer;
    if (d.open_world_resolved && d.landmark && followBox.hidden
        && qaLog.firstElementChild === answerEl.closest(".qa-item")) {
      placeName.textContent = `Có thể là: ${d.landmark}`;
    }
  } catch (e) { /* giữ câu trả lời đầu */ }
  finally { clearTimeout(timeout); pendingDescriptions.delete(controller); }
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.style.display = "block";
}
function hideError() {
  errorBox.style.display = "none";
}
