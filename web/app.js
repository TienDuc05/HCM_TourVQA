const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone"), previewImg = $("previewImg");
const fileInput = $("fileInput"), cameraInput = $("cameraInput");
const questionInput = $("question"), askBtn = $("askBtn"), askHint = $("askHint");
const emptyState = $("emptyState"), resultCard = $("resultCard"), loadingState = $("loadingState");
const errorBox = $("errorBox"), placeName = $("placeName"), placeMeta = $("placeMeta");
const qaLog = $("qaLog"), followBox = $("followBox"), mainChips = $("chips");
const resultPanel = $("resultPanel"), qaHistory = $("qaHistory");
const qaHistoryList = $("qaHistoryList"), qaHistoryCount = $("qaHistoryCount");
const feedbackQ = $("feedbackQ");
let answerSerial = 0;
const answerObserver = typeof ResizeObserver === "function"
  ? new ResizeObserver((entries) => { for (const entry of entries) refreshAnswerToggle(entry.target); }) : null;
const isWide = () => typeof matchMedia === "function" && matchMedia("(min-width: 761px)").matches;

const SHRINK_ABOVE_BYTES = 1.5 * 1024 * 1024;
const MAX_SEND_BYTES = 20 * 1024 * 1024;
const MAX_SIDE = 1600;

let photo = null;
let photoId = null;
let photoSeq = 0;
let busy = false;
let fileSelection = 0;
let preparingPhoto = false;
let previewUrl = null;
let activeRequest = null;
let elapsedTimer = null;
let healthTimer = null;
let answered = [];
const pendingDescriptions = new Set();
const REQUEST_TIMEOUT_MS = 45000;
const HEALTH_RETRY_MS = 10000;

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

const LOCAL_SOURCES = new Set(["fast_exact_qa", "fast_direct_fact", "fast_lexical_qa", "fast_intent_qa",
  "fast_focus_summary", "verified_practical_kb", "local_description", "local_date_match", "local_location"]);
function sourceNote(src) {
  if (src === "verified_practical_kb") return "Thông tin tham quan có nguồn xác minh";
  if (LOCAL_SOURCES.has(src)) return "Theo kho thông tin của địa điểm";
  if (src === "semantic_rag_local") return "Câu trả lời gần nhất trong kho thông tin của địa điểm";
  if (src === "external_landmark_rag" || src === "open_world_vlm_wikipedia") return "Nguồn: Wikipedia";
  return "";
}
const WIKI_HOSTS = { viwiki: "vi.wikipedia.org", enwiki: "en.wikipedia.org", enwikivoyage: "en.wikivoyage.org" };
const wikiUrl = (host, title) => `https://${host}/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`;
function sourceLink(data) {
  for (const s of Array.isArray(data.external_sources) ? data.external_sources : []) {
    if (s && s.url && /^https?:\/\//i.test(s.url)) {
      return { href: s.url, text: s.title || s.url };
    }
    if (s && s.title && WIKI_HOSTS[s.wiki]) return { href: wikiUrl(WIKI_HOSTS[s.wiki], s.title), text: `${s.title} (Wikipedia)` };
  }
  if (data.answer_source === "open_world_vlm_wikipedia" && data.external_candidate) {
    const lang = /^[a-z]{2,3}$/.test(data.external_wikipedia_lang || "") ? data.external_wikipedia_lang : "vi";
    return { href: wikiUrl(`${lang}.wikipedia.org`, data.external_candidate), text: `${data.external_candidate} (Wikipedia)` };
  }
  return null;
}

const THEME_KEY = "tourvqa.theme";
const pageRoot = document.documentElement || null;
function applyTheme(dark) {
  if (pageRoot) {
    if (dark) pageRoot.setAttribute("data-theme", "dark"); else pageRoot.removeAttribute("data-theme");
  }
  $("themeBtn").textContent = dark ? "Nền sáng" : "Nền tối";
  $("themeBtn").setAttribute("aria-pressed", String(dark));
}
applyTheme(Boolean(pageRoot && pageRoot.getAttribute("data-theme") === "dark"));
$("themeBtn").addEventListener("click", () => {
  const dark = !(pageRoot && pageRoot.getAttribute("data-theme") === "dark");
  applyTheme(dark);
  try { localStorage.setItem(THEME_KEY, dark ? "dark" : "light"); } catch (e) { }
});

function setOffline(offline) {
  $("statusPill").hidden = !offline;
  clearTimeout(healthTimer);
  healthTimer = offline ? setTimeout(checkServer, HEALTH_RETRY_MS) : null;
}
function checkServer() {
  fetch(api("/api/health")).then((r) => r.json()).then((d) => {
    if (d.status !== "ok") throw new Error();
    if (Number.isInteger(d.landmarks)) $("landmarkCount").textContent = String(d.landmarks);
    setOffline(false);
  }).catch(() => {
    $("statusText").textContent = OPENED_FROM_FILE ? "Chưa kết nối máy chủ AI" : "Mất kết nối, đang thử lại…";
    setOffline(true);
  });
}
if (OPENED_FROM_FILE) {
  apiBase = savedServer();
  $("serverInput").value = apiBase;
  $("serverBar").hidden = false;
  $("serverBtn").addEventListener("click", () => {
    apiBase = normalizeServer($("serverInput").value);
    $("serverInput").value = apiBase;
    try { localStorage.setItem(SERVER_KEY, apiBase); } catch (e) { }
    checkServer();
  });
}
checkServer();


dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.target !== dropzone) return;
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
$("galleryBtn").addEventListener("click", () => fileInput.click());
$("cameraBtn").addEventListener("click", () => cameraInput.click());
for (const input of [fileInput, cameraInput]) {
  input.addEventListener("change", () => {
    if (input.files.length) handleFile(input.files[0]);
    input.value = "";
  });
}

const sampleUrl = (src) => (OPENED_FROM_FILE ? apiBase + "/" + src : src);
const sampleLists = [$("samplesLeft"), $("samplesRight")];
async function useSample(src) {
  const selection = ++fileSelection;
  hideError();
  setPreparingPhoto(true);
  let blob;
  try {
    const res = await fetch(sampleUrl(src));
    if (!res.ok) throw new Error();
    blob = await res.blob();
  } catch (err) {
    if (selection !== fileSelection) return false;
    setPreparingPhoto(false);
    showError("Không tải được ảnh mẫu. Kiểm tra kết nối máy chủ rồi thử lại.");
    return false;
  }
  if (selection !== fileSelection) return false;
  const file = new File([blob], src.split("/").pop(), { type: blob.type || "image/jpeg" });
  if (!(await handleFile(file, selection))) return false;
  for (const list of sampleLists) for (const c of list.children) if (c.dataset.src === src) c.classList.add("active");
  updateAskButton();
  dropzone.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return true;
}
for (const list of sampleLists) {
  list.addEventListener("click", (e) => {
    const card = e.target.closest(".sample");
    return card ? useSample(card.dataset.src) : undefined;
  });
}
const FEATURED = [
  { src: "featured/trusoubndtphcm.jpg", name: "Trụ sở UBND Thành phố Hồ Chí Minh", district: "Quận 1",
    fact: "Xây dựng từ năm 1898 đến 1908, thời Pháp gọi là Hôtel de ville. Công trình mô phỏng Tòa thị chính Paris, pha trộn phong cách Baroque và Rococo.",
    credit: "Diego Delso / CC BY-SA 3.0" },
  { src: "featured/nhathotandinh.jpg", name: "Nhà thờ Tân Định", district: "Quận 3",
    fact: "Khởi công năm 1870, khánh thành năm 1876, là một trong những nhà thờ Công giáo lâu đời nhất Sài Gòn. Nổi tiếng với sắc hồng phủ toàn bộ mặt tiền và tháp chuông.",
    credit: "Tungwuqing / CC BY-SA 4.0" },
  { src: "featured/bennharong.jpg", name: "Bến Nhà Rồng", district: "Quận 4",
    fact: "Xây dựng năm 1863, có hai con rồng trên mái. Ngày 5/6/1911, Nguyễn Tất Thành xuống tàu tại đây ra đi tìm đường cứu nước.",
    credit: "Eternal Dragon / CC BY 3.0" },
  { src: "featured/chobinhtay.jpg", name: "Chợ Bình Tây", district: "Quận 6",
    fact: "Còn gọi là Chợ Lớn Mới, khánh thành năm 1928 do thương nhân người Hoa Quách Đàm bỏ tiền xây dựng. Nổi bật với tháp đồng hồ ở cổng chính giữa khu Chợ Lớn.",
    credit: "Lerdsuwa / CC BY-SA 3.0" },
  { src: "featured/nguyenhue.jpg", name: "Phố đi bộ Nguyễn Huệ", district: "Quận 1",
    fact: "Khánh thành năm 2015, dài khoảng 670 m, nối trụ sở UBND Thành phố với sông Sài Gòn. Nơi tổ chức đường hoa Tết và đếm ngược năm mới.",
    credit: "Steffen Schmitz / CC BY-SA 4.0" },
  { src: "featured/caubason.jpg", name: "Cầu Ba Son", district: "Quận 1 - Thủ Thiêm",
    fact: "Cầu dây văng bắc qua sông Sài Gòn, hoàn thành tháng 4 năm 2022, trụ tháp hình vòm cao 113 m. Tên cầu đặt theo xưởng đóng tàu Ba Son xưa.",
    credit: "Prenn / CC BY-SA 4.0" },
];
let featuredIndex = Math.floor(Math.random() * FEATURED.length);
function showFeatured() {
  const f = FEATURED[featuredIndex];
  $("featuredImg").src = f.src;
  $("featuredImg").alt = f.name;
  $("featuredCredit").textContent = `Ảnh: ${f.credit}`;
  $("featuredName").textContent = f.name;
  $("featuredDistrict").textContent = f.district;
  $("featuredFact").textContent = f.fact;
  $("featuredMap").href = `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(`${f.name}, Thành phố Hồ Chí Minh`)}`;
}
showFeatured();
$("featuredNext").addEventListener("click", () => {
  featuredIndex = (featuredIndex + 1) % FEATURED.length;
  showFeatured();
});
const trySample = $("trySample");
trySample.addEventListener("click", async () => {
  if (!(await useSample(trySample.dataset.src))) return;
  questionInput.value = trySample.dataset.question;
  updateAskButton();
});
$("sampleLink").addEventListener("click", () => {
  const list = $("samplesLeft");
  const first = list.querySelector(".sample");
  (first || list).scrollIntoView({ behavior: "smooth", block: "nearest" });
  if (first) first.focus({ preventScroll: true });
});

async function shrink(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bmp.width * k);
  canvas.height = Math.round(bmp.height * k);
  canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
  bmp.close();
  const blob = await new Promise((ok) => canvas.toBlob(ok, "image/jpeg", 0.9));
  if (!blob) throw new Error("toBlob");
  const out = await withExif(file, blob);
  return out.size < file.size ? out : file;
}

function exifSegment(buf) {
  const v = new DataView(buf);
  if (v.byteLength < 4 || v.getUint16(0) !== 0xFFD8) return null;
  let p = 2;
  while (p + 4 <= v.byteLength) {
    const marker = v.getUint16(p);
    if ((marker & 0xFF00) !== 0xFF00 || marker === 0xFFDA) return null;
    const len = v.getUint16(p + 2);
    if (marker === 0xFFE1 && len > 16 && v.getUint32(p + 4) === 0x45786966) {
      const seg = new Uint8Array(buf.slice(p, p + 2 + len));
      if (seg.length !== 2 + len) return null;
      resetOrientation(new DataView(seg.buffer));
      return seg;
    }
    p += 2 + len;
  }
  return null;
}
function resetOrientation(v) {
  const t = 10;
  const le = v.getUint16(t) === 0x4949;
  const ifd = t + v.getUint32(t + 4, le);
  const n = v.getUint16(ifd, le);
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12;
    if (v.getUint16(e, le) === 0x0112) { v.setUint16(e + 8, 1, le); return; }
  }
}
async function withExif(original, blob) {
  try {
    const seg = exifSegment(await original.slice(0, 256 * 1024).arrayBuffer());
    if (!seg) return blob;
    const body = new Uint8Array(await blob.arrayBuffer());
    if (body[0] !== 0xFF || body[1] !== 0xD8) return blob;
    return new Blob([body.subarray(0, 2), seg, body.subarray(2)], { type: "image/jpeg" });
  } catch (e) {
    return blob;
  }
}

function setPreparingPhoto(preparing) {
  preparingPhoto = preparing;
  dropzone.setAttribute("aria-busy", String(preparing));
  if (preparing) dropzone.classList.add("is-preparing"); else dropzone.classList.remove("is-preparing");
  const status = $("photoStatus");
  if (status) status.textContent = preparing ? "Đang chuẩn bị ảnh…" : "";
  updateAskButton();
}

function stopPhotoRequests() {
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  stopElapsed();
  for (const controller of pendingDescriptions) controller.abort();
  pendingDescriptions.clear();
  busy = false;
  loadingState.hidden = true;
  resultPanel.setAttribute("aria-busy", "false");
}

async function handleFile(file, selection = ++fileSelection) {
  if (selection !== fileSelection) return false;
  hideError();
  if (!file.type.startsWith("image/")) {
    setPreparingPhoto(false);
    showError("File này không phải ảnh. Hãy chọn ảnh JPG hoặc PNG.");
    return false;
  }
  setPreparingPhoto(true);
  let use = file;
  if (file.size > SHRINK_ABOVE_BYTES) {
    try { use = await shrink(file); } catch (e) { use = file.size <= MAX_SEND_BYTES ? file : null; }
    if (selection !== fileSelection) return false;
    if (!use) {
      setPreparingPhoto(false);
      showError("Không mở được ảnh này. Hãy thử một ảnh JPG hoặc PNG khác.");
      return false;
    }
  }
  if (selection !== fileSelection) return false;
  if (use.size > MAX_SEND_BYTES) {
    setPreparingPhoto(false);
    showError("Ảnh vẫn lớn hơn 20 MB sau khi thu nhỏ. Hãy chọn ảnh nhẹ hơn.");
    return false;
  }
  for (const list of sampleLists) for (const c of list.children) c.classList.remove("active");
  stopPhotoRequests();
  photo = use;
  photoId = null;
  photoSeq++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(use);
  previewImg.src = previewUrl;
  previewImg.alt = `Ảnh đã chọn: ${file.name || "địa danh"}`;
  dropzone.classList.add("has-image");
  if ($("photoName")) $("photoName").textContent = file.name || "Ảnh đã chọn";
  if ($("clearPhotoBtn")) $("clearPhotoBtn").hidden = false;
  resetResults();
  setPreparingPhoto(false);
  if (isWide()) questionInput.focus({ preventScroll: true });
  return true;
}

if ($("clearPhotoBtn")) $("clearPhotoBtn").addEventListener("click", () => {
  fileSelection++;
  photoSeq++;
  stopPhotoRequests();
  photo = photoId = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewImg.removeAttribute("src");
  dropzone.classList.remove("has-image");
  for (const list of sampleLists) for (const card of list.children) card.classList.remove("active");
  if ($("photoName")) $("photoName").textContent = "";
  $("clearPhotoBtn").hidden = true;
  hideError();
  resetResults();
  setPreparingPhoto(false);
  dropzone.focus();
});

function resetResults() {
  if (answerObserver) answerObserver.disconnect();
  qaLog.innerHTML = "";
  qaHistoryList.innerHTML = "";
  qaHistory.open = false;
  qaHistory.hidden = true;
  qaHistoryCount.textContent = "0";
  resultPanel.classList.remove("has-results");
  resultPanel.scrollTop = 0;
  resultCard.hidden = true;
  followBox.hidden = true;
  renderPlaceCard(null);
  emptyState.hidden = false;
  answered = [];
  feedbackQ.innerHTML = "";
  feedbackQ.hidden = $("feedbackQLabel").hidden = true;
  $("feedbackStatus").textContent = "";
}

mainChips.addEventListener("click", (e) => {
  if (!e.target.classList.contains("chip")) return;
  questionInput.value = e.target.textContent;
  updateAskButton();
  if (photo) ask(questionInput.value);
});
$("followChips").addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) ask(e.target.textContent);
});
const FOLLOW_UPS = ["Xây dựng năm nào?", "Kiến trúc có gì đặc biệt?", "Giờ mở cửa và giá vé?", "Lịch sử của nơi này?"];
function renderFollowUps() {
  const asked = new Set(answered.map((a) => a.question));
  const box = $("followChips");
  box.innerHTML = "";
  for (const q of FOLLOW_UPS.filter((x) => !asked.has(x)).slice(0, 3)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    box.appendChild(b);
  }
  followBox.hidden = !box.children.length;
}
questionInput.addEventListener("input", updateAskButton);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!askBtn.disabled) askBtn.click(); }
});
askBtn.addEventListener("click", () => ask(questionInput.value));
$("cancelBtn").addEventListener("click", cancelAsk);

function updateAskButton() {
  const q = questionInput.value.trim();
  askBtn.disabled = busy || preparingPhoto || !(photo && q);
  askBtn.textContent = preparingPhoto ? "Đang chuẩn bị ảnh…" : (busy ? "Đang trả lời…" : "Gửi câu hỏi");
  askHint.textContent = preparingPhoto ? "Chờ ảnh sẵn sàng rồi gửi câu hỏi." : (!photo && q ? "Chưa có ảnh." : "");
}

function cancelAsk() {
  if (activeRequest) { activeRequest.cancelledByUser = true; activeRequest.abort(); }
}
function startElapsed(item) {
  const started = Date.now();
  const tick = () => {
    const s = Math.round((Date.now() - started) / 1000);
    const text = s >= 3 ? `${s} giây` : "";
    $("loadingTime").textContent = text;
    if (item.elapsedEl) item.elapsedEl.textContent = text;
    elapsedTimer = setTimeout(tick, 1000);
  };
  elapsedTimer = setTimeout(tick, 1000);
}
function stopElapsed() {
  clearTimeout(elapsedTimer);
  elapsedTimer = null;
  $("loadingTime").textContent = "";
}

async function ask(question, opts = {}) {
  question = (question || "").trim();
  if (!photo || !question || busy || preparingPhoto) return;
  const originalQuestion = opts.originalQuestion || question;
  const seq = photoSeq;
  const controller = new AbortController();
  activeRequest = controller;
  let timedOut = false;
  const timeout = setTimeout(() => { timedOut = true; controller.abort(); }, REQUEST_TIMEOUT_MS);
  busy = true;
  resultPanel.setAttribute("aria-busy", "true");
  updateAskButton();
  hideError();
  qaHistory.open = false;
  emptyState.hidden = true;
  const waiting = photoId ? "Đang trả lời" : "Đang gửi ảnh và nhận diện";
  const item = newItem(opts.display || question, waiting);
  item.dataset.originalQuestion = originalQuestion;
  item.dataset.shownQuestion = opts.display || question;
  if (!resultCard.hidden) {
    qaLog.prepend(item);
  } else {
    $("loadingText").textContent = waiting;
    if ($("loadingQuestion")) $("loadingQuestion").textContent = opts.display || question;
    loadingState.hidden = false;
  }
  revealAnswer();
  startElapsed(item);

  try {
    let res, data;
    for (let attempt = 0; attempt < 2; attempt++) {
      const usedId = photoId;
      const fd = new FormData();
      if (usedId) fd.append("image_id", usedId); else fd.append("image", photo, "photo.jpg");
      fd.append("question", question);
      res = await fetch(api("/api/answer"), { method: "POST", body: fd, signal: controller.signal });
      data = await res.json().catch(() => ({}));
      if (res.status === 410 && usedId && seq === photoSeq) { photoId = null; continue; }
      break;
    }
    if (seq !== photoSeq) return;
    if (!res.ok) {
      item.remove();
      if (res.status >= 500 && !data.error) setOffline(true);
      showError(data.error || (res.status >= 500
        ? "Máy chủ AI đang tạm ngừng. Hãy thử lại sau ít phút."
        : "Có lỗi xảy ra, hãy thử lại."));
    } else {
      setOffline(false);
      if (data.image_id) photoId = data.image_id;
      render(data, item);
    }
  } catch (e) {
    item.remove();
    if (seq !== photoSeq || controller.cancelledByUser) return;
    if (timedOut) {
      showError("Chờ quá lâu (45 giây). Kiểm tra kết nối rồi gửi lại câu hỏi.");
    } else {
      setOffline(true);
      showError(OPENED_FROM_FILE ? "Không kết nối được máy chủ AI. Hãy chạy python start_ai.py rồi thử lại."
        : "Mất kết nối máy chủ. Trang đang thử kết nối lại; bạn có thể gửi lại câu hỏi sau.");
    }
  } finally {
    clearTimeout(timeout);
    if (activeRequest === controller) {
      activeRequest = null;
      busy = false;
      resultPanel.setAttribute("aria-busy", "false");
      stopElapsed();
      loadingState.hidden = true;
      if (!qaLog.children.length && !qaHistoryList.children.length) emptyState.hidden = false;
      updateAskButton();
      if (controller.cancelledByUser) askHint.textContent = "Đã hủy. Bạn có thể gửi lại câu hỏi.";
    }
  }
}

function newItem(shownQuestion, waiting = "Đang trả lời") {
  const item = document.createElement("div");
  item.className = "qa-item";
  const q = document.createElement("div");
  q.className = "qa-q";
  q.textContent = shownQuestion;
  const a = document.createElement("p");
  a.className = "qa-a qa-pending";
  const label = document.createElement("span");
  label.textContent = waiting;
  const dots = document.createElement("span");
  dots.className = "dots";
  const elapsed = document.createElement("span");
  elapsed.className = "elapsed";
  item.elapsedEl = elapsed;
  a.append(label, dots, elapsed);
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "link-btn qa-cancel";
  cancel.textContent = "Huỷ";
  cancel.addEventListener("click", cancelAsk);
  item.cancelEl = cancel;
  item.append(q, a, cancel);
  return item;
}

const ABBR_END = /(?:^|[\s(])(?:TP|Tp|Q|P|TS|ThS|GS|PGS|St|Dr|Mr|Mrs|Ms|No|vd)\.$/;
function splitSentences(text) {
  const parts = [];
  const re = /[.!?…]+\s+/g;
  let start = 0, m;
  while ((m = re.exec(text))) {
    const end = m.index + m[0].length;
    const next = text.charAt(end);
    const capital = /[0-9"“(]/.test(next) || (next.toUpperCase() === next && next.toLowerCase() !== next);
    if (!capital || ABBR_END.test(text.slice(start, m.index + 1))) continue;
    parts.push(text.slice(start, end).trim());
    start = end;
  }
  parts.push(text.slice(start).trim());
  return parts.filter(Boolean);
}
const HIGHLIGHT = /\d{1,3}(?:[.,]\d{3})+\s?(?:đồng|đ|VNĐ|VND)|\d+\s?(?:đồng|đ)(?![a-zà-ỹ])|\d{1,2}(?::|h)\d{2}(?:\s?[–-]\s?\d{1,2}(?::|h)\d{2})?|\d{1,2}h(?:\s?[–-]\s?\d{1,2}h)?(?![a-zà-ỹ0-9])/g;
function formatAnswer(text) {
  return String(text || "").split("\n").map((p) => (p.length > 160 ? splitSentences(p).join("\n") : p)).join("\n");
}
function fillAnswer(el, text) {
  el.textContent = "";
  const t = formatAnswer(text);
  const add = (tag, s) => { const n = document.createElement(tag); n.textContent = s; el.appendChild(n); };
  let last = 0, m;
  HIGHLIGHT.lastIndex = 0;
  while ((m = HIGHLIGHT.exec(t))) {
    if (m.index > last) add("span", t.slice(last, m.index));
    add("b", m[0]);
    last = m.index + m[0].length;
  }
  if (last < t.length) add("span", t.slice(last));
  prepareAnswer(el.closest(".qa-item"));
}

function prepareAnswer(item) {
  if (!item) return;
  const answer = item.querySelector(".qa-a");
  if (!answer) return;
  answer.classList.add("qa-collapsible");
  if (!item.answerToggle) {
    answer.id = `qa-answer-${++answerSerial}`;
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "link-btn qa-more";
    toggle.textContent = "Xem thêm";
    toggle.hidden = true;
    toggle.setAttribute("aria-controls", answer.id);
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      const expanded = !answer.classList.contains("qa-expanded");
      if (expanded) answer.classList.add("qa-expanded"); else answer.classList.remove("qa-expanded");
      toggle.textContent = expanded ? "Thu gọn" : "Xem thêm";
      toggle.setAttribute("aria-expanded", String(expanded));
      if (!expanded) item.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    item.answerToggle = toggle;
    item.appendChild(toggle);
  }
  if (answerObserver) answerObserver.observe(answer);
  refreshAnswerToggle(answer);
}

function refreshAnswerToggle(answer) {
  const item = answer.closest(".qa-item");
  if (!item || !item.answerToggle || !answer.clientHeight || typeof getComputedStyle !== "function") return;
  const lineHeight = parseFloat(getComputedStyle(answer).lineHeight);
  const long = answer.scrollHeight > Math.ceil(lineHeight * 7) + 1;
  item.answerToggle.hidden = !long;
  if (!long) {
    answer.classList.remove("qa-expanded");
    item.answerToggle.textContent = "Xem thêm";
    item.answerToggle.setAttribute("aria-expanded", "false");
  }
}

function presentAnswer(item) {
  for (const previous of Array.from(qaLog.children)) {
    if (previous === item) continue;
    const entry = document.createElement("details");
    entry.className = "qa-history-entry";
    entry.open = false;
    const summary = document.createElement("summary");
    summary.textContent = previous.dataset.shownQuestion || previous.querySelector(".qa-q").textContent;
    entry.append(summary, previous);
    entry.addEventListener("toggle", () => {
      if (entry.open) refreshAnswerToggle(previous.querySelector(".qa-a"));
    });
    qaHistoryList.prepend(entry);
  }
  if (qaLog.firstElementChild !== item) qaLog.prepend(item);
  qaHistoryCount.textContent = String(qaHistoryList.children.length);
  qaHistory.hidden = !qaHistoryList.children.length;
  qaHistory.open = false;
  prepareAnswer(item);
}

function revealAnswer() {
  if (isWide()) {
    const top = resultPanel.getBoundingClientRect().top;
    if (top < 0 || top > innerHeight - 160) resultPanel.scrollIntoView({ behavior: "instant", block: "start" });
  } else {
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function addSource(item, data) {
  const link = sourceLink(data);
  const note = data.answer_source === "verified_practical_kb" && !link
    ? "Thông tin chung theo loại địa điểm, chưa có nguồn chính thức"
    : sourceNote(data.answer_source);
  if (!note && !link) return;
  const n = document.createElement("div");
  n.className = "qa-note";
  if (!link) {
    n.textContent = note;
  } else {
    const lead = document.createElement("span");
    lead.textContent = "Nguồn: ";
    const a = document.createElement("a");
    a.href = link.href;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = link.text;
    n.append(lead, a);
  }
  item.appendChild(n);
}

function setFeedbackOpen(open) {
  $("feedbackForm").hidden = !open;
  $("feedbackToggle").setAttribute("aria-expanded", String(open));
  if (open) $("feedbackText").focus(); else $("feedbackToggle").focus();
}
$("feedbackToggle").addEventListener("click", () => setFeedbackOpen($("feedbackForm").hidden));
$("feedbackClose").addEventListener("click", () => setFeedbackOpen(false));
$("feedbackForm").addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !e.isComposing) {
    e.preventDefault();
    setFeedbackOpen(false);
  }
});
function rememberAnswer(data, item, answerText) {
  const entry = {
    question: item.dataset.shownQuestion || item.dataset.originalQuestion || data.question || "",
    answer: answerText,
    landmark: data.landmark || "",
    answer_source: data.answer_source || "",
    known: Boolean(data.known),
  };
  answered.push(entry);
  item.answerRecord = entry;
  const shown = answered[answered.length - 1].question;
  const opt = document.createElement("option");
  opt.value = String(answered.length - 1);
  opt.textContent = shown.length > 70 ? shown.slice(0, 67) + "…" : shown;
  feedbackQ.prepend(opt);
  feedbackQ.value = opt.value;
  feedbackQ.hidden = $("feedbackQLabel").hidden = false;
}
$("feedbackForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const status = $("feedbackStatus"), btn = $("feedbackBtn");
  const entry = answered.length ? answered[Number(feedbackQ.value)] : null;
  const comment = $("feedbackText").value.trim();
  if (!entry && !comment) { status.textContent = "Hãy ghi nội dung góp ý."; return; }
  const fd = new FormData();
  if (entry) {
    fd.append("question", entry.question);
    fd.append("answer", entry.answer);
    fd.append("landmark", entry.landmark);
    fd.append("answer_source", entry.answer_source);
    fd.append("known", String(entry.known));
  }
  fd.append("comment", comment);
  btn.disabled = true;
  status.textContent = "Đang gửi…";
  fetch(api("/api/feedback"), { method: "POST", body: fd })
    .then((r) => r.json().catch(() => ({})).then((d) => { if (!r.ok) throw new Error(d.error || ""); }))
    .then(() => { status.textContent = "Đã nhận góp ý, cảm ơn bạn."; $("feedbackText").value = ""; })
    .catch((err) => { status.textContent = (err && err.message) || "Chưa gửi được, hãy thử lại."; })
    .finally(() => { btn.disabled = false; });
});

const SAFE_MAPS = /^https:\/\/www\.google\.com\/maps\//;
function renderPlaceCard(card) {
  const box = $("placeCard");
  box.innerHTML = "";
  box.hidden = !card;
  if (!card) return;
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const mapLink = (cls, text, url) => {
    const a = el("a", cls, text);
    a.href = SAFE_MAPS.test(url || "") ? url : "#";
    a.target = "_blank";
    a.rel = "noopener";
    return a;
  };
  box.appendChild(el("div", "block-label", "Về nơi này"));
  if (card.summary) box.appendChild(el("p", "place-summary", card.summary));
  const facts = el("div", "place-facts");
  const fact = (label, value, question) => {
    const f = el("div", "fact");
    f.appendChild(el("span", "fact-label", label));
    if (value) {
      f.appendChild(el("span", "fact-value", value));
    } else {
      const b = el("button", "link-btn", "Xem chi tiết");
      b.type = "button";
      b.addEventListener("click", () => ask(question));
      f.appendChild(b);
    }
    facts.appendChild(f);
  };
  if (card.ticket || card.has_ticket_info) fact("Vé vào cửa", card.ticket, "Giá vé bao nhiêu?");
  if (card.hours || card.has_hours_info) fact("Giờ mở cửa", card.hours, "Giờ mở cửa?");
  if (facts.children.length) box.appendChild(facts);
  const row = el("div", "place-actions");
  row.appendChild(mapLink("map-link", "Chỉ đường", card.maps_url));
  if (Array.isArray(card.nearby) && card.nearby.length) {
    const near = el("span", "nearby");
    near.appendChild(el("span", "nearby-label", `Cùng ${card.district || "khu vực"}:`));
    for (const p of card.nearby) near.appendChild(mapLink("", p.name, p.maps_url));
    row.appendChild(near);
  }
  box.appendChild(row);
}

function render(data, item) {
  const known = Boolean(data.known);
  emptyState.hidden = true;
  resultCard.hidden = false;
  resultPanel.classList.add("has-results");
  if (item.cancelEl) item.cancelEl.remove();
  const originalQuestion = item.dataset.originalQuestion || data.question || "Đây là đâu?";
  const card = known && data.place_card ? data.place_card : null;
  renderPlaceCard(card);
  if (known) {
    placeName.textContent = data.landmark;
    placeMeta.textContent = [data.district, (card && card.type) || data.category_group].filter(Boolean).join(", ");
  } else {
    placeName.textContent = data.open_world_resolved && data.landmark ? `Có thể là: ${data.landmark}` : "Chưa nhận ra nơi này";
    placeMeta.textContent = data.open_world_resolved && data.landmark ? "Ngoài danh sách địa danh của hệ thống" : "";
  }
  followBox.hidden = !known;

  const a = item.querySelector(".qa-a");
  a.classList.remove("qa-pending");

  let answerText;
  if (known) {
    answerText = data.answer || "Chưa có câu trả lời cho câu hỏi này.";
    fillAnswer(a, answerText);
    addSource(item, data);
  } else {
    answerText = data.open_world_resolved ? data.answer
      : "Chưa xác định được địa danh trong ảnh.";
    fillAnswer(a, answerText);
    if (data.open_world_resolved) addSource(item, data);
    const n = Number.isInteger(data.suggestion_count) ? data.suggestion_count : 5;
    const cands = Array.isArray(data.top3) ? data.top3.slice(0, n) : [];
    if (cands.length) {
      const label = document.createElement("div");
      label.className = "qa-note";
      label.textContent = "Có thể là một trong các nơi sau. Bấm vào tên để hỏi lại:";
      const box = document.createElement("div");
      box.className = "chips";
      for (const c of cands) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip chip-suggest";
        b.textContent = c.landmark;
        b.addEventListener("click", () => ask(`${c.landmark} — ${originalQuestion}`,
          { originalQuestion, display: `${originalQuestion} (${c.landmark})` }));
        box.appendChild(b);
      }
      item.append(label, box);
    }
    const tip = document.createElement("div");
    tip.className = "qa-tip";
    const tipText = document.createElement("span");
    tipText.textContent = "Thử ảnh rõ mặt tiền, ít bị che khuất, hoặc xem các địa danh được hỗ trợ. ";
    const listBtn = document.createElement("button");
    listBtn.type = "button";
    listBtn.className = "link-btn";
    listBtn.textContent = "Xem danh sách địa danh";
    listBtn.addEventListener("click", () => showPlaceList(tip, listBtn));
    tip.append(tipText, listBtn);
    item.appendChild(tip);
    if (data.open_world_pending) describe(a, data);
  }
  rememberAnswer(data, item, answerText);
  if (known) renderFollowUps();
  presentAnswer(item);
  revealAnswer();
}

async function describe(answerEl, first) {
  const seq = photoSeq;
  const controller = new AbortController();
  pendingDescriptions.add(controller);
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const fd = new FormData();
  if (photoId) fd.append("image_id", photoId); else fd.append("image", photo, "photo.jpg");
  fd.append("question", first.question || "");
  try {
    const res = await fetch(api("/api/describe"), { method: "POST", body: fd, signal: controller.signal });
    const d = await res.json();
    if (seq !== photoSeq || !answerEl.isConnected || !res.ok || !d.answer) return;
    fillAnswer(answerEl, d.answer);
    const item = answerEl.closest(".qa-item");
    if (item && item.answerRecord) {
      item.answerRecord.answer = d.answer;
      item.answerRecord.landmark = d.landmark || item.answerRecord.landmark;
      item.answerRecord.answer_source = d.answer_source || item.answerRecord.answer_source;
    }
    if (d.open_world_resolved && d.landmark && followBox.hidden
        && qaLog.firstElementChild === item) {
      placeName.textContent = `Có thể là: ${d.landmark}`;
      placeMeta.textContent = "Ngoài danh sách địa danh của hệ thống";
    }
    if (item && d.open_world_resolved && !first.open_world_resolved) addSource(item, d);
  } catch (e) { }
  finally { clearTimeout(timeout); pendingDescriptions.delete(controller); }
}

const showAllPlaces = $("showAllPlaces");
showAllPlaces.addEventListener("click", () => showPlaceList($("introText"), showAllPlaces));
async function showPlaceList(tip, btn) {
  btn.disabled = true;
  const ul = document.createElement("ul");
  ul.className = "place-list";
  try {
    const res = await fetch(api("/api/landmarks"));
    const d = await res.json();
    if (!res.ok || !Array.isArray(d.landmarks)) throw new Error();
    for (const p of d.landmarks) {
      const li = document.createElement("li");
      li.textContent = p.district ? `${p.name} (${p.district})` : p.name;
      ul.appendChild(li);
    }
    btn.hidden = true;
  } catch (e) {
    const li = document.createElement("li");
    li.textContent = "Chưa tải được danh sách. Kiểm tra kết nối rồi bấm lại.";
    ul.appendChild(li);
    btn.disabled = false;
  }
  const old = tip.querySelector(".place-list");
  if (old) old.remove();
  tip.appendChild(ul);
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = false;
  errorBox.scrollIntoView({ behavior: "instant", block: "nearest" });
}
function hideError() {
  errorBox.hidden = true;
}

