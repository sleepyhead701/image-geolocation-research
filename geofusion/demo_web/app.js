const $ = (id) => document.getElementById(id);
const steps = [
  ["BƯỚC 01 · QUAN SÁT", "Bạn đoán đây là đâu?", "Nhìn đường, cây cối, nhà cửa và địa hình. Nhãn đúng sẽ xuất hiện ở cuối ca."],
  ["BƯỚC 02 · ẢNH CỤC BỘ", "Mô hình xem thêm bốn vùng ảnh", "Đây là bốn crop cố định, chồng lấn nhau. Chúng không biểu diễn vùng chú ý của mô hình."],
  ["BƯỚC 03 · TOÀN CẢNH", "Top‑5 từ ảnh toàn cảnh", "StreetCLIP xếp hạng 124 quốc gia bằng ảnh đã che giao diện GeoGuessr."],
  ["BƯỚC 04 · RERANK", "Bốn crop thay đổi thứ hạng ra sao?", "Điểm cục bộ chỉ sắp lại năm ứng viên mà bước toàn cảnh đã chọn."],
  ["BƯỚC 05 · ĐÁP ÁN", "So với quốc gia thật", "Nhãn đúng lấy từ manifest của tập test. Cùng nhìn lại mô hình đã đoán đúng hay sai."],
];
const uploadSteps = [
  ["BƯỚC 01 · ẢNH CỦA BẠN", "Kiểm tra ảnh trước khi chạy", "Chọn đúng ảnh đường phố rồi bấm “Chạy mô hình”."],
  ["BƯỚC 02 · ẢNH CỤC BỘ", "Bốn vùng ảnh được so sánh", "Các crop là bốn vùng cố định, chồng lấn nhau; chúng không phải bản đồ chú ý."],
  ["BƯỚC 03 · TOÀN CẢNH", "Top‑5 từ ảnh toàn cảnh", "StreetCLIP xếp hạng 124 quốc gia từ ảnh đã chọn."],
  ["BƯỚC 04 · RERANK", "Top‑5 sau reranking", "Điểm từ bốn crop sắp lại năm ứng viên của bước toàn cảnh."],
];
const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxUploadBytes = 12 * 1024 * 1024;

let appState = null;
let currentId = null;
let step = 0;
let busy = false;
let errorMessage = "";
let uploaded = {file: null, url: null, crops: [], prediction: null};

function isUpload() { return currentId === "upload"; }

function currentCase() {
  if (isUpload()) return uploaded.file ? {id: "upload", prediction: uploaded.prediction, label: null} : null;
  return appState?.cases.find((item) => item.id === currentId) || appState?.cases[0];
}

function makeRankList(element, rows, truth) {
  element.replaceChildren();
  element.classList.remove("locked");
  if (!rows) {
    element.classList.add("locked");
    element.textContent = appState.model_ready ? "Bấm “Chạy mô hình” để xem" : "Cần nạp checkpoint để xem";
    return;
  }
  rows.forEach((row, index) => {
    const line = document.createElement("div");
    line.className = "rank-row";
    const rank = document.createElement("span");
    rank.className = "rank-number";
    rank.textContent = String(index + 1).padStart(2, "0");
    const country = document.createElement("span");
    country.textContent = row.country;
    if (truth && row.country === truth) country.style.fontWeight = "800";
    const score = document.createElement("span");
    score.className = "rank-score";
    score.textContent = Number(row.score).toFixed(2);
    line.append(rank, country, score);
    element.append(line);
  });
}

function renderCases() {
  const list = $("case-list");
  list.replaceChildren();
  appState.cases.forEach((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "case-button" + (item.id === currentId ? " active" : "");
    button.textContent = `Ca ${String(index + 1).padStart(2, "0")}`;
    button.disabled = busy;
    button.addEventListener("click", () => { currentId = item.id; step = 0; errorMessage = ""; render(); });
    list.append(button);
  });
  $("upload-button").classList.toggle("active", isUpload());
  $("upload-button").disabled = busy;
}

function render() {
  if (!appState?.cases.length) return;
  const item = currentCase();
  if (!item) return;
  currentId = item.id;
  const uploadMode = isUpload();
  const index = appState.cases.findIndex((caseItem) => caseItem.id === item.id);
  const prediction = item.prediction;
  const [label, title, description] = (uploadMode ? uploadSteps : steps)[step];

  $("case-count").textContent = String(appState.cases.length).padStart(2, "0");
  $("stage-counter").textContent = uploadMode ? "Ảnh của bạn" :
    `Ca ${String(index + 1).padStart(2, "0")} / ${String(appState.cases.length).padStart(2, "0")}`;
  $("step-label").textContent = label;
  $("step-title").textContent = title;
  $("step-description").textContent = uploadMode && step === 0 ?
    `${uploaded.file.name} · Bấm “Chạy mô hình” khi bạn đã kiểm tra ảnh.` : description;
  const mainSource = uploadMode ? uploaded.url : `/api/view/${item.id}/masked`;
  if ($("main-image").getAttribute("src") !== mainSource) $("main-image").src = mainSource;
  $("main-image").alt = uploadMode ? "Ảnh đường phố bạn đã chọn" : "Ảnh đường phố đã che giao diện GeoGuessr";
  $("crop-grid").classList.toggle("hidden", step !== 1 && step !== 3);
  $("crop-grid").querySelectorAll("img").forEach((image, crop) => {
    const source = uploadMode ? uploaded.crops[crop] : `/api/view/${item.id}/crop${crop}`;
    if (image.getAttribute("src") !== source) image.src = source;
  });

  const global = $("global-results");
  const final = $("final-results");
  $("results").classList.toggle("hidden", step < 2);
  $("results").classList.toggle("single", step === 2);
  $("global-card").classList.toggle("hidden", step < 2);
  $("final-card").classList.toggle("hidden", step < 3);
  if (step >= 2) makeRankList(global, prediction?.global_predictions, !uploadMode && step >= 4 ? item.label : null);
  if (step >= 3) makeRankList(final, prediction?.predictions, !uploadMode && step >= 4 ? item.label : null);

  const answer = $("answer-card");
  answer.classList.toggle("hidden", uploadMode || step < 4);
  const wrong = !uploadMode && step >= 4 && prediction && prediction.predictions[0].country !== item.label;
  answer.classList.toggle("wrong", !!wrong);
  answer.querySelector("strong").textContent = !uploadMode && step >= 4 ? item.label : "";
  answer.querySelector("small").textContent = uploadMode ? "" : !prediction ? "Chạy mô hình để so sánh" : wrong ?
    `Mô hình chọn ${prediction.predictions[0].country} · dự đoán sai` : "Top‑1 của mô hình trùng nhãn đúng";

  const feedback = $("feedback");
  if (errorMessage) { feedback.className = "feedback error"; feedback.textContent = errorMessage; }
  else if (busy) { feedback.className = "feedback"; feedback.textContent = "Đang suy luận trên ảnh thật…"; }
  else if (step >= 2 && !prediction) { feedback.className = "feedback"; feedback.textContent = appState.model_ready ?
    "Chưa có kết quả. Bấm “Chạy mô hình”." : "Cần khởi động ứng dụng với checkpoint để tính kết quả."; }
  else feedback.classList.add("hidden");

  $("run-button").classList.toggle("hidden", !uploadMode && !!prediction);
  $("run-button").disabled = !appState.model_ready || busy || (uploadMode && !uploaded.file);
  $("run-button").textContent = busy ? "Đang suy luận…" : "Chạy mô hình";
  $("change-image-button").classList.toggle("hidden", !uploadMode);
  $("change-image-button").disabled = busy;
  $("back-button").disabled = step === 0 || busy;
  $("next-button").disabled = busy;
  $("next-button").innerHTML = uploadMode && step === 3 ? "Về ca mẫu <span>→</span>" :
    !uploadMode && step === 4 ? "Ca tiếp theo <span>→</span>" : "Tiếp theo <span>→</span>";
  $("progress-fill").style.width = `${(step + 1) * (uploadMode ? 25 : 20)}%`;
  $("step-dots").querySelectorAll("span").forEach((dot, dotIndex) => {
    dot.classList.toggle("active", dotIndex <= step);
    dot.classList.toggle("hidden", uploadMode && dotIndex === 4);
  });
  $("footer-note").textContent = uploadMode ?
    "Ảnh của bạn · Điểm xếp hạng là logit, không phải xác suất" :
    "Dữ liệu: GeoGuessr Images (50K) · Điểm xếp hạng là logit, không phải xác suất";
  renderCases();
}

async function runPrediction() {
  if (busy || !currentCase()) return;
  const uploadMode = isUpload();
  const id = currentCase().id;
  busy = true;
  errorMessage = "";
  render();
  try {
    const response = await fetch(uploadMode ? "/api/predict/upload" : `/api/predict/${id}`,
      uploadMode ? {method: "POST", body: uploaded.file} : {method: "POST"});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Không chạy được mô hình");
    if (uploadMode) uploaded.prediction = payload.prediction;
    else {
      appState = payload.state;
      currentId = appState.cases.some((item) => item.id === id) ? id : appState.cases[0]?.id;
    }
    step = 2;
  } catch (error) {
    errorMessage = error.message;
  } finally {
    busy = false;
    render();
  }
}

async function selectUpload(file) {
  if (!file) return;
  if (!allowedTypes.has(file.type)) { errorMessage = "Chỉ nhận ảnh JPEG, PNG hoặc WebP."; render(); return; }
  if (file.size > maxUploadBytes) { errorMessage = "Ảnh vượt quá giới hạn 12 MB."; render(); return; }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const width = image.naturalWidth, height = image.naturalHeight;
    if (Math.min(width, height) < 32 || Math.max(width, height) > 10000 || width * height > 20000000)
      throw new Error("Kích thước ảnh không hợp lệ hoặc quá lớn.");
    const crops = [];
    for (const y of [0, .35]) for (const x of [0, .35]) {
      const sourceWidth = width * .65, sourceHeight = height * .65;
      const scale = Math.min(1, 480 / sourceWidth, 260 / sourceHeight);
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(sourceWidth * scale));
      canvas.height = Math.max(1, Math.round(sourceHeight * scale));
      canvas.getContext("2d").drawImage(image, width * x, height * y,
        sourceWidth, sourceHeight, 0, 0, canvas.width, canvas.height);
      crops.push(canvas.toDataURL("image/jpeg", .84));
    }
    if (uploaded.url) URL.revokeObjectURL(uploaded.url);
    uploaded = {file, url, crops, prediction: null};
    currentId = "upload";
    step = 0;
    errorMessage = "";
    render();
  } catch (error) {
    URL.revokeObjectURL(url);
    errorMessage = error.message || "Không đọc được ảnh.";
    render();
  }
}

$("run-button").addEventListener("click", runPrediction);
$("upload-button").addEventListener("click", () => {
  if (busy) return;
  if (uploaded.file) { currentId = "upload"; step = 0; errorMessage = ""; render(); }
  else $("upload-input").click();
});
$("change-image-button").addEventListener("click", () => { if (!busy) $("upload-input").click(); });
$("upload-input").addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  selectUpload(file);
});
$("next-button").addEventListener("click", () => {
  if (busy) return;
  errorMessage = "";
  if (step < (isUpload() ? 3 : 4)) step += 1;
  else if (isUpload()) { currentId = appState.cases[0].id; step = 0; }
  else {
    const next = (appState.cases.findIndex((item) => item.id === currentId) + 1) % appState.cases.length;
    currentId = appState.cases[next].id;
    step = 0;
  }
  render();
});
$("back-button").addEventListener("click", () => { if (step > 0) { step -= 1; errorMessage = ""; render(); } });
$("fullscreen").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "ArrowRight") $("next-button").click();
  if (event.key === "ArrowLeft") $("back-button").click();
});

fetch("/api/state").then((response) => response.json()).then((value) => {
  appState = value;
  currentId = appState.cases[0]?.id;
  render();
}).catch((error) => {
  $("feedback").className = "feedback error";
  $("feedback").textContent = `Không kết nối được ứng dụng: ${error.message}`;
});
