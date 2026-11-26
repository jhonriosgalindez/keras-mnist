const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const canvasHint = document.getElementById("canvas-hint");
const brushSizeInput = document.getElementById("brush-size");
const brushValue = document.getElementById("brush-value");
const autoPredictToggle = document.getElementById("auto-predict");
const clearBtn = document.getElementById("clear-btn");
const undoBtn = document.getElementById("undo-btn");
const fileInput = document.getElementById("file-input");

const predictedDigitEl = document.getElementById("predicted-digit");
const confidenceTextEl = document.getElementById("confidence-text");
const latencyBadgeEl = document.getElementById("latency-badge");
const processedPreviewEl = document.getElementById("processed-preview");
const probBarsEl = document.getElementById("prob-bars");

let isDrawing = false;
let strokeHistory = [];
let predictTimer = null;

function initCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Number(brushSizeInput.value);
}

function buildProbabilityBars() {
  probBarsEl.innerHTML = "";
  for (let i = 0; i < 10; i++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.dataset.digit = String(i);
    row.innerHTML = `
      <span class="prob-digit">${i}</span>
      <div class="prob-track"><div class="prob-fill"></div></div>
      <span class="prob-pct">0.0%</span>
    `;
    probBarsEl.appendChild(row);
  }
}

function saveSnapshot() {
  strokeHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  if (strokeHistory.length > 20) strokeHistory.shift();
}

function getPointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
  };
}

function startDrawing(e) {
  e.preventDefault();
  saveSnapshot();
  isDrawing = true;
  canvasHint.classList.add("hidden");
  const pos = getPointerPos(e);
  ctx.lineWidth = Number(brushSizeInput.value);
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
  ctx.lineTo(pos.x + 0.01, pos.y + 0.01);
  ctx.stroke();
}

function draw(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const pos = getPointerPos(e);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
}

function stopDrawing() {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.closePath();
  if (autoPredictToggle.checked) {
    schedulePredict();
  }
}

function schedulePredict() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(predictCanvas, 120);
}

function resetPredictionUI() {
  predictedDigitEl.textContent = "—";
  confidenceTextEl.textContent = "Esperando trazo";
  latencyBadgeEl.textContent = "— ms";
  processedPreviewEl.removeAttribute("src");
  updateProbabilityBars(new Array(10).fill(0), null);
}

function updateProbabilityBars(probabilities, activeDigit) {
  const rows = probBarsEl.querySelectorAll(".prob-row");
  rows.forEach((row, idx) => {
    const prob = probabilities[idx] ?? 0;
    const pct = (prob * 100).toFixed(1);
    row.classList.toggle("active", idx === activeDigit);
    row.querySelector(".prob-fill").style.width = `${pct}%`;
    row.querySelector(".prob-pct").textContent = `${pct}%`;
  });
}

function renderResult(data) {
  latencyBadgeEl.textContent = `${data.latency_ms} ms`;
  if (data.processed_preview) {
    processedPreviewEl.src = data.processed_preview;
  }
  if (data.is_blank || data.digit === null) {
    predictedDigitEl.textContent = "—";
    confidenceTextEl.textContent = "Lienzo vacío";
    updateProbabilityBars(new Array(10).fill(0), null);
    return;
  }

  predictedDigitEl.textContent = String(data.digit);
  confidenceTextEl.textContent = `Confianza: ${(data.confidence * 100).toFixed(1)}%`;
  updateProbabilityBars(data.probabilities, data.digit);
}

async function predictCanvas() {
  const dataUrl = canvas.toDataURL("image/png");
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    if (!res.ok) throw new Error("Prediction failed");
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    confidenceTextEl.textContent = "Error al predecir";
    console.error(err);
  }
}

async function handleFileUpload(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  try {
    const res = await fetch("/api/predict-file", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) throw new Error("Upload prediction failed");
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    confidenceTextEl.textContent = "Imagen no válida";
    console.error(err);
  }
}

async function loadMetrics() {
  try {
    const metricsRes = await fetch("/api/metrics");
    if (!metricsRes.ok) return;
    const m = await metricsRes.json();
    document.getElementById("model-name").textContent = m.model_name;
    document.getElementById("metric-test-acc").textContent = `${(m.test_accuracy * 100).toFixed(2)}%`;
    document.getElementById("metric-val-acc").textContent = `${(m.val_accuracy * 100).toFixed(2)}%`;
    document.getElementById("metric-test-loss").textContent = m.test_loss.toFixed(4);
    document.getElementById("metric-params").textContent = m.parameters.toLocaleString("es-ES");
  } catch (err) {
    console.error("Failed to load metrics", err);
  }
}

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", draw);
window.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

brushSizeInput.addEventListener("input", () => {
  brushValue.textContent = brushSizeInput.value;
});

clearBtn.addEventListener("click", () => {
  strokeHistory = [];
  initCanvas();
  canvasHint.classList.remove("hidden");
  resetPredictionUI();
});

undoBtn.addEventListener("click", () => {
  if (strokeHistory.length === 0) return;
  const previous = strokeHistory.pop();
  ctx.putImageData(previous, 0, 0);
  if (autoPredictToggle.checked) schedulePredict();
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  handleFileUpload(file);
  fileInput.value = "";
});

initCanvas();
buildProbabilityBars();
resetPredictionUI();
loadMetrics();
