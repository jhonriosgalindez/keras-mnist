const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const guideOverlay = document.getElementById("guide-overlay");
const guideToggle = document.getElementById("guide-toggle");
const targetDigitEl = document.getElementById("target-digit");
const digitNav = document.getElementById("digit-nav");
const starsCountEl = document.getElementById("stars-count");
const progressTextEl = document.getElementById("progress-text");

const clearBtn = document.getElementById("clear-btn");
const checkBtn = document.getElementById("check-btn");
const nextBtn = document.getElementById("next-btn");
const resetProgressBtn = document.getElementById("reset-progress-btn");

const feedbackBox = document.getElementById("feedback-box");
const feedbackIcon = document.getElementById("feedback-icon");
const feedbackTitle = document.getElementById("feedback-title");
const feedbackMsg = document.getElementById("feedback-msg");

const STORAGE_KEY = "mnist_edu_completed";
const PASS_CONFIDENCE = 0.7;

let currentDigit = 0;
let isDrawing = false;
let completedDigits = new Set(loadProgress());

function loadProgress() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveProgress() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify([...completedDigits]));
  } catch {
    // Ignore storage quota errors
  }
}

function initCanvas() {
  // Transparent canvas so the HTML guide underneath stays visible without polluting the exported PNG
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 22;
}

function exportCanvasForModel() {
  // Composite white strokes onto an opaque black canvas before sending to /api/predict
  const offscreen = document.createElement("canvas");
  offscreen.width = canvas.width;
  offscreen.height = canvas.height;
  const octx = offscreen.getContext("2d");
  octx.fillStyle = "#000000";
  octx.fillRect(0, 0, offscreen.width, offscreen.height);
  octx.drawImage(canvas, 0, 0);
  return offscreen.toDataURL("image/png");
}

function renderDigitNav() {
  digitNav.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "digit-pill";
    if (d === currentDigit) btn.classList.add("active");
    if (completedDigits.has(d)) btn.classList.add("done");
    btn.textContent = String(d);
    btn.addEventListener("click", () => selectDigit(d));
    digitNav.appendChild(btn);
  }
  starsCountEl.textContent = String(completedDigits.size);
  progressTextEl.textContent = `${completedDigits.size} de 10 números completados`;
}

function setNeutralFeedback() {
  feedbackBox.className = "feedback-box";
  feedbackIcon.textContent = "✎";
  feedbackTitle.textContent = "Tu turno";
  feedbackMsg.innerHTML =
    "Sigue la guía o dibuja el número libremente y presiona <strong>Comprobar</strong>.";
}

function selectDigit(digit) {
  currentDigit = digit;
  targetDigitEl.textContent = String(digit);
  guideOverlay.textContent = String(digit);
  initCanvas();
  renderDigitNav();
  setNeutralFeedback();
}

function getPointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) * canvas.width) / rect.width,
    y: ((e.clientY - rect.top) * canvas.height) / rect.height,
  };
}

function startDrawing(e) {
  e.preventDefault();
  isDrawing = true;
  const pos = getPointerPos(e);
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
}

async function checkDrawing() {
  checkBtn.disabled = true;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: exportCanvasForModel() }),
    });
    if (!res.ok) throw new Error("Prediction failed");
    const data = await res.json();

    if (data.is_blank || data.digit === null) {
      feedbackBox.className = "feedback-box retry";
      feedbackIcon.textContent = "!";
      feedbackTitle.textContent = "Lienzo vacío";
      feedbackMsg.textContent = `Primero dibuja el número ${currentDigit}.`;
      return;
    }

    if (data.digit === currentDigit && data.confidence >= PASS_CONFIDENCE) {
      completedDigits.add(currentDigit);
      saveProgress();
      renderDigitNav();
      feedbackBox.className = "feedback-box success";
      feedbackIcon.textContent = "✓";
      feedbackTitle.textContent = "¡Excelente!";
      feedbackMsg.textContent = `Dibujaste un ${currentDigit} muy claro (${Math.round(
        data.confidence * 100
      )}% de seguridad).`;
    } else if (data.digit === currentDigit) {
      feedbackBox.className = "feedback-box retry";
      feedbackIcon.textContent = "↻";
      feedbackTitle.textContent = "¡Casi lo tienes!";
      feedbackMsg.textContent = `Se reconoce como un ${currentDigit}, pero intenta hacerlo un poco más firme.`;
    } else {
      feedbackBox.className = "feedback-box retry";
      feedbackIcon.textContent = "↻";
      feedbackTitle.textContent = "Inténtalo de nuevo";
      feedbackMsg.textContent = `Tu trazo se parece al número ${data.digit}. Borra y vuelve a intentar el ${currentDigit}.`;
    }
  } catch {
    feedbackBox.className = "feedback-box retry";
    feedbackIcon.textContent = "!";
    feedbackTitle.textContent = "Sin conexión";
    feedbackMsg.textContent = "No se pudo validar el trazo. Revisa que el servidor esté activo.";
  } finally {
    checkBtn.disabled = false;
  }
}

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", draw);
window.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

guideToggle.addEventListener("change", () => {
  guideOverlay.classList.toggle("hidden", !guideToggle.checked);
});

clearBtn.addEventListener("click", () => {
  initCanvas();
  setNeutralFeedback();
});

checkBtn.addEventListener("click", checkDrawing);

nextBtn.addEventListener("click", () => {
  selectDigit((currentDigit + 1) % 10);
});

resetProgressBtn.addEventListener("click", () => {
  completedDigits.clear();
  saveProgress();
  renderDigitNav();
});

selectDigit(0);
