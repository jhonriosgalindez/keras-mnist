const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const canvasHint = document.getElementById("canvas-hint");
const problemTextEl = document.getElementById("problem-text");

const correctCountEl = document.getElementById("correct-count");
const streakCountEl = document.getElementById("streak-count");
const attemptsTextEl = document.getElementById("attempts-text");

const opGroup = document.getElementById("op-group");
const levelGroup = document.getElementById("level-group");

const undoBtn = document.getElementById("undo-btn");
const clearBtn = document.getElementById("clear-btn");
const checkBtn = document.getElementById("check-btn");
const nextBtn = document.getElementById("next-btn");
const resetStatsBtn = document.getElementById("reset-stats-btn");

const feedbackBox = document.getElementById("feedback-box");
const feedbackIcon = document.getElementById("feedback-icon");
const feedbackTitle = document.getElementById("feedback-title");
const feedbackMsg = document.getElementById("feedback-msg");
const previewsSection = document.getElementById("previews-section");
const digitPreviewsEl = document.getElementById("digit-previews");

const STORAGE_KEY = "mnist_maths_stats";

let currentOp = "mix";
let currentLevel = "easy";
let currentProblem = null;
let isDrawing = false;
let strokeHistory = [];
let stats = loadStats();

function loadStats() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  } catch {
    // Ignore storage errors
  }
  return { correct: 0, streak: 0, attempts: 0 };
}

function saveStats() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  } catch {
    // Ignore storage errors
  }
}

function renderStats() {
  correctCountEl.textContent = String(stats.correct);
  streakCountEl.textContent = String(stats.streak);
  const label = stats.attempts === 1 ? "ejercicio resuelto" : "ejercicios resueltos";
  attemptsTextEl.textContent = `${stats.attempts} ${label}`;
}

function randInt(min, max) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function generateProblem() {
  const ops = currentOp === "mix" ? ["add", "sub", "mul"] : [currentOp];
  const op = ops[randInt(0, ops.length - 1)];

  let a = 0;
  let b = 0;
  let symbol = "+";
  let answer = 0;

  if (op === "add") {
    symbol = "+";
    if (currentLevel === "easy") {
      a = randInt(1, 9);
      b = randInt(1, 9);
    } else if (currentLevel === "medium") {
      a = randInt(5, 25);
      b = randInt(5, 25);
    } else {
      a = randInt(12, 60);
      b = randInt(10, 39);
    }
    answer = a + b;
  } else if (op === "sub") {
    symbol = "−";
    if (currentLevel === "easy") {
      a = randInt(2, 12);
      b = randInt(1, a);
    } else if (currentLevel === "medium") {
      a = randInt(10, 45);
      b = randInt(3, a);
    } else {
      a = randInt(25, 99);
      b = randInt(10, a);
    }
    answer = a - b;
  } else {
    symbol = "×";
    if (currentLevel === "easy") {
      a = randInt(1, 5);
      b = randInt(1, 5);
    } else if (currentLevel === "medium") {
      a = randInt(2, 9);
      b = randInt(2, 9);
    } else {
      a = randInt(4, 12);
      b = randInt(3, 9);
    }
    answer = a * b;
  }

  currentProblem = { a, b, symbol, answer, solved: false };
  problemTextEl.textContent = `${a} ${symbol} ${b} = ?`;
  resetCanvas();
  setNeutralFeedback();
}

function initCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 14;
}

function resetCanvas() {
  strokeHistory = [];
  initCanvas();
  canvasHint.classList.remove("hidden");
}

function setNeutralFeedback() {
  feedbackBox.className = "feedback-box";
  feedbackIcon.textContent = "✎";
  feedbackTitle.textContent = "Tu turno";
  feedbackMsg.innerHTML =
    "Escribe el resultado en el lienzo dejando un pequeño espacio entre dígitos y presiona <strong>Comprobar</strong>.";
  previewsSection.hidden = true;
  digitPreviewsEl.innerHTML = "";
}

function renderDigitPreviews(digits) {
  if (!digits || digits.length === 0) {
    previewsSection.hidden = true;
    digitPreviewsEl.innerHTML = "";
    return;
  }
  digitPreviewsEl.innerHTML = "";
  for (const d of digits) {
    const chip = document.createElement("div");
    chip.className = "digit-chip";
    chip.innerHTML = `
      <img src="${d.processed_preview}" alt="Dígito ${d.digit}" />
      <div>
        <div class="digit-chip-val">${d.digit}</div>
        <div class="digit-chip-conf">${Math.round(d.confidence * 100)}%</div>
      </div>
    `;
    digitPreviewsEl.appendChild(chip);
  }
  previewsSection.hidden = false;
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
  strokeHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  if (strokeHistory.length > 25) strokeHistory.shift();
  isDrawing = true;
  canvasHint.classList.add("hidden");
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

async function checkAnswer() {
  checkBtn.disabled = true;
  try {
    const res = await fetch("/api/predict-number", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/png") }),
    });
    if (!res.ok) throw new Error("Prediction failed");
    const data = await res.json();

    if (data.is_blank || data.number === null) {
      feedbackBox.className = "feedback-box retry";
      feedbackIcon.textContent = "!";
      feedbackTitle.textContent = "Lienzo vacío";
      feedbackMsg.textContent = "Escribe el resultado antes de comprobar.";
      previewsSection.hidden = true;
      return;
    }

    renderDigitPreviews(data.digits);

    if (data.number === currentProblem.answer) {
      if (!currentProblem.solved) {
        stats.correct += 1;
        stats.streak += 1;
        stats.attempts += 1;
        currentProblem.solved = true;
        saveStats();
        renderStats();
      }
      feedbackBox.className = "feedback-box success";
      feedbackIcon.textContent = "✓";
      feedbackTitle.textContent = "¡Correcto!";
      feedbackMsg.textContent = `${currentProblem.a} ${currentProblem.symbol} ${currentProblem.b} = ${currentProblem.answer}.`;
    } else {
      stats.streak = 0;
      stats.attempts += 1;
      saveStats();
      renderStats();
      feedbackBox.className = "feedback-box retry";
      feedbackIcon.textContent = "↻";
      feedbackTitle.textContent = `Leí ${data.number}`;
      feedbackMsg.textContent = "Inténtalo de nuevo o separa un poco más los dígitos si escribiste más de uno.";
    }
  } catch {
    feedbackBox.className = "feedback-box retry";
    feedbackIcon.textContent = "!";
    feedbackTitle.textContent = "Sin conexión";
    feedbackMsg.textContent = "No se pudo validar el resultado. Revisa que el servidor esté activo.";
  } finally {
    checkBtn.disabled = false;
  }
}

opGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-pill");
  if (!btn) return;
  currentOp = btn.dataset.op;
  opGroup.querySelectorAll(".filter-pill").forEach((el) => el.classList.toggle("active", el === btn));
  generateProblem();
});

levelGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-pill");
  if (!btn) return;
  currentLevel = btn.dataset.level;
  levelGroup.querySelectorAll(".filter-pill").forEach((el) => el.classList.toggle("active", el === btn));
  generateProblem();
});

canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", draw);
window.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

undoBtn.addEventListener("click", () => {
  if (strokeHistory.length === 0) return;
  ctx.putImageData(strokeHistory.pop(), 0, 0);
  if (strokeHistory.length === 0) canvasHint.classList.remove("hidden");
});

clearBtn.addEventListener("click", () => {
  resetCanvas();
  setNeutralFeedback();
});

checkBtn.addEventListener("click", checkAnswer);
nextBtn.addEventListener("click", generateProblem);

resetStatsBtn.addEventListener("click", () => {
  stats = { correct: 0, streak: 0, attempts: 0 };
  saveStats();
  renderStats();
});

renderStats();
generateProblem();
