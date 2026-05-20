const FEATURE_ORDER = ["heart_rate", "systolic_bp", "diastolic_bp", "glucose", "bmi"];
const STEP_DELAY_MS = 700;

const form = document.getElementById("vitals-form");
const submitBtn = document.getElementById("submit-btn");
const resultPanel = document.getElementById("result-panel");
const resultLabel = document.getElementById("result-label");
const resultScore = document.getElementById("result-score");
const errorMsg = document.getElementById("error-msg");

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function getVitalsFromForm() {
  const data = new FormData(form);
  return FEATURE_ORDER.map((name) => parseFloat(data.get(name)));
}

function setStepActive(stepName) {
  document.querySelectorAll(".pipeline-step").forEach((el) => {
    const isActive = el.dataset.step === stepName;
    el.classList.toggle("opacity-40", !isActive);
    el.classList.toggle("border-cyan-500/50", isActive);
    el.classList.toggle("bg-cyan-950/20", isActive);
    const badge = el.querySelector(".step-badge");
    if (badge) {
      badge.classList.toggle("bg-cyan-500", isActive);
      badge.classList.toggle("text-slate-950", isActive);
    }
  });
}

function setStepOutput(stepName, text) {
  const el = document.querySelector(`[data-step="${stepName}"] .step-output`);
  if (el) el.textContent = text;
}

function resetPipeline() {
  resultPanel.classList.add("hidden");
  errorMsg.classList.add("hidden");
  ["raw", "encrypt", "cloud", "response", "decrypt"].forEach((step) => {
    setStepOutput(step, "Waiting…");
  });
  document.querySelectorAll(".pipeline-step").forEach((el) => {
    el.classList.add("opacity-40");
    el.classList.remove("border-cyan-500/50", "bg-cyan-950/20");
  });
}

function formatVector(arr, decimals = 3) {
  return arr.map((v) => Number(v).toFixed(decimals)).join("  |  ");
}

function scrambleDisplay(original, encrypted) {
  return original
    .map((raw, i) => {
      const enc = encrypted[i];
      return `${raw.toFixed(2)} → ${enc.toFixed(2)}`;
    })
    .join("\n");
}

async function animatePipeline(vitals, payload) {
  setStepActive("raw");
  setStepOutput("raw", formatVector(vitals));
  await sleep(STEP_DELAY_MS);

  setStepActive("encrypt");
  setStepOutput(
    "encrypt",
    scrambleDisplay(vitals, payload.encrypted_data) +
      "\n\n(mask stored locally only)"
  );
  await sleep(STEP_DELAY_MS);

  setStepActive("cloud");
  setStepOutput(
    "cloud",
    `POST /predict → ${window.location.origin.replace(":3000", ":8000")}/predict\n` +
      `Payload: [${payload.encrypted_data.map((v) => v.toFixed(3)).join(", ")}]`
  );
  await sleep(STEP_DELAY_MS);

  setStepActive("response");
  setStepOutput(
    "response",
    `encrypted_score: ${payload.cloud_response.encrypted_score.toFixed(4)}`
  );
  await sleep(STEP_DELAY_MS);

  setStepActive("decrypt");
  const d = payload.decrypted;
  setStepOutput(
    "decrypt",
    `mask_error (w·m): ${d.mask_error.toFixed(4)}\n` +
      `true_score: ${d.true_score.toFixed(4)}\n` +
      `prediction: ${d.prediction} — ${d.label}`
  );
}

function showResult(decrypted) {
  resultPanel.classList.remove("hidden");
  const isRisk = decrypted.prediction === 1;
  resultLabel.textContent = decrypted.label;
  resultLabel.className = `mt-2 text-5xl font-bold ${isRisk ? "text-risk" : "text-safe"}`;
  resultScore.textContent = `Decision score: ${decrypted.true_score.toFixed(4)}`;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  resetPipeline();
  submitBtn.disabled = true;

  const vitals = getVitalsFromForm();

  try {
    setStepActive("raw");
    setStepOutput("raw", formatVector(vitals));

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ vitals }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");

    await animatePipeline(vitals, data);
    showResult(data.decrypted);
  } catch (err) {
    errorMsg.textContent = err.message;
    errorMsg.classList.remove("hidden");
  } finally {
    submitBtn.disabled = false;
  }
});
