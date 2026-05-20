const express = require("express");
const path = require("path");
const { spawn } = require("child_process");
const axios = require("axios");

const app = express();
const PORT = process.env.PORT || 3000;
const CLOUD_URL = process.env.CLOUD_URL || "http://localhost:8000";
const PYTHON = process.env.PYTHON || "python3";

const PY_CRYPTO = path.join(__dirname, "py_crypto");
const WEIGHTS_PATH = path.join(__dirname, "..", "weights", "svm_weights.npz");

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

function runPython(script, args) {
  return new Promise((resolve, reject) => {
    const proc = spawn(PYTHON, [path.join(PY_CRYPTO, script), ...args]);
    let stdout = "";
    let stderr = "";

    proc.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });

    proc.on("close", (code) => {
      if (code !== 0) {
        return reject(new Error(stderr.trim() || `${script} exited with code ${code}`));
      }
      try {
        resolve(JSON.parse(stdout.trim()));
      } catch (err) {
        reject(new Error(`Invalid JSON from ${script}: ${stdout}`));
      }
    });
  });
}

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", service: "zeroinfer-client" });
});

app.post("/api/predict", async (req, res) => {
  try {
    const { vitals } = req.body;
    if (!Array.isArray(vitals) || vitals.length === 0) {
      return res.status(400).json({ error: "vitals must be a non-empty array of numbers." });
    }

    const numericVitals = vitals.map(Number);
    if (numericVitals.some((v) => Number.isNaN(v))) {
      return res.status(400).json({ error: "All vitals must be valid numbers." });
    }

    const encryptArgs = numericVitals.map(String);
    const encrypted = await runPython("encrypt_data.py", encryptArgs);

    const cloudResponse = await axios.post(`${CLOUD_URL}/predict`, {
      encrypted_data: encrypted.encrypted_data,
    });

    const encryptedScore = cloudResponse.data.encrypted_score;
    const decrypted = await runPython("decrypt_data.py", [
      "--encrypted-score",
      String(encryptedScore),
      "--mask-json",
      JSON.stringify(encrypted.mask),
      "--weights",
      WEIGHTS_PATH,
    ]);

    res.json({
      original_data: encrypted.original_data,
      encrypted_data: encrypted.encrypted_data,
      mask: encrypted.mask,
      cloud_response: cloudResponse.data,
      decrypted,
    });
  } catch (err) {
    console.error(err);
    const message =
      err.response?.data?.detail ||
      err.message ||
      "Prediction pipeline failed.";
    res.status(500).json({ error: message });
  }
});

app.listen(PORT, () => {
  console.log(`ZeroInfer trusted client running at http://localhost:${PORT}`);
  console.log(`Cloud API target: ${CLOUD_URL}`);
});
