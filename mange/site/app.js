// Mangy Canid Screen — browser demo.
// Runs CLIP ViT-B/32 (Xenova ONNX q8) with transformers.js, then applies the
// logistic probe weights in model.json. Photos never leave the browser.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5";
const MODEL_ID = "Xenova/clip-vit-base-patch32";

const els = {
  dropzone: document.getElementById("dropzone"),
  dropText: document.getElementById("drop-text"),
  fileInput: document.getElementById("file-input"),
  preview: document.getElementById("preview"),
  scoreBtn: document.getElementById("score-btn"),
  resetBtn: document.getElementById("reset-btn"),
  status: document.getElementById("status"),
  result: document.getElementById("result"),
  scoreValue: document.getElementById("score-value"),
  flag: document.getElementById("flag"),
  meterFill: document.getElementById("meter-fill"),
  meterNote: document.getElementById("meter-note"),
  scoreDetail: document.getElementById("score-detail"),
  sampleList: document.getElementById("sample-list"),
};

let modelConfig = null;
let pipelineState = null; // {processor, model}
let currentBlob = null;
let currentSourceName = "";

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

async function loadConfig() {
  if (modelConfig) return modelConfig;
  const response = await fetch("model.json");
  if (!response.ok) throw new Error("Could not load model.json");
  modelConfig = await response.json();
  document.documentElement.style.setProperty(
    "--thr",
    `${Math.round(((modelConfig.thresholds.spec95 - modelConfig.thresholds.control_q50) /
      (2.2)) * 100 + 50)}%`
  );
  return modelConfig;
}

async function ensurePipeline() {
  if (pipelineState) return pipelineState;
  setStatus("Downloading the CLIP vision encoder (about 90 MB, cached after the first time)…");
  const tf = await import(TRANSFORMERS_URL);
  const processor = await tf.AutoProcessor.from_pretrained(MODEL_ID);
  const model = await tf.CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
    dtype: "q8",
    progress_callback: (progress) => {
      if (progress && progress.status === "progress" && progress.total) {
        const pct = Math.round((progress.loaded / progress.total) * 100);
        setStatus(`Downloading model files… ${pct}% (${progress.file || ""})`);
      }
    },
  });
  pipelineState = { tf, processor, model };
  setStatus("Model ready. It runs on this device; no photo is uploaded.");
  return pipelineState;
}

function showPreview(blob, name) {
  currentBlob = blob;
  currentSourceName = name;
  const url = URL.createObjectURL(blob);
  els.preview.src = url;
  els.preview.hidden = false;
  els.dropText.hidden = true;
  els.scoreBtn.disabled = false;
  els.resetBtn.hidden = false;
  els.result.hidden = true;
  setStatus("Photo loaded. Press “Score this photo”.");
}

function reset() {
  currentBlob = null;
  els.preview.hidden = true;
  els.preview.removeAttribute("src");
  els.dropText.hidden = false;
  els.scoreBtn.disabled = true;
  els.resetBtn.hidden = true;
  els.result.hidden = true;
  els.fileInput.value = "";
  setStatus(pipelineState ? "Model ready. Choose a photo to score." : "Choose a photo to score.");
}

async function scoreCurrent() {
  if (!currentBlob) return;
  els.scoreBtn.disabled = true;
  let tf;
  try {
    const config = await loadConfig();
    const state = await ensurePipeline();
    tf = state.tf;
    setStatus("Scoring…");
    const image = await tf.RawImage.fromBlob(currentBlob);
    const inputs = await state.processor(image);
    const output = await state.model(inputs);
    const raw = output.image_embeds.data;
    let norm = 0;
    for (let i = 0; i < raw.length; i++) norm += raw[i] * raw[i];
    norm = Math.sqrt(norm) || 1;
    let score = config.intercept;
    for (let i = 0; i < raw.length; i++) score += (raw[i] / norm) * config.weights[i];

    const thresholds = config.thresholds;
    const high = score >= thresholds.spec95;
    const prob = 1 / (1 + Math.exp(-score));
    const lowCut = thresholds.control_q05;
    const span = Math.max(1e-6, 1.15 - lowCut);
    const pct = Math.max(2, Math.min(100, ((score - lowCut) / span) * 100));
    const thrPct = Math.max(2, Math.min(100, ((thresholds.spec95 - lowCut) / span) * 100));

    els.result.hidden = false;
    els.scoreValue.textContent = score.toFixed(2);
    els.flag.textContent = high
      ? "Above the 95% control cut-off: high-score flag"
      : "Below the 95% control cut-off: no flag";
    els.flag.className = "flag " + (high ? "high" : "low");
    els.meterFill.style.width = pct + "%";
    els.result.querySelector(".meter").style.setProperty("--thr", thrPct + "%");
    els.meterNote.textContent =
      `Bar: score axis from the 5th percentile of control scores (${thresholds.control_q05.toFixed(2)}) ` +
      `to 1.15. Black line: 95% control cut-off (${thresholds.spec95.toFixed(2)}). ` +
      `Logistic value: ${prob.toFixed(2)} (ranking aid only, not a diagnosis probability).`;
    els.scoreDetail.textContent =
      `Source: ${currentSourceName || "uploaded photo"}. A score of ${score.toFixed(2)} is ` +
      `${high ? "above" : "below"} the cut-off of ${thresholds.spec95.toFixed(2)}. ` +
      "In observer-grouped cross-validation, AUC was 0.79 (CLIP; 0.82 for BioCLIP v1), and at this " +
      "cut-off 38% of observer-reported mange photos were flagged (43% for BioCLIP v1). This browser " +
      "encoder is a quantised CLIP model. In a Python check over 1,906 study photos the quantised " +
      "encoder agreed with the reference encoder on 93% of flag decisions; in a browser spot check on " +
      "9 photos, 8 of 9 flag decisions matched the Python run (scores near the cut-off can differ).";
    setStatus("Done. Remember: this is a screening score from observer labels, not a diagnosis.");
  } catch (error) {
    console.error(error);
    setStatus("Scoring failed: " + (error && error.message ? error.message : String(error)), true);
  } finally {
    els.scoreBtn.disabled = false;
  }
}

async function initSamples() {
  try {
    const samples = await (await fetch("samples.json")).json();
    els.sampleList.innerHTML = "";
    for (const sample of samples) {
      const wrap = document.createElement("div");
      wrap.className = "sample";
      const button = document.createElement("button");
      button.className = "sample-btn";
      button.style.cssText = "all:unset;cursor:pointer;display:block;";
      button.title = "Score this example photo";
      const img = document.createElement("img");
      img.src = sample.file;
      img.alt = sample.note;
      img.loading = "lazy";
      const caption = document.createElement("div");
      caption.className = "cap";
      caption.textContent = `${sample.label === "mange_reported" ? "Reported-mange" : "Control"} example · ${sample.license.toUpperCase()} · ${sample.species}`;
      button.append(img, caption);
      button.addEventListener("click", async () => {
        try {
          const blob = await (await fetch(sample.file)).blob();
          showPreview(blob, `${sample.file} (${sample.label}; ${sample.license}; ${sample.attribution})`);
        } catch (error) {
          setStatus("Could not load the sample image: " + error.message, true);
        }
      });
      wrap.append(button);
      els.sampleList.append(wrap);
    }
  } catch (error) {
    console.warn("samples not available", error);
  }
}

function wireEvents() {
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) showPreview(file, file.name);
  });
  ["dragenter", "dragover"].forEach((type) =>
    els.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      els.dropzone.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    els.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("drag");
    })
  );
  els.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) showPreview(file, file.name);
  });
  els.scoreBtn.addEventListener("click", scoreCurrent);
  els.resetBtn.addEventListener("click", reset);
}

wireEvents();
loadConfig().catch((error) => setStatus("Configuration error: " + error.message, true));
initSamples();
