const CLASS_INFO = {
  empty_bunch: {
    label: "Empty Bunch",
    note: "No fruitlets attached; non-productive biomass.",
  },
  overripe: {
    label: "Overripe",
    note: "Elevated free fatty acid (FFA) risk; immediate processing required.",
  },
  ripe: {
    label: "Ripe",
    note: "Optimal maturity fraction for maximum CPO extraction yield.",
  },
  rotten: {
    label: "Rotten",
    note: "Severe quality degradation; reject from primary milling line.",
  },
  underripe: {
    label: "Underripe",
    note: "Sub-optimal oil content; below standard harvest maturity.",
  },
  unripe: {
    label: "Unripe",
    note: "Minimal oil yield; subject to mill quality penalty.",
  },
};

const apiUrlInput = document.getElementById("apiUrlInput");
const modeBadge = document.getElementById("modeBadge");
const dropZone = document.getElementById("dropZone");
const dropContent = document.getElementById("dropContent");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const previewImage = document.getElementById("previewImage");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");

const predictedLabel = document.getElementById("predictedLabel");
const confidenceValue = document.getElementById("confidenceValue");
const qualityNote = document.getElementById("qualityNote");
const probList = document.getElementById("probList");
const gradcamFrame = document.getElementById("gradcamFrame");
const gradcamImage = document.getElementById("gradcamImage");

let selectedFile = null;

function renderProbabilityBars(probabilities) {
  probList.innerHTML = "";
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

  entries.forEach(([cls, prob]) => {
    const pct = (prob * 100).toFixed(1);
    const item = document.createElement("div");
    item.className = "prob-item";
    item.innerHTML = `
      <div class="prob-meta">
        <span>${CLASS_INFO[cls]?.label || cls}</span>
        <strong>${pct}%</strong>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width: ${pct}%"></div>
      </div>
    `;
    probList.appendChild(item);
  });
}

function updateModeBadge() {
  const endpoint = apiUrlInput.value.trim();
  if (endpoint) {
    modeBadge.textContent = "Live API Mode";
  } else {
    modeBadge.textContent = "Preview Mode";
  }
}

function handleFileSelect(file) {
  if (!file || !file.type.startsWith("image/")) {
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewImage.classList.remove("hidden");
    dropContent.classList.add("hidden");
    predictBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

apiUrlInput.addEventListener("input", updateModeBadge);

browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFileSelect(e.target.files[0]);
  }
});

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewImage.src = "";
  previewImage.classList.add("hidden");
  dropContent.classList.remove("hidden");
  predictBtn.disabled = true;

  predictedLabel.textContent = "Awaiting Input";
  confidenceValue.textContent = "--%";
  qualityNote.textContent =
    "Upload an image and run analysis to view maturity classification and mill quality guidance.";
  probList.innerHTML = "";
  gradcamImage.classList.add("hidden");
  gradcamFrame.querySelector(".placeholder-text").classList.remove("hidden");
});

predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  const endpoint = apiUrlInput.value.trim();
  predictBtn.disabled = true;
  predictBtn.textContent = "Analyzing...";

  try {
    if (endpoint) {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`API returned status ${response.status}`);
      }

      const data = await response.json();
      predictedLabel.textContent = data.display_label || data.predicted_class;
      confidenceValue.textContent = `${(data.confidence * 100).toFixed(2)}%`;
      qualityNote.textContent = data.quality_note || "";
      renderProbabilityBars(data.probabilities);

      if (data.gradcam_base64) {
        gradcamImage.src = `data:image/png;base64,${data.gradcam_base64}`;
        gradcamImage.classList.remove("hidden");
        gradcamFrame.querySelector(".placeholder-text").classList.add("hidden");
      }
    } else {
      // Static preview fallback when no backend endpoint is configured
      await new Promise((resolve) => setTimeout(resolve, 650));
      const sampleProbs = {
        ripe: 0.842,
        underripe: 0.089,
        overripe: 0.041,
        unripe: 0.015,
        rotten: 0.008,
        empty_bunch: 0.005,
      };
      predictedLabel.textContent = "Ripe (Preview Mode)";
      confidenceValue.textContent = "84.20%";
      qualityNote.textContent =
        "Connect your FastAPI endpoint URL above for live EfficientNetV2-S inference and real-time Grad-CAM generation.";
      renderProbabilityBars(sampleProbs);
    }
  } catch (err) {
    predictedLabel.textContent = "Inference Error";
    confidenceValue.textContent = "ERR";
    qualityNote.textContent = `Could not reach inference API: ${err.message}`;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Analyze Ripeness";
  }
});

// Initialize empty probability skeleton
renderProbabilityBars({
  ripe: 0,
  underripe: 0,
  overripe: 0,
  unripe: 0,
  rotten: 0,
  empty_bunch: 0,
});
