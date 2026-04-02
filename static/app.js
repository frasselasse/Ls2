// LS2 Engine Sound Analyzer - Frontend Logic

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const removeFile = document.getElementById("removeFile");
const analyzeBtn = document.getElementById("analyzeBtn");
const uploadSection = document.getElementById("uploadSection");
const progressSection = document.getElementById("progressSection");
const progressText = document.getElementById("progressText");
const errorSection = document.getElementById("errorSection");
const errorText = document.getElementById("errorText");
const retryBtn = document.getElementById("retryBtn");
const resultsSection = document.getElementById("resultsSection");
const newAnalysis = document.getElementById("newAnalysis");

let selectedFile = null;

// --- File Selection ---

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
        selectFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
        selectFile(fileInput.files[0]);
    }
});

removeFile.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile();
});

function selectFile(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    const allowed = ["mp4", "mov", "avi", "mkv", "webm", "wav", "mp3", "flac", "ogg"];
    if (!allowed.includes(ext)) {
        showError(`Filformat .${ext} stöds inte. Använd: ${allowed.join(", ")}`);
        return;
    }
    if (file.size > 200 * 1024 * 1024) {
        showError("Filen är för stor (max 200 MB).");
        return;
    }
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    fileInfo.hidden = false;
    analyzeBtn.disabled = false;
}

function clearFile() {
    selectedFile = null;
    fileInput.value = "";
    fileInfo.hidden = true;
    analyzeBtn.disabled = true;
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

// --- Analysis ---

analyzeBtn.addEventListener("click", startAnalysis);

async function startAnalysis() {
    if (!selectedFile) return;

    showProgress();

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        setStep(1);
        updateProgress("Laddar upp fil...");

        const response = await fetch("/analyze", {
            method: "POST",
            body: formData,
        });

        setStep(2);
        updateProgress("Extraherar ljud...");

        // Simulate step progression (actual processing is server-side)
        await delay(300);
        setStep(3);
        updateProgress("Analyserar frekvenser...");

        await delay(300);
        setStep(4);
        updateProgress("Genererar diagnostik...");

        const data = await response.json();

        if (data.error) {
            showError(data.error);
            return;
        }

        showResults(data);
    } catch (err) {
        showError("Nätverksfel: Kunde inte ansluta till servern. " + err.message);
    }
}

function delay(ms) {
    return new Promise((r) => setTimeout(r, ms));
}

function setStep(n) {
    for (let i = 1; i <= 4; i++) {
        const el = document.getElementById("step" + i);
        el.classList.remove("active", "done");
        if (i < n) el.classList.add("done");
        if (i === n) el.classList.add("active");
    }
}

function updateProgress(text) {
    progressText.textContent = text;
}

// --- UI State ---

function showProgress() {
    uploadSection.hidden = true;
    progressSection.hidden = false;
    errorSection.hidden = true;
    resultsSection.hidden = true;
}

function showError(msg) {
    uploadSection.hidden = true;
    progressSection.hidden = true;
    errorSection.hidden = false;
    resultsSection.hidden = true;
    errorText.textContent = msg;
}

function showUpload() {
    uploadSection.hidden = false;
    progressSection.hidden = true;
    errorSection.hidden = true;
    resultsSection.hidden = true;
    clearFile();
}

function showResults(data) {
    uploadSection.hidden = true;
    progressSection.hidden = true;
    errorSection.hidden = true;
    resultsSection.hidden = false;
    renderResults(data);
}

retryBtn.addEventListener("click", showUpload);
newAnalysis.addEventListener("click", showUpload);

// --- Render Results ---

function renderResults(data) {
    // Health status
    const healthCard = document.getElementById("healthCard");
    healthCard.className = "card overview-card health-" + data.health_level;
    document.getElementById("healthStatus").textContent = data.overall_health;
    document.getElementById("overallConfidence").style.width = (data.overall_confidence * 100) + "%";
    document.getElementById("confidenceLabel").textContent = "Konfidens: " + Math.round(data.overall_confidence * 100) + "%";

    // RPM
    document.getElementById("rpmDisplay").textContent = (data.estimated_rpm || "--") + " RPM";
    document.getElementById("rpmConfidence").style.width = (data.rpm_confidence * 100) + "%";
    document.getElementById("rpmConfLabel").textContent = "Konfidens: " + Math.round(data.rpm_confidence * 100) + "%";

    // Engine info
    document.getElementById("engineInfo").textContent = data.engine;
    document.getElementById("audioDuration").textContent = data.audio_duration;
    document.getElementById("harmonicRatio").textContent = Math.round(data.harmonic_ratio * 100) + "%";

    // Faults
    const faultsList = document.getElementById("faultsList");
    faultsList.innerHTML = "";
    data.faults.forEach((fault) => {
        const item = document.createElement("div");
        item.className = "fault-item severity-" + fault.severity;
        item.innerHTML = `
            <span class="fault-name">${escHtml(fault.type)}</span>
            <span class="fault-status">${escHtml(fault.status)}</span>
            <span class="fault-desc">${escHtml(fault.description)}</span>
            <div class="fault-score-bar">
                <div class="fault-score-fill" style="width: ${Math.round(fault.score * 100)}%"></div>
            </div>
        `;
        faultsList.appendChild(item);
    });

    // Dominant frequencies
    const freqList = document.getElementById("freqList");
    freqList.innerHTML = "";
    (data.dominant_frequencies || []).forEach((f) => {
        const tag = document.createElement("span");
        tag.className = "freq-tag";
        tag.textContent = f.frequency + " Hz";
        freqList.appendChild(tag);
    });

    // Visualizations
    document.getElementById("spectrumImg").src = data.spectrum_image + "?t=" + Date.now();
    document.getElementById("spectrogramImg").src = data.spectrogram_image + "?t=" + Date.now();
    document.getElementById("waveformImg").src = data.waveform_image + "?t=" + Date.now();
}

function escHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}
