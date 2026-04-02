// LS2 Engine Sound Analyzer - Frontend (Client-side)

const $ = id => document.getElementById(id);
const dropZone = $("dropZone"), fileInput = $("fileInput"), fileInfo = $("fileInfo");
const fileName = $("fileName"), fileSize = $("fileSize"), removeFile = $("removeFile");
const analyzeBtn = $("analyzeBtn"), uploadSection = $("uploadSection");
const progressSection = $("progressSection"), progressText = $("progressText");
const errorSection = $("errorSection"), errorText = $("errorText"), retryBtn = $("retryBtn");
const resultsSection = $("resultsSection"), newAnalysis = $("newAnalysis");

let selectedFile = null;

// --- File selection ---
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => { e.preventDefault(); dropZone.classList.remove("dragover"); if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]); });
fileInput.addEventListener("change", () => { if (fileInput.files.length) selectFile(fileInput.files[0]); });
removeFile.addEventListener("click", e => { e.stopPropagation(); clearFile(); });

function selectFile(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    fileInfo.hidden = false;
    analyzeBtn.disabled = false;
}

function clearFile() {
    selectedFile = null; fileInput.value = "";
    fileInfo.hidden = true; analyzeBtn.disabled = true;
}

function formatSize(b) {
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(1) + " MB";
}

// --- UI states ---
function showProgress() { uploadSection.hidden = true; progressSection.hidden = false; errorSection.hidden = true; resultsSection.hidden = true; }
function showError(msg) { uploadSection.hidden = true; progressSection.hidden = true; errorSection.hidden = false; resultsSection.hidden = true; errorText.textContent = msg; }
function showUpload() { uploadSection.hidden = false; progressSection.hidden = true; errorSection.hidden = true; resultsSection.hidden = true; clearFile(); }
function showResults() { uploadSection.hidden = true; progressSection.hidden = true; errorSection.hidden = true; resultsSection.hidden = false; }

retryBtn.addEventListener("click", showUpload);
newAnalysis.addEventListener("click", showUpload);

// --- Analysis ---
analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    showProgress();

    try {
        const result = await analyzeAudio(selectedFile, msg => { progressText.textContent = msg; });

        if (result.error) { showError(result.error); return; }

        renderResults(result);
        showResults();
    } catch (err) {
        showError("Analys misslyckades: " + err.message);
    }
});

// --- Render ---
function renderResults(data) {
    const hc = $("healthCard");
    hc.className = "card overview-card health-" + data.health_level;
    $("healthStatus").textContent = data.overall_health;
    $("overallConfidence").style.width = (data.overall_confidence * 100) + "%";
    $("confidenceLabel").textContent = "Konfidens: " + Math.round(data.overall_confidence * 100) + "%";

    $("rpmDisplay").textContent = (data.estimated_rpm || "--") + " RPM";
    $("rpmConfidence").style.width = (data.rpm_confidence * 100) + "%";
    $("rpmConfLabel").textContent = "Konfidens: " + Math.round(data.rpm_confidence * 100) + "%";

    $("audioDuration").textContent = data.audio_duration;
    $("harmonicRatio").textContent = Math.round(data.harmonic_ratio * 100) + "%";

    // Faults
    const fl = $("faultsList");
    fl.innerHTML = "";
    data.faults.forEach(f => {
        const d = document.createElement("div");
        d.className = "fault-item severity-" + f.severity;
        d.innerHTML = `
            <span class="fault-name">${esc(f.type)}</span>
            <span class="fault-status">${esc(f.status)}</span>
            <span class="fault-desc">${esc(f.description)}</span>
            <div class="fault-score-bar"><div class="fault-score-fill" style="width:${Math.round(f.score*100)}%"></div></div>`;
        fl.appendChild(d);
    });

    // Frequencies
    const frl = $("freqList");
    frl.innerHTML = "";
    (data.dominant_frequencies || []).forEach(f => {
        const s = document.createElement("span");
        s.className = "freq-tag";
        s.textContent = f.frequency + " Hz";
        frl.appendChild(s);
    });

    // Visualizations
    if (data._viz) {
        drawSpectrum(data._viz);
        drawSpectrogram(data._viz);
        drawWaveform(data._viz);
    }
}

function esc(s) { const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }

// ---------------------------------------------------------------------------
// Canvas Visualizations
// ---------------------------------------------------------------------------
function setupCanvas(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = "100%";
    canvas.style.height = "auto";
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return ctx;
}

function drawSpectrum({ magnitude, fftSize, sr, scores, fundamental, rpm }) {
    const canvas = $("spectrumCanvas");
    const W = 800, H = 300;
    const ctx = setupCanvas(canvas, W, H);

    // Background
    ctx.fillStyle = "#16213e";
    ctx.fillRect(0, 0, W, H);

    const maxFreq = 10000;
    const maxBin = Math.min(binForFreq(maxFreq, fftSize, sr), magnitude.length - 1);

    // Find max for scaling
    let maxMag = 0;
    for (let i = 0; i < maxBin; i++) if (magnitude[i] > maxMag) maxMag = magnitude[i];
    if (maxMag === 0) maxMag = 1;

    const pad = { left: 50, right: 15, top: 25, bottom: 35 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    // Shade fault regions
    const faultColors = { knock: "#ff525230", valve_train: "#ff980030", exhaust_leak: "#ffeb3b25", bearing: "#e040fb25", detonation: "#ff174425", piston_slap: "#ff6e4025" };
    Object.entries(scores).forEach(([key, score]) => {
        const info = LS2.faults[key];
        if (score > info.threshold && info.freqRange) {
            const x1 = pad.left + (info.freqRange[0] / maxFreq) * plotW;
            const x2 = pad.left + (info.freqRange[1] / maxFreq) * plotW;
            ctx.fillStyle = faultColors[key] || "#ff000020";
            ctx.fillRect(x1, pad.top, x2 - x1, plotH);
        }
    });

    // Draw harmonic lines
    if (rpm && fundamental > 0) {
        for (let h = 1; h <= 6; h++) {
            const f = fundamental * h;
            if (f > maxFreq) break;
            const x = pad.left + (f / maxFreq) * plotW;
            ctx.strokeStyle = "#4caf5080";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);
            ctx.beginPath(); ctx.moveTo(x, pad.top); ctx.lineTo(x, pad.top + plotH); ctx.stroke();
            ctx.setLineDash([]);
            if (h <= 3) {
                ctx.fillStyle = "#4caf50";
                ctx.font = "10px sans-serif";
                ctx.fillText("H" + h, x + 2, pad.top + 12);
            }
        }
    }

    // Draw spectrum line
    ctx.beginPath();
    ctx.strokeStyle = "#00d4ff";
    ctx.lineWidth = 1;
    for (let i = 0; i < maxBin; i++) {
        const x = pad.left + (i / maxBin) * plotW;
        const y = pad.top + plotH - (magnitude[i] / maxMag) * plotH;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Fill under curve
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = "#00d4ff15";
    ctx.fill();

    // Axes
    ctx.strokeStyle = "#333";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    // Labels
    ctx.fillStyle = "#888";
    ctx.font = "11px sans-serif";
    for (let f = 0; f <= maxFreq; f += 2000) {
        const x = pad.left + (f / maxFreq) * plotW;
        ctx.fillText(f >= 1000 ? (f / 1000) + "k" : f, x - 8, H - 8);
    }
    ctx.fillText("Hz", pad.left + plotW - 10, H - 8);

    // Title
    ctx.fillStyle = "#ddd";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText("Frekvensspektrum — " + (rpm ? rpm + " RPM" : "RPM okänt"), pad.left, 16);
}

function drawSpectrogram({ spectrogram, fundamental, rpm }) {
    const canvas = $("spectrogramCanvas");
    const W = 800, H = 300;
    const ctx = setupCanvas(canvas, W, H);

    const { data, numFrames, freqBins, sr, fftWindowSize } = spectrogram;
    if (numFrames === 0) return;

    const maxFreq = 10000;
    const maxBin = Math.min(Math.floor(maxFreq * fftWindowSize / sr), freqBins);

    // Find global max for dB scaling
    let globalMax = 0;
    for (let f = 0; f < numFrames; f++) {
        for (let b = 0; b < maxBin; b++) {
            if (data[f][b] > globalMax) globalMax = data[f][b];
        }
    }
    if (globalMax === 0) globalMax = 1;

    const pad = { left: 50, right: 50, top: 25, bottom: 35 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.fillStyle = "#16213e";
    ctx.fillRect(0, 0, W, H);

    // Draw spectrogram
    const imgData = ctx.createImageData(Math.ceil(plotW), Math.ceil(plotH));
    for (let px = 0; px < plotW; px++) {
        const frameIdx = Math.floor((px / plotW) * numFrames);
        if (frameIdx >= numFrames) continue;
        for (let py = 0; py < plotH; py++) {
            const freqBin = Math.floor(((plotH - py) / plotH) * maxBin);
            if (freqBin >= maxBin) continue;
            const val = data[frameIdx][freqBin];
            const db = val > 0 ? 20 * Math.log10(val / globalMax) : -80;
            const norm = Math.max(0, Math.min(1, (db + 60) / 60));

            const idx = (py * Math.ceil(plotW) + px) * 4;
            // Magma-like colormap
            const r = Math.floor(norm * norm * 255);
            const g = Math.floor(norm * norm * norm * 200);
            const b = Math.floor(Math.sqrt(norm) * 180 + 30);
            imgData.data[idx] = Math.min(255, r + 20);
            imgData.data[idx + 1] = Math.min(255, g);
            imgData.data[idx + 2] = Math.min(255, b);
            imgData.data[idx + 3] = 255;
        }
    }
    ctx.putImageData(imgData, pad.left, pad.top);

    // Harmonic lines
    if (rpm && fundamental > 0) {
        for (let h = 1; h <= 5; h++) {
            const f = fundamental * h;
            if (f > maxFreq) break;
            const y = pad.top + plotH - (f / maxFreq) * plotH;
            ctx.strokeStyle = "#4caf5060";
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
            ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
            ctx.setLineDash([]);
        }
    }

    // Axes
    ctx.strokeStyle = "#555";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = "#888";
    ctx.font = "11px sans-serif";
    for (let f = 0; f <= maxFreq; f += 2000) {
        const y = pad.top + plotH - (f / maxFreq) * plotH;
        ctx.fillText(f >= 1000 ? (f / 1000) + "k" : f, 8, y + 4);
    }
    ctx.fillText("Hz", 8, pad.top + 10);

    // dB colorbar
    const cbX = W - pad.right + 10, cbW = 15, cbH = plotH;
    for (let py = 0; py < cbH; py++) {
        const norm = 1 - py / cbH;
        const r = Math.floor(norm * norm * 255);
        const g = Math.floor(norm * norm * norm * 200);
        const b = Math.floor(Math.sqrt(norm) * 180 + 30);
        ctx.fillStyle = `rgb(${Math.min(255, r+20)},${Math.min(255, g)},${Math.min(255, b)})`;
        ctx.fillRect(cbX, pad.top + py, cbW, 1);
    }
    ctx.fillStyle = "#888";
    ctx.font = "9px sans-serif";
    ctx.fillText("0 dB", cbX, pad.top - 2);
    ctx.fillText("-60", cbX, pad.top + cbH + 10);

    ctx.fillStyle = "#ddd";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText("Spektrogram — " + (rpm ? rpm + " RPM" : "RPM okänt"), pad.left, 16);
}

function drawWaveform({ samples, sr }) {
    const canvas = $("waveformCanvas");
    const W = 800, H = 200;
    const ctx = setupCanvas(canvas, W, H);

    ctx.fillStyle = "#16213e";
    ctx.fillRect(0, 0, W, H);

    const pad = { left: 50, right: 15, top: 20, bottom: 25 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const midY = pad.top + plotH / 2;

    // Downsample for drawing
    const step = Math.max(1, Math.floor(samples.length / plotW));

    // Draw waveform
    ctx.strokeStyle = "#00d4ff";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (let px = 0; px < plotW; px++) {
        const idx = Math.floor((px / plotW) * samples.length);
        let minVal = 1, maxVal = -1;
        for (let j = idx; j < Math.min(idx + step, samples.length); j++) {
            if (samples[j] < minVal) minVal = samples[j];
            if (samples[j] > maxVal) maxVal = samples[j];
        }
        const x = pad.left + px;
        ctx.moveTo(x, midY - maxVal * (plotH / 2));
        ctx.lineTo(x, midY - minVal * (plotH / 2));
    }
    ctx.stroke();

    // Envelope
    const envHop = Math.max(1, Math.floor(samples.length / 200));
    ctx.strokeStyle = "#ff9800";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let first = true;
    for (let i = 0; i < samples.length; i += envHop) {
        let maxAbs = 0;
        for (let j = i; j < Math.min(i + envHop, samples.length); j++) {
            const a = Math.abs(samples[j]);
            if (a > maxAbs) maxAbs = a;
        }
        const x = pad.left + (i / samples.length) * plotW;
        const y = midY - maxAbs * (plotH / 2);
        if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Lower envelope
    ctx.beginPath();
    first = true;
    for (let i = 0; i < samples.length; i += envHop) {
        let maxAbs = 0;
        for (let j = i; j < Math.min(i + envHop, samples.length); j++) {
            const a = Math.abs(samples[j]);
            if (a > maxAbs) maxAbs = a;
        }
        const x = pad.left + (i / samples.length) * plotW;
        const y = midY + maxAbs * (plotH / 2);
        if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Center line
    ctx.strokeStyle = "#ffffff20";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.left, midY); ctx.lineTo(pad.left + plotW, midY); ctx.stroke();

    // Axes
    ctx.strokeStyle = "#333";
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    const dur = samples.length / sr;
    ctx.fillStyle = "#888";
    ctx.font = "11px sans-serif";
    for (let t = 0; t <= dur; t += Math.max(1, Math.floor(dur / 5))) {
        const x = pad.left + (t / dur) * plotW;
        ctx.fillText(t + "s", x - 5, H - 5);
    }

    ctx.fillStyle = "#ddd";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText("Vågform med amplitudkuvert", pad.left, 14);
}
