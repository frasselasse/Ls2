/**
 * LS2 Engine Sound Analyzer
 * Runs entirely in the browser using Web Audio API.
 * Specialized for the GM LS2 6.0L V8 engine.
 */

const LS2 = {
    name: "GM LS2 6.0L V8",
    cylinders: 8,
    idleRpmRange: [550, 800],
    operatingRpmRange: [500, 6500],
    firingFreq(rpm) { return (rpm / 60) * (this.cylinders / 2); },
    rpmFromFiringFreq(f) { return (f / (this.cylinders / 2)) * 60; },
    faults: {
        knock:       { label: "Motorknack (Rod Knock)",     freqRange: [1000, 4000], threshold: 0.30, desc: "Knackande ljud från vevstakar/lager. Periodiska slag synkroniserade med varvtalet." },
        piston_slap: { label: "Kolvslag (Piston Slap)",     freqRange: [1000, 3000], threshold: 0.30, desc: "Kolvspel som orsakar metalliskt klappande, vanligt vid kallstart." },
        valve_train: { label: "Ventiltåg (Valve Train)",    freqRange: [800, 2500],  threshold: 0.28, desc: "Onormalt ljud från ventillyftare, kamaxel eller vipparm." },
        exhaust_leak:{ label: "Avgasläcka (Exhaust Leak)",  freqRange: [2000, 8000], threshold: 0.25, desc: "Väsande/puffande ljud från otät avgasgrenrör eller packning." },
        bearing:     { label: "Lagerljud (Bearing Noise)",  freqRange: [200, 1000],  threshold: 0.30, desc: "Mullrande ljud från huvudlager eller vevstakslager." },
        detonation:  { label: "Detonation (Pre-ignition)",  freqRange: [5000, 9000], threshold: 0.22, desc: "Metalliskt pingljud från för tidig tändning eller felaktig bränsleblandning." },
        misfire:     { label: "Feltändning (Misfire)",      freqRange: null,         threshold: 0.30, desc: "Oregelbunden förbränning – en eller flera cylindrar missar." },
    }
};

// ---------------------------------------------------------------------------
// Decode audio from File
// ---------------------------------------------------------------------------
async function decodeAudioFile(file) {
    const arrayBuffer = await file.arrayBuffer();
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
    audioCtx.close();

    // Mix to mono
    const length = audioBuffer.length;
    const sampleRate = audioBuffer.sampleRate;
    const mono = new Float32Array(length);
    const numChannels = audioBuffer.numberOfChannels;
    for (let ch = 0; ch < numChannels; ch++) {
        const channelData = audioBuffer.getChannelData(ch);
        for (let i = 0; i < length; i++) {
            mono[i] += channelData[i] / numChannels;
        }
    }
    return { samples: mono, sampleRate };
}

// ---------------------------------------------------------------------------
// DSP utilities
// ---------------------------------------------------------------------------
function bandpassFilter(samples, sr, lowHz, highHz) {
    // Simple FFT-based bandpass
    const N = samples.length;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < N; i++) re[i] = samples[i];

    fft(re, im, false);

    const binLow = Math.floor(lowHz * N / sr);
    const binHigh = Math.ceil(highHz * N / sr);
    for (let i = 0; i < N; i++) {
        if (i < binLow || (i > binHigh && i < N - binHigh) || i > N - binLow) {
            re[i] = 0;
            im[i] = 0;
        }
    }

    fft(re, im, true);
    const out = new Float32Array(N);
    for (let i = 0; i < N; i++) out[i] = re[i];
    return out;
}

function normalize(samples) {
    let peak = 0;
    for (let i = 0; i < samples.length; i++) {
        const a = Math.abs(samples[i]);
        if (a > peak) peak = a;
    }
    if (peak === 0) return samples;
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) out[i] = samples[i] / peak;
    return out;
}

function trimSilence(samples, sr, thresholdDb) {
    const threshold = Math.pow(10, thresholdDb / 20);
    const windowSize = Math.floor(sr * 0.01);
    let start = 0, end = samples.length;

    for (let i = 0; i < samples.length - windowSize; i += windowSize) {
        let rms = 0;
        for (let j = i; j < i + windowSize; j++) rms += samples[j] * samples[j];
        rms = Math.sqrt(rms / windowSize);
        if (rms > threshold) { start = i; break; }
    }
    for (let i = samples.length - windowSize; i > start; i -= windowSize) {
        let rms = 0;
        for (let j = i; j < Math.min(i + windowSize, samples.length); j++) rms += samples[j] * samples[j];
        rms = Math.sqrt(rms / windowSize);
        if (rms > threshold) { end = Math.min(i + windowSize, samples.length); break; }
    }
    return samples.slice(start, end);
}

// In-place Cooley-Tukey FFT (radix-2, handles non-power-of-2 by zero-padding)
function fft(re, im, inverse) {
    const N = re.length;
    // Bit-reversal
    for (let i = 1, j = 0; i < N; i++) {
        let bit = N >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            [re[i], re[j]] = [re[j], re[i]];
            [im[i], im[j]] = [im[j], im[i]];
        }
    }
    for (let len = 2; len <= N; len *= 2) {
        const angle = (inverse ? -1 : 1) * 2 * Math.PI / len;
        const wRe = Math.cos(angle), wIm = Math.sin(angle);
        for (let i = 0; i < N; i += len) {
            let curRe = 1, curIm = 0;
            for (let j = 0; j < len / 2; j++) {
                const uRe = re[i + j], uIm = im[i + j];
                const vRe = re[i + j + len / 2] * curRe - im[i + j + len / 2] * curIm;
                const vIm = re[i + j + len / 2] * curIm + im[i + j + len / 2] * curRe;
                re[i + j] = uRe + vRe;
                im[i + j] = uIm + vIm;
                re[i + j + len / 2] = uRe - vRe;
                im[i + j + len / 2] = uIm - vIm;
                const newCurRe = curRe * wRe - curIm * wIm;
                curIm = curRe * wIm + curIm * wRe;
                curRe = newCurRe;
            }
        }
    }
    if (inverse) {
        for (let i = 0; i < N; i++) { re[i] /= N; im[i] /= N; }
    }
}

function nextPow2(n) {
    let p = 1;
    while (p < n) p *= 2;
    return p;
}

function computeFFT(samples) {
    const N = nextPow2(samples.length);
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < samples.length; i++) re[i] = samples[i];
    fft(re, im, false);

    const halfN = N / 2;
    const magnitude = new Float32Array(halfN);
    for (let i = 0; i < halfN; i++) {
        magnitude[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]) / samples.length;
    }
    return { magnitude, fftSize: N };
}

function freqForBin(bin, fftSize, sr) {
    return bin * sr / fftSize;
}

function binForFreq(freq, fftSize, sr) {
    return Math.round(freq * fftSize / sr);
}

// ---------------------------------------------------------------------------
// Analysis functions
// ---------------------------------------------------------------------------
function bandEnergyRatio(magnitude, fftSize, sr, lowHz, highHz) {
    const lo = binForFreq(lowHz, fftSize, sr);
    const hi = Math.min(binForFreq(highHz, fftSize, sr), magnitude.length - 1);
    let bandE = 0, totalE = 0;
    for (let i = 0; i < magnitude.length; i++) {
        const e = magnitude[i] * magnitude[i];
        totalE += e;
        if (i >= lo && i <= hi) bandE += e;
    }
    return totalE > 0 ? bandE / totalE : 0;
}

function harmonicEnergy(magnitude, fftSize, sr, fundamental, nHarmonics) {
    const tol = 5; // Hz tolerance
    let harmE = 0, totalE = 0;
    for (let i = 0; i < magnitude.length; i++) totalE += magnitude[i] * magnitude[i];
    if (totalE === 0) return 0;

    for (let h = 1; h <= nHarmonics; h++) {
        const center = fundamental * h;
        const lo = binForFreq(center - tol, fftSize, sr);
        const hi = binForFreq(center + tol, fftSize, sr);
        for (let i = Math.max(0, lo); i <= Math.min(hi, magnitude.length - 1); i++) {
            harmE += magnitude[i] * magnitude[i];
        }
    }
    return harmE / totalE;
}

function findPeaks(magnitude, fftSize, sr, minHz, maxHz, count) {
    const lo = binForFreq(minHz, fftSize, sr);
    const hi = Math.min(binForFreq(maxHz, fftSize, sr), magnitude.length - 1);
    const peaks = [];

    for (let i = lo + 1; i < hi; i++) {
        if (magnitude[i] > magnitude[i - 1] && magnitude[i] > magnitude[i + 1]) {
            peaks.push({ bin: i, freq: freqForBin(i, fftSize, sr), amp: magnitude[i] });
        }
    }
    peaks.sort((a, b) => b.amp - a.amp);
    return peaks.slice(0, count);
}

function estimateRPM(magnitude, fftSize, sr) {
    const minFiring = LS2.firingFreq(LS2.operatingRpmRange[0]);
    const maxFiring = LS2.firingFreq(LS2.operatingRpmRange[1]);
    const peaks = findPeaks(magnitude, fftSize, sr, minFiring, maxFiring, 5);

    if (peaks.length === 0) return { rpm: null, confidence: 0 };

    const best = peaks[0];
    const maxAmp = Math.max(...magnitude);
    const confidence = maxAmp > 0 ? Math.min(best.amp / maxAmp, 1) : 0;
    const rpm = Math.round(LS2.rpmFromFiringFreq(best.freq));
    return { rpm, confidence: Math.round(confidence * 100) / 100 };
}

function computeEnvelope(samples, hopSize) {
    const frames = Math.floor(samples.length / hopSize);
    const env = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
        let sum = 0;
        const start = i * hopSize;
        const end = Math.min(start + hopSize, samples.length);
        for (let j = start; j < end; j++) sum += samples[j] * samples[j];
        env[i] = Math.sqrt(sum / (end - start));
    }
    return env;
}

function autocorrelation(signal, maxLag) {
    const N = signal.length;
    let mean = 0;
    for (let i = 0; i < N; i++) mean += signal[i];
    mean /= N;

    const result = new Float32Array(maxLag);
    let var0 = 0;
    for (let i = 0; i < N; i++) var0 += (signal[i] - mean) * (signal[i] - mean);

    if (var0 === 0) return result;

    for (let lag = 0; lag < maxLag; lag++) {
        let sum = 0;
        for (let i = 0; i < N - lag; i++) {
            sum += (signal[i] - mean) * (signal[i + lag] - mean);
        }
        result[lag] = sum / var0;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Fault detectors
// ---------------------------------------------------------------------------
function detectKnock(magnitude, fftSize, sr, samples, rpm) {
    const [lo, hi] = LS2.faults.knock.freqRange;
    let score = bandEnergyRatio(magnitude, fftSize, sr, lo, hi) * 2.5;

    if (rpm > 0) {
        const crankFreq = rpm / 60;
        const hopSize = 128;
        const env = computeEnvelope(samples, hopSize);
        const expectedLag = Math.round(sr / (hopSize * crankFreq));
        if (expectedLag > 0 && expectedLag < env.length) {
            const acf = autocorrelation(env, expectedLag + 10);
            if (expectedLag < acf.length) {
                score = bandEnergyRatio(magnitude, fftSize, sr, lo, hi) * 2.5 + Math.max(acf[expectedLag], 0) * 0.5;
            }
        }
    }
    return Math.min(score, 1);
}

function detectPistonSlap(magnitude, fftSize, sr) {
    const [lo, hi] = LS2.faults.piston_slap.freqRange;
    return Math.min(bandEnergyRatio(magnitude, fftSize, sr, lo, hi) * 2.0, 1);
}

function detectValveTrain(magnitude, fftSize, sr, fundamental) {
    const [lo, hi] = LS2.faults.valve_train.freqRange;
    const band = bandEnergyRatio(magnitude, fftSize, sr, lo, hi);
    const harm = fundamental > 0 ? harmonicEnergy(magnitude, fftSize, sr, fundamental, 6) : 0;
    return Math.min(Math.max(band - harm * 0.6, 0) * 3.5, 1);
}

function detectExhaustLeak(magnitude, fftSize, sr) {
    const [lo, hi] = LS2.faults.exhaust_leak.freqRange;
    return Math.min(bandEnergyRatio(magnitude, fftSize, sr, lo, hi) * 3.0, 1);
}

function detectBearing(magnitude, fftSize, sr, fundamental) {
    const [lo, hi] = LS2.faults.bearing.freqRange;
    const band = bandEnergyRatio(magnitude, fftSize, sr, lo, hi);
    const harm = fundamental > 0 ? harmonicEnergy(magnitude, fftSize, sr, fundamental, 8) : 0;
    return Math.min(Math.max(band - harm * 0.5, 0) * 3.0, 1);
}

function detectDetonation(magnitude, fftSize, sr) {
    const [lo, hi] = LS2.faults.detonation.freqRange;
    return Math.min(bandEnergyRatio(magnitude, fftSize, sr, lo, hi) * 4.0, 1);
}

function detectMisfire(samples, sr, rpm) {
    if (!rpm || rpm <= 0) return 0;
    const firingFreq = LS2.firingFreq(rpm);
    const hopSize = 64;
    const env = computeEnvelope(samples, hopSize);
    if (env.length < 10) return 0;

    const expectedLag = Math.round(sr / (hopSize * firingFreq));
    if (expectedLag <= 0 || expectedLag >= env.length) return 0;

    const acf = autocorrelation(env, expectedLag + 10);
    if (expectedLag >= acf.length) return 0;

    const regularity = acf[expectedLag];
    return Math.min(Math.max(1 - regularity, 0) * 0.8, 1);
}

// ---------------------------------------------------------------------------
// Spectrogram computation (STFT)
// ---------------------------------------------------------------------------
function computeSpectrogram(samples, sr, fftWindowSize, hopSize) {
    const numFrames = Math.floor((samples.length - fftWindowSize) / hopSize) + 1;
    const halfFFT = fftWindowSize / 2;
    const data = [];

    // Hann window
    const window = new Float32Array(fftWindowSize);
    for (let i = 0; i < fftWindowSize; i++) {
        window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (fftWindowSize - 1)));
    }

    for (let frame = 0; frame < numFrames; frame++) {
        const offset = frame * hopSize;
        const re = new Float64Array(fftWindowSize);
        const im = new Float64Array(fftWindowSize);
        for (let i = 0; i < fftWindowSize; i++) {
            re[i] = (samples[offset + i] || 0) * window[i];
        }
        fft(re, im, false);

        const mag = new Float32Array(halfFFT);
        for (let i = 0; i < halfFFT; i++) {
            mag[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]) / fftWindowSize;
        }
        data.push(mag);
    }

    return { data, numFrames, freqBins: halfFFT, sr, fftWindowSize, hopSize };
}

// ---------------------------------------------------------------------------
// Main analysis
// ---------------------------------------------------------------------------
async function analyzeAudio(file, onProgress) {
    onProgress("Dekoderar ljud...");
    const { samples: rawSamples, sampleRate: sr } = await decodeAudioFile(file);

    onProgress("Förbehandlar signal...");

    // Limit to 15 seconds from the middle
    const maxSamples = 15 * sr;
    let samples = rawSamples;
    if (samples.length > maxSamples) {
        const start = Math.floor((samples.length - maxSamples) / 2);
        samples = samples.slice(start, start + maxSamples);
    }

    // Trim silence
    samples = trimSilence(samples, sr, -30);
    const duration = samples.length / sr;
    if (duration < 0.5) {
        return { error: "Ljudklippet är för kort (< 0.5 s). Ladda upp ett längre klipp." };
    }

    // Bandpass 20-10000 Hz & normalize
    const padLen = nextPow2(samples.length);
    const padded = new Float32Array(padLen);
    for (let i = 0; i < samples.length; i++) padded[i] = samples[i];

    const filtered = bandpassFilter(padded, sr, 20, Math.min(10000, sr / 2 - 1));
    samples = normalize(filtered.slice(0, samples.length));

    onProgress("Beräknar frekvensspektrum...");

    // FFT
    const { magnitude, fftSize } = computeFFT(samples);

    // RPM
    const { rpm, confidence: rpmConf } = estimateRPM(magnitude, fftSize, sr);
    const fundamental = rpm ? LS2.firingFreq(rpm) : 0;

    // Dominant peaks
    const dominantFreqs = findPeaks(magnitude, fftSize, sr, 20, 10000, 8)
        .map(p => ({ frequency: Math.round(p.freq * 10) / 10, amplitude: Math.round(p.amp * 10000) / 10000 }));

    const harmRatio = fundamental > 0 ? harmonicEnergy(magnitude, fftSize, sr, fundamental, 8) : 0;

    onProgress("Kör feldiagnostik...");

    // Fault scores
    const scores = {
        knock: detectKnock(magnitude, fftSize, sr, samples, rpm),
        piston_slap: detectPistonSlap(magnitude, fftSize, sr),
        valve_train: detectValveTrain(magnitude, fftSize, sr, fundamental),
        exhaust_leak: detectExhaustLeak(magnitude, fftSize, sr),
        bearing: detectBearing(magnitude, fftSize, sr, fundamental),
        detonation: detectDetonation(magnitude, fftSize, sr),
        misfire: detectMisfire(samples, sr, rpm),
    };

    const faults = Object.entries(scores).map(([key, score]) => {
        const info = LS2.faults[key];
        const thresh = info.threshold;
        let status, severity;
        if (score >= thresh * 1.5) { status = "Detekterat"; severity = "high"; }
        else if (score >= thresh) { status = "Möjligt problem"; severity = "medium"; }
        else { status = "Normal"; severity = "low"; }
        return { type: info.label, score: Math.round(score * 1000) / 1000, threshold: thresh, status, severity, description: info.desc };
    }).sort((a, b) => b.score - a.score);

    const anyHigh = faults.some(f => f.severity === "high");
    const anyMedium = faults.some(f => f.severity === "medium");
    let overall, healthLevel;
    if (anyHigh) { overall = "Problem detekterat"; healthLevel = "danger"; }
    else if (anyMedium) { overall = "Möjliga avvikelser"; healthLevel = "warning"; }
    else { overall = "Motorn låter normal"; healthLevel = "healthy"; }

    const overallConf = Math.round(Math.min(rpmConf + 0.2, 1) * Math.min(duration / 3, 1) * 100) / 100;

    onProgress("Genererar visualiseringar...");

    // Spectrogram
    const spectWindowSize = nextPow2(Math.min(2048, samples.length));
    const spectHop = spectWindowSize / 4;
    const spectrogram = computeSpectrogram(samples, sr, spectWindowSize, spectHop);

    return {
        engine: LS2.name,
        estimated_rpm: rpm,
        rpm_confidence: rpmConf,
        overall_health: overall,
        health_level: healthLevel,
        overall_confidence: overallConf,
        harmonic_ratio: Math.round(harmRatio * 1000) / 1000,
        faults,
        dominant_frequencies: dominantFreqs,
        audio_duration: Math.round(duration * 100) / 100,
        // Raw data for visualization
        _viz: { magnitude, fftSize, sr, samples, spectrogram, scores, fundamental, rpm }
    };
}
