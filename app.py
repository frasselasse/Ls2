"""
LS2 Engine Sound Analyzer
Analyzes video clips with car engine sounds to detect abnormalities
specialized for the GM LS2 6.0L V8 engine.
"""

import os
import uuid
import glob
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq
import librosa
import soundfile as sf
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "static", "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wav", ".mp3", ".flac", ".ogg"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
SAMPLE_RATE = 22050
MAX_ANALYSIS_DURATION = 15  # seconds

# ---------------------------------------------------------------------------
# LS2 Engine Profile
# ---------------------------------------------------------------------------
# The GM LS2 is a 6.0L pushrod V8 (4-stroke). Firing order: 1-8-7-2-6-5-4-3
# Firing frequency = (RPM / 60) * (cylinders / 2) = RPM / 60 * 4
# At idle (~650 RPM): firing freq ≈ 43 Hz

LS2_PROFILE = {
    "name": "GM LS2 6.0L V8",
    "cylinders": 8,
    "idle_rpm_range": (550, 800),
    "operating_rpm_range": (500, 6500),
    "firing_order": [1, 8, 7, 2, 6, 5, 4, 3],
    # Fault detection frequency bands (Hz) and thresholds
    "faults": {
        "knock": {
            "label": "Motorknack (Rod Knock)",
            "freq_range": (1000, 4000),
            "threshold": 0.30,
            "description_sv": "Knackande ljud från vevstakar/lager. Periodiska slag synkroniserade med varvtalet.",
        },
        "piston_slap": {
            "label": "Kolvslag (Piston Slap)",
            "freq_range": (1000, 3000),
            "threshold": 0.30,
            "description_sv": "Kolvspel som orsakar metalliskt klappande, vanligt vid kallstart.",
        },
        "valve_train": {
            "label": "Ventiltåg (Valve Train)",
            "freq_range": (800, 2500),
            "threshold": 0.28,
            "description_sv": "Onormalt ljud från ventillyftare, kamaxel eller vipparm.",
        },
        "exhaust_leak": {
            "label": "Avgasläcka (Exhaust Leak)",
            "freq_range": (2000, 8000),
            "threshold": 0.25,
            "description_sv": "Väsande/puffande ljud från otät avgasgrenrör eller packning.",
        },
        "bearing_noise": {
            "label": "Lagerljud (Bearing Noise)",
            "freq_range": (200, 1000),
            "threshold": 0.30,
            "description_sv": "Mullrande ljud från huvudlager eller vevstakslager.",
        },
        "detonation": {
            "label": "Detonation (Pre-ignition)",
            "freq_range": (5000, 9000),
            "threshold": 0.22,
            "description_sv": "Metalliskt pingljud från för tidig tändning eller felaktig bränsleblandning.",
        },
        "misfire": {
            "label": "Feltändning (Misfire)",
            "freq_range": None,  # detected via time-domain regularity
            "threshold": 0.30,
            "description_sv": "Oregelbunden förbränning – en eller flera cylindrar missar.",
        },
    },
}


def firing_frequency(rpm):
    """Calculate expected firing frequency for an LS2 V8."""
    return (rpm / 60.0) * (LS2_PROFILE["cylinders"] / 2)


def rpm_from_firing_freq(freq):
    """Derive RPM from firing frequency."""
    return (freq / (LS2_PROFILE["cylinders"] / 2)) * 60.0


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------

def extract_audio(video_path, output_path):
    """Extract audio from video file using moviepy."""
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        from moviepy import VideoFileClip

    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(output_path, fps=SAMPLE_RATE, logger=None)
    clip.close()


# ---------------------------------------------------------------------------
# Analysis Pipeline
# ---------------------------------------------------------------------------

def preprocess(y, sr):
    """Trim silence, bandpass filter 20Hz-10kHz, normalize."""
    y, _ = librosa.effects.trim(y, top_db=30)

    # Bandpass 20 Hz – 10 kHz
    nyq = sr / 2.0
    low = 20.0 / nyq
    high = min(10000.0 / nyq, 0.99)
    sos = signal.butter(5, [low, high], btype="band", output="sos")
    y = signal.sosfilt(sos, y)

    # Normalize
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    # Limit duration
    max_samples = int(MAX_ANALYSIS_DURATION * sr)
    if len(y) > max_samples:
        start = (len(y) - max_samples) // 2
        y = y[start : start + max_samples]

    return y


def estimate_rpm(magnitude, freqs):
    """Estimate RPM from the FFT magnitude spectrum."""
    min_rpm, max_rpm = LS2_PROFILE["operating_rpm_range"]
    min_firing = firing_frequency(min_rpm)
    max_firing = firing_frequency(max_rpm)

    mask = (freqs >= min_firing) & (freqs <= max_firing)
    if not np.any(mask):
        return None, 0.0

    sub_mag = magnitude[mask]
    sub_freq = freqs[mask]

    peaks, props = signal.find_peaks(sub_mag, prominence=np.max(sub_mag) * 0.15)
    if len(peaks) == 0:
        idx = np.argmax(sub_mag)
        dominant = sub_freq[idx]
        confidence = 0.4
    else:
        best = peaks[np.argmax(props["prominences"])]
        dominant = sub_freq[best]
        confidence = min(float(props["prominences"][np.argmax(props["prominences"])] / np.max(sub_mag)), 1.0)

    rpm = rpm_from_firing_freq(dominant)
    return round(rpm), round(confidence, 2)


def band_energy_ratio(magnitude, freqs, low, high):
    """Energy in [low, high] Hz relative to total energy."""
    total = np.sum(magnitude ** 2)
    if total == 0:
        return 0.0
    mask = (freqs >= low) & (freqs <= high)
    band = np.sum(magnitude[mask] ** 2)
    return float(band / total)


def harmonic_energy(magnitude, freqs, fundamental, n_harmonics=5):
    """Energy in harmonics of the fundamental (±5 Hz tolerance)."""
    total = np.sum(magnitude ** 2)
    if total == 0:
        return 0.0
    tol = 5.0
    harmonic_e = 0.0
    for h in range(1, n_harmonics + 1):
        center = fundamental * h
        mask = (freqs >= center - tol) & (freqs <= center + tol)
        harmonic_e += np.sum(magnitude[mask] ** 2)
    return float(harmonic_e / total)


def detect_knock(magnitude, freqs, y, sr, rpm):
    """Detect rod knock: periodic high-energy transients in 1-4 kHz."""
    lo, hi = LS2_PROFILE["faults"]["knock"]["freq_range"]
    ratio = band_energy_ratio(magnitude, freqs, lo, hi)

    # Check for periodicity at crank rotation frequency
    if rpm and rpm > 0:
        crank_freq = rpm / 60.0
        env = np.abs(librosa.stft(y, n_fft=512, hop_length=128)).mean(axis=0)
        acf = np.correlate(env - env.mean(), env - env.mean(), mode="full")
        acf = acf[len(acf) // 2 :]
        if np.max(acf) > 0:
            acf = acf / acf[0]
        expected_lag = int(sr / (128 * crank_freq)) if crank_freq > 0 else 0
        if expected_lag > 0 and expected_lag < len(acf):
            periodicity = float(acf[expected_lag])
            score = (ratio * 2.5 + max(periodicity, 0) * 0.5)
        else:
            score = ratio * 2.5
    else:
        score = ratio * 2.5

    return min(score, 1.0)


def detect_valve_train(magnitude, freqs, fundamental):
    """Detect valve train issues: excessive energy in 800-2500 Hz beyond harmonics."""
    lo, hi = LS2_PROFILE["faults"]["valve_train"]["freq_range"]
    band_ratio = band_energy_ratio(magnitude, freqs, lo, hi)
    harm_ratio = harmonic_energy(magnitude, freqs, fundamental, 6) if fundamental > 0 else 0
    # Valve train noise is the excess energy beyond what harmonics explain
    excess = max(band_ratio - harm_ratio * 0.6, 0)
    return min(excess * 3.5, 1.0)


def detect_exhaust_leak(magnitude, freqs):
    """Detect exhaust leak: elevated broadband energy in 2-8 kHz."""
    lo, hi = LS2_PROFILE["faults"]["exhaust_leak"]["freq_range"]
    ratio = band_energy_ratio(magnitude, freqs, lo, hi)
    return min(ratio * 3.0, 1.0)


def detect_bearing_noise(magnitude, freqs, fundamental):
    """Detect bearing noise: non-harmonic energy in 200-1000 Hz."""
    lo, hi = LS2_PROFILE["faults"]["bearing_noise"]["freq_range"]
    band_ratio = band_energy_ratio(magnitude, freqs, lo, hi)
    harm_ratio = harmonic_energy(magnitude, freqs, fundamental, 8) if fundamental > 0 else 0
    excess = max(band_ratio - harm_ratio * 0.5, 0)
    return min(excess * 3.0, 1.0)


def detect_detonation(magnitude, freqs):
    """Detect detonation: transient spikes in 5-9 kHz."""
    lo, hi = LS2_PROFILE["faults"]["detonation"]["freq_range"]
    ratio = band_energy_ratio(magnitude, freqs, lo, hi)
    return min(ratio * 4.0, 1.0)


def detect_misfire(y, sr, rpm):
    """Detect misfire via irregularity in firing pulse envelope."""
    if not rpm or rpm <= 0:
        return 0.0

    firing_freq = firing_frequency(rpm)
    expected_period = sr / firing_freq  # samples between firing pulses

    # Compute amplitude envelope
    hop = 64
    env = np.abs(librosa.stft(y, n_fft=256, hop_length=hop)).mean(axis=0)
    if len(env) < 10:
        return 0.0

    # Autocorrelation to check regularity
    env_centered = env - env.mean()
    acf = np.correlate(env_centered, env_centered, mode="full")
    acf = acf[len(acf) // 2 :]
    if acf[0] > 0:
        acf = acf / acf[0]

    expected_lag = int(expected_period / hop)
    if expected_lag <= 0 or expected_lag >= len(acf):
        return 0.0

    # A healthy engine has strong autocorrelation at the firing period
    regularity = float(acf[expected_lag])
    # Low regularity → possible misfire
    score = max(1.0 - regularity, 0) * 0.8
    return min(score, 1.0)


def detect_piston_slap(magnitude, freqs, y, sr):
    """Detect piston slap: similar to knock but typically lower amplitude."""
    lo, hi = LS2_PROFILE["faults"]["piston_slap"]["freq_range"]
    ratio = band_energy_ratio(magnitude, freqs, lo, hi)
    # Piston slap typically has a softer, more regular pattern
    return min(ratio * 2.0, 1.0)


def find_dominant_frequencies(magnitude, freqs, n=8):
    """Find the top N frequency peaks."""
    peaks, props = signal.find_peaks(magnitude, prominence=np.max(magnitude) * 0.05)
    if len(peaks) == 0:
        return []

    order = np.argsort(props["prominences"])[::-1][:n]
    result = []
    for idx in order:
        p = peaks[idx]
        result.append({"frequency": round(float(freqs[p]), 1), "amplitude": round(float(magnitude[p]), 4)})
    return result


def generate_spectrum_plot(magnitude, freqs, rpm, dominant_freqs, fault_scores, session_id):
    """Generate frequency spectrum plot."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    # Plot spectrum
    ax.plot(freqs, magnitude, color="#00d4ff", linewidth=0.5, alpha=0.9)
    ax.fill_between(freqs, magnitude, alpha=0.15, color="#00d4ff")

    # Mark expected harmonics if RPM is known
    if rpm and rpm > 0:
        fundamental = firing_frequency(rpm)
        for h in range(1, 7):
            f = fundamental * h
            if f < freqs[-1]:
                ax.axvline(f, color="#4caf50", alpha=0.6, linestyle="--", linewidth=1)
                if h == 1:
                    ax.text(f + 10, ax.get_ylim()[1] * 0.9, f"H{h} ({f:.0f} Hz)",
                            color="#4caf50", fontsize=8)
                else:
                    ax.text(f + 10, ax.get_ylim()[1] * (0.9 - h * 0.08), f"H{h}",
                            color="#4caf50", fontsize=7, alpha=0.7)

    # Shade fault regions for detected issues
    colors = {"knock": "#ff5252", "valve_train": "#ff9800", "exhaust_leak": "#ffeb3b",
              "bearing_noise": "#e040fb", "detonation": "#ff1744", "piston_slap": "#ff6e40"}
    for fault_key, score in fault_scores.items():
        info = LS2_PROFILE["faults"].get(fault_key, {})
        if score > info.get("threshold", 0.3) and info.get("freq_range"):
            lo, hi = info["freq_range"]
            c = colors.get(fault_key, "#ff5252")
            ax.axvspan(lo, hi, alpha=0.15, color=c, label=info.get("label", fault_key))

    # Mark dominant peaks
    for d in dominant_freqs[:5]:
        ax.plot(d["frequency"], d["amplitude"], "o", color="#ff9800", markersize=5)

    ax.set_xlabel("Frekvens (Hz)", color="#aaa", fontsize=11)
    ax.set_ylabel("Amplitud", color="#aaa", fontsize=11)
    ax.set_title(f"Frekvensspektrum – LS2 V8 (Uppskattat varvtal: {rpm or '?'} RPM)", color="#fff", fontsize=13)
    ax.set_xlim(0, 10000)
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")
    if any(s > LS2_PROFILE["faults"].get(k, {}).get("threshold", 0.3)
           for k, s in fault_scores.items() if LS2_PROFILE["faults"].get(k, {}).get("freq_range")):
        ax.legend(loc="upper right", fontsize=8, facecolor="#1a1a2e", edgecolor="#333", labelcolor="#ddd")

    path = os.path.join(RESULTS_DIR, f"spectrum_{session_id}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"/static/results/spectrum_{session_id}.png"


def generate_spectrogram_plot(y, sr, rpm, session_id):
    """Generate spectrogram plot."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    S = librosa.stft(y, n_fft=2048, hop_length=512)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    img = librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis="time", y_axis="hz",
                                    ax=ax, cmap="magma", vmin=-60, vmax=0)
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)

    ax.set_ylim(0, 10000)
    ax.set_xlabel("Tid (s)", color="#aaa", fontsize=11)
    ax.set_ylabel("Frekvens (Hz)", color="#aaa", fontsize=11)
    ax.set_title(f"Spektrogram – LS2 V8 (Uppskattat varvtal: {rpm or '?'} RPM)", color="#fff", fontsize=13)
    ax.tick_params(colors="#888")

    # Draw harmonic lines
    if rpm and rpm > 0:
        fundamental = firing_frequency(rpm)
        for h in range(1, 6):
            f = fundamental * h
            if f < 10000:
                ax.axhline(f, color="#4caf50", alpha=0.4, linestyle="--", linewidth=0.8)

    path = os.path.join(RESULTS_DIR, f"spectrogram_{session_id}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"/static/results/spectrogram_{session_id}.png"


def generate_waveform_plot(y, sr, session_id):
    """Generate waveform plot."""
    fig, ax = plt.subplots(figsize=(12, 3))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    t = np.arange(len(y)) / sr
    ax.plot(t, y, color="#00d4ff", linewidth=0.3, alpha=0.8)

    # Envelope
    hop = 256
    env = np.array([np.max(np.abs(y[i:i+hop])) for i in range(0, len(y) - hop, hop)])
    t_env = np.arange(len(env)) * hop / sr
    ax.plot(t_env, env, color="#ff9800", linewidth=1, alpha=0.7)
    ax.plot(t_env, -env, color="#ff9800", linewidth=1, alpha=0.7)

    ax.set_xlabel("Tid (s)", color="#aaa", fontsize=11)
    ax.set_ylabel("Amplitud", color="#aaa", fontsize=11)
    ax.set_title("Vågform med amplitudkuvert", color="#fff", fontsize=13)
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")

    path = os.path.join(RESULTS_DIR, f"waveform_{session_id}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"/static/results/waveform_{session_id}.png"


def analyze_audio(y, sr):
    """Run the full analysis pipeline on audio signal."""
    session_id = uuid.uuid4().hex[:12]

    # Preprocess
    y = preprocess(y, sr)
    duration = len(y) / sr

    if duration < 0.5:
        return {"error": "Ljudklippet är för kort (< 0.5 s). Ladda upp ett längre klipp."}

    # FFT
    N = len(y)
    yf = rfft(y)
    magnitude = np.abs(yf) / N
    freqs = rfftfreq(N, 1.0 / sr)

    # RPM estimation
    rpm, rpm_confidence = estimate_rpm(magnitude, freqs)

    # Firing frequency
    fundamental = firing_frequency(rpm) if rpm else 0

    # Dominant frequency peaks
    dominant_freqs = find_dominant_frequencies(magnitude, freqs)

    # Harmonic content ratio
    harm_ratio = harmonic_energy(magnitude, freqs, fundamental, 8) if fundamental > 0 else 0

    # Fault detection
    fault_scores = {
        "knock": detect_knock(magnitude, freqs, y, sr, rpm),
        "piston_slap": detect_piston_slap(magnitude, freqs, y, sr),
        "valve_train": detect_valve_train(magnitude, freqs, fundamental),
        "exhaust_leak": detect_exhaust_leak(magnitude, freqs),
        "bearing_noise": detect_bearing_noise(magnitude, freqs, fundamental),
        "detonation": detect_detonation(magnitude, freqs),
        "misfire": detect_misfire(y, sr, rpm),
    }

    # Build fault report
    faults = []
    for key, score in fault_scores.items():
        info = LS2_PROFILE["faults"][key]
        threshold = info["threshold"]
        if score >= threshold * 1.5:
            status = "Detekterat"
            severity = "high"
        elif score >= threshold:
            status = "Möjligt problem"
            severity = "medium"
        else:
            status = "Normal"
            severity = "low"

        faults.append({
            "type": info["label"],
            "score": round(score, 3),
            "threshold": threshold,
            "status": status,
            "severity": severity,
            "description": info["description_sv"],
        })

    # Sort: worst first
    faults.sort(key=lambda f: f["score"], reverse=True)

    # Overall assessment
    max_score = max(fault_scores.values()) if fault_scores else 0
    any_high = any(f["severity"] == "high" for f in faults)
    any_medium = any(f["severity"] == "medium" for f in faults)

    if any_high:
        overall = "Problem detekterat"
        health_level = "danger"
    elif any_medium:
        overall = "Möjliga avvikelser"
        health_level = "warning"
    else:
        overall = "Motorn låter normal"
        health_level = "healthy"

    overall_confidence = round(min(rpm_confidence + 0.2, 1.0) * (min(duration / 3.0, 1.0)), 2)

    # Generate visualizations
    spectrum_img = generate_spectrum_plot(magnitude, freqs, rpm, dominant_freqs, fault_scores, session_id)
    spectrogram_img = generate_spectrogram_plot(y, sr, rpm, session_id)
    waveform_img = generate_waveform_plot(y, sr, session_id)

    return {
        "engine": LS2_PROFILE["name"],
        "estimated_rpm": rpm,
        "rpm_confidence": rpm_confidence,
        "overall_health": overall,
        "health_level": health_level,
        "overall_confidence": overall_confidence,
        "harmonic_ratio": round(harm_ratio, 3),
        "faults": faults,
        "dominant_frequencies": dominant_freqs,
        "audio_duration": round(duration, 2),
        "spectrum_image": spectrum_img,
        "spectrogram_image": spectrogram_img,
        "waveform_image": waveform_img,
        "session_id": session_id,
    }


# ---------------------------------------------------------------------------
# Cleanup old results (older than 1 hour)
# ---------------------------------------------------------------------------

def cleanup_old_results():
    now = time.time()
    for f in glob.glob(os.path.join(RESULTS_DIR, "*.png")):
        if now - os.path.getmtime(f) > 3600:
            try:
                os.remove(f)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    cleanup_old_results()

    if "file" not in request.files:
        return jsonify({"error": "Ingen fil uppladdad."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Ingen fil vald."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Filformat {ext} stöds inte. Använd: {', '.join(sorted(ALLOWED_EXTENSIONS))}"}), 400

    # Save uploaded file
    uid = uuid.uuid4().hex[:8]
    upload_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(upload_path)

    try:
        # Extract audio if video
        if ext in AUDIO_EXTENSIONS:
            audio_path = upload_path
        else:
            audio_path = os.path.join(UPLOAD_DIR, f"{uid}.wav")
            extract_audio(upload_path, audio_path)

        # Load audio
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

        # Analyze
        result = analyze_audio(y, sr)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Analys misslyckades: {str(e)}"}), 500

    finally:
        # Cleanup uploaded files
        for p in [upload_path, os.path.join(UPLOAD_DIR, f"{uid}.wav")]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
