/**
 * Gait Emotion AI — Frontend Application
 * ========================================
 * Handles webcam streaming, video upload, and real-time
 * emotion prediction via the FastAPI backend.
 */

const API_BASE = window.location.origin;

// ── DOM Elements ──
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const statParams = document.getElementById('stat-params');
const statDevice = document.getElementById('stat-device');

const btnCamera = document.getElementById('btn-camera');
const btnUpload = document.getElementById('btn-upload');
const btnStop = document.getElementById('btn-stop');
const btnReset = document.getElementById('btn-reset');
const fileInput = document.getElementById('file-input');

const webcamVideo = document.getElementById('webcam-video');
const webcamCanvas = document.getElementById('webcam-canvas');
const videoOverlay = document.getElementById('video-overlay');
const progressSection = document.getElementById('progress-section');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');

const emotionDisplay = document.getElementById('emotion-display');
const emotionIcon = document.getElementById('emotion-icon');
const emotionLabel = document.getElementById('emotion-label');
const confidenceValue = document.getElementById('confidence-value');

const historyTimeline = document.getElementById('history-timeline');

// ── State ──
let webcamStream = null;
let captureInterval = null;
let isStreaming = false;
let predictionHistory = [];

const EMOTION_ICONS = {
    happy: '😊',
    sad: '😢',
    angry: '😠',
    neutral: '😐'
};

const EMOTION_LABELS = {
    happy: 'Happy',
    sad: 'Sad',
    angry: 'Angry',
    neutral: 'Neutral'
};

// ══════════════════════════════════════════════
// Initialization
// ══════════════════════════════════════════════

async function init() {
    await checkHealth();
    await fetchModelInfo();
    setupEventListeners();
}

async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE}/health`);
        const data = await res.json();

        statusDot.classList.add('online');
        statusDot.classList.remove('error');
        statusText.textContent = data.model_loaded ? 'Model Ready' : 'Demo Mode';
        statDevice.textContent = data.device || '—';
    } catch (err) {
        statusDot.classList.add('error');
        statusDot.classList.remove('online');
        statusText.textContent = 'Offline';
        console.error('Health check failed:', err);
    }
}

async function fetchModelInfo() {
    try {
        const res = await fetch(`${API_BASE}/model/info`);
        const data = await res.json();
        statParams.textContent = formatNumber(data.parameters);
    } catch (err) {
        console.error('Model info fetch failed:', err);
    }
}

function formatNumber(num) {
    if (num >= 1_000_000) return (num / 1_000_000).toFixed(1) + 'M';
    if (num >= 1_000) return (num / 1_000).toFixed(1) + 'K';
    return num?.toString() || '—';
}

// ══════════════════════════════════════════════
// Event Listeners
// ══════════════════════════════════════════════

function setupEventListeners() {
    btnCamera.addEventListener('click', toggleCamera);
    btnUpload.addEventListener('click', () => fileInput.click());
    btnStop.addEventListener('click', stopCamera);
    btnReset.addEventListener('click', resetPrediction);
    fileInput.addEventListener('change', handleFileUpload);
}

// ══════════════════════════════════════════════
// Webcam Streaming
// ══════════════════════════════════════════════

async function toggleCamera() {
    if (isStreaming) {
        stopCamera();
        return;
    }

    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: 'user' }
        });

        webcamVideo.srcObject = webcamStream;
        webcamVideo.classList.add('active');
        videoOverlay.classList.add('hidden');
        btnCamera.classList.add('active');
        btnStop.classList.remove('hidden');
        progressSection.classList.remove('hidden');

        isStreaming = true;

        // Reset buffer on server
        await fetch(`${API_BASE}/predict/reset`, { method: 'POST' });

        // Start capturing frames
        captureInterval = setInterval(captureAndPredict, 200); // 5 FPS

    } catch (err) {
        console.error('Camera access denied:', err);
        alert('Camera access denied. Please allow camera permissions.');
    }
}

function stopCamera() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(t => t.stop());
        webcamStream = null;
    }
    if (captureInterval) {
        clearInterval(captureInterval);
        captureInterval = null;
    }

    webcamVideo.classList.remove('active');
    webcamVideo.srcObject = null;
    videoOverlay.classList.remove('hidden');
    btnCamera.classList.remove('active');
    btnStop.classList.add('hidden');
    progressSection.classList.add('hidden');

    isStreaming = false;
}

async function captureAndPredict() {
    if (!isStreaming) return;

    const canvas = webcamCanvas;
    const ctx = canvas.getContext('2d');
    canvas.width = webcamVideo.videoWidth || 640;
    canvas.height = webcamVideo.videoHeight || 480;
    ctx.drawImage(webcamVideo, 0, 0);

    // Convert to base64
    const dataUrl = canvas.toDataURL('image/jpeg', 0.7);
    const base64 = dataUrl.split(',')[1];

    try {
        const res = await fetch(`${API_BASE}/predict/frame`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: base64 })
        });

        const data = await res.json();
        handlePredictionResponse(data);
    } catch (err) {
        console.error('Frame prediction error:', err);
    }
}

// ══════════════════════════════════════════════
// Video File Upload
// ══════════════════════════════════════════════

async function handleFileUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    // Reset UI
    progressSection.classList.remove('hidden');
    progressFill.style.width = '50%';
    progressText.textContent = `Processing ${file.name}...`;
    emotionLabel.textContent = 'Analyzing...';
    emotionIcon.textContent = '⏳';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch(`${API_BASE}/predict/video`, {
            method: 'POST',
            body: formData
        });

        const data = await res.json();
        progressFill.style.width = '100%';
        progressText.textContent = 'Analysis complete!';

        handlePredictionResponse(data);

        setTimeout(() => {
            progressSection.classList.add('hidden');
        }, 2000);
    } catch (err) {
        console.error('Video upload error:', err);
        progressText.textContent = 'Error processing video';
        emotionLabel.textContent = 'Error';
        emotionIcon.textContent = '❌';
    }

    fileInput.value = '';
}

// ══════════════════════════════════════════════
// Prediction Handling
// ══════════════════════════════════════════════

function handlePredictionResponse(data) {
    if (data.status === 'buffering') {
        // Update progress bar
        const progress = (data.progress || 0) * 100;
        progressFill.style.width = `${progress}%`;
        progressText.textContent = `Collecting frames: ${data.frames_collected}/${data.frames_needed}`;
        return;
    }

    if (data.status === 'predicted') {
        const emotion = data.smoothed_emotion || data.emotion;
        const confidence = data.confidence;

        // Update emotion display
        updateEmotionDisplay(emotion, confidence);

        // Update probability bars
        if (data.probabilities) {
            updateProbabilityBars(data.probabilities);
        }

        // Add to history
        addToHistory(emotion, confidence);

        // Reset progress for next cycle
        progressFill.style.width = '0%';
        progressText.textContent = 'Collecting next sequence...';
    }
}

function updateEmotionDisplay(emotion, confidence) {
    // Remove old classes
    emotionDisplay.className = 'emotion-display';
    emotionDisplay.classList.add(emotion);

    emotionIcon.textContent = EMOTION_ICONS[emotion] || '🎭';
    emotionIcon.style.animation = 'none';
    emotionIcon.offsetHeight; // trigger reflow
    emotionIcon.style.animation = 'bounce-in 0.5s ease';

    emotionLabel.textContent = EMOTION_LABELS[emotion] || emotion;
    confidenceValue.textContent = `${(confidence * 100).toFixed(1)}%`;
}

function updateProbabilityBars(probabilities) {
    for (const [emotion, prob] of Object.entries(probabilities)) {
        const bar = document.getElementById(`bar-${emotion}`);
        const val = document.getElementById(`prob-${emotion}`);
        if (bar) {
            bar.style.width = `${(prob * 100).toFixed(1)}%`;
        }
        if (val) {
            val.textContent = `${(prob * 100).toFixed(1)}%`;
        }
    }
}

function addToHistory(emotion, confidence) {
    predictionHistory.unshift({ emotion, confidence, time: new Date() });
    if (predictionHistory.length > 20) predictionHistory.pop();

    renderHistory();
}

function renderHistory() {
    if (predictionHistory.length === 0) {
        historyTimeline.innerHTML = '<div class="history-empty">No predictions yet</div>';
        return;
    }

    historyTimeline.innerHTML = predictionHistory
        .slice(0, 12)
        .map(p => {
            const icon = EMOTION_ICONS[p.emotion] || '🎭';
            const label = EMOTION_LABELS[p.emotion] || p.emotion;
            const conf = (p.confidence * 100).toFixed(0);
            return `<div class="history-chip ${p.emotion}">${icon} ${label} ${conf}%</div>`;
        })
        .join('');
}

async function resetPrediction() {
    // Reset server buffer
    try {
        await fetch(`${API_BASE}/predict/reset`, { method: 'POST' });
    } catch (err) { /* ignore */ }

    // Reset UI
    emotionDisplay.className = 'emotion-display';
    emotionIcon.textContent = '🎭';
    emotionLabel.textContent = 'Awaiting Input';
    confidenceValue.textContent = '—';

    ['happy', 'sad', 'angry', 'neutral'].forEach(em => {
        const bar = document.getElementById(`bar-${em}`);
        const val = document.getElementById(`prob-${em}`);
        if (bar) bar.style.width = '0%';
        if (val) val.textContent = '0%';
    });

    predictionHistory = [];
    renderHistory();

    progressFill.style.width = '0%';
    progressText.textContent = 'Collecting frames...';
}

// ── Start ──
document.addEventListener('DOMContentLoaded', init);
