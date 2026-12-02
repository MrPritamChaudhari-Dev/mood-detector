const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const startBtn = document.getElementById('startBtn');
const scanBtn = document.getElementById('scanBtn');
const autoScanToggle = document.getElementById('autoScanToggle');
const statusChip = document.getElementById('statusChip');
const statusText = document.getElementById('statusText');
const scanFrame = document.getElementById('scanFrame');
const scanLine = document.getElementById('scanLine');
const noFaceMsg = document.getElementById('noFaceMsg');

const moodResult = document.getElementById('moodResult');
const moodEmoji = document.getElementById('moodEmoji');
const moodLabel = document.getElementById('moodLabel');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceValue = document.getElementById('confidenceValue');
const barsContainer = document.getElementById('bars');
const suggestionsBox = document.getElementById('suggestionsBox');
const suggestionsList = document.getElementById('suggestionsList');
const groundingLine = document.getElementById('groundingLine');
const logList = document.getElementById('logList');
const timestampEl = document.getElementById('timestamp');

let stream = null;
let autoScanInterval = null;
let scanning = false;

function setStatus(live, text) {
  statusChip.classList.toggle('live', live);
  statusText.textContent = text;
}

function tickClock() {
  timestampEl.textContent = new Date().toLocaleTimeString('en-GB');
}
setInterval(tickClock, 1000);
tickClock();

// ---------------------------------------------------------------------------
// Camera lifecycle
// ---------------------------------------------------------------------------
startBtn.addEventListener('click', async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    video.srcObject = stream;
    startBtn.disabled = true;
    startBtn.textContent = '● CAMERA LIVE';
    scanBtn.disabled = false;
    setStatus(true, 'CAMERA ACTIVE');
  } catch (err) {
    setStatus(false, 'CAMERA DENIED');
    alert('Could not access the camera. Please allow camera permission and try again.\n\n' + err.message);
  }
});

autoScanToggle.addEventListener('change', () => {
  if (autoScanToggle.checked) {
    if (!stream) { autoScanToggle.checked = false; return alert('Start the camera first.'); }
    runScan();
    autoScanInterval = setInterval(runScan, 4000);
  } else {
    clearInterval(autoScanInterval);
  }
});

scanBtn.addEventListener('click', runScan);

// ---------------------------------------------------------------------------
// Capture + predict
// ---------------------------------------------------------------------------
function captureFrame() {
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  // mirror to match the on-screen (flipped) preview
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.85);
}

async function runScan() {
  if (!stream || scanning) return;
  scanning = true;
  scanBtn.disabled = true;
  setStatus(true, 'SCANNING...');
  scanLine.classList.remove('paused');

  const imageData = captureFrame();

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageData })
    });
    const data = await res.json();

    if (!data.face_detected) {
      noFaceMsg.classList.add('show');
      setStatus(true, 'NO FACE DETECTED');
      setTimeout(() => noFaceMsg.classList.remove('show'), 2500);
    } else {
      noFaceMsg.classList.remove('show');
      renderResult(data);
      setStatus(true, 'SCAN COMPLETE');
    }
  } catch (err) {
    setStatus(false, 'SERVER ERROR');
    console.error(err);
  } finally {
    scanning = false;
    scanBtn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Render result to HUD
// ---------------------------------------------------------------------------
function renderResult(data) {
  document.documentElement.style.setProperty('--mood-color', data.color);
  scanFrame.classList.add('result-glow');

  moodResult.classList.add('has-result');
  moodEmoji.textContent = data.emoji;
  moodLabel.textContent = data.mood_label.toUpperCase();
  confidenceFill.style.width = data.confidence + '%';
  confidenceFill.style.background = data.color;
  confidenceValue.textContent = data.confidence + '%';

  // Emotion breakdown bars, sorted high to low
  barsContainer.innerHTML = '';
  const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  for (const [name, pct] of sorted) {
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <span class="bar-name">${name}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${pct}%; background:${data.color}"></span></span>
      <span class="bar-pct">${pct}%</span>
    `;
    barsContainer.appendChild(row);
  }

  // Suggestions
  if (data.suggestions && data.suggestions.length) {
    suggestionsBox.hidden = false;
    groundingLine.textContent = data.grounding_line || '';
    suggestionsList.innerHTML = '';
    data.suggestions.forEach(s => {
      const li = document.createElement('li');
      li.textContent = s;
      suggestionsList.appendChild(li);
    });
  } else {
    suggestionsBox.hidden = true;
  }

  addLogEntry(data.mood_label, data.confidence);
}

function addLogEntry(moodLabelText, confidence) {
  const emptyEntry = logList.querySelector('.log-empty');
  if (emptyEntry) emptyEntry.remove();

  const li = document.createElement('li');
  const time = new Date().toLocaleTimeString('en-GB');
  li.innerHTML = `<span>${time}</span><span class="log-mood">${moodLabelText} · ${confidence}%</span>`;
  logList.prepend(li);

  // keep log to last 8 entries
  const items = logList.querySelectorAll('li:not(.log-empty)');
  if (items.length > 8) items[items.length - 1].remove();
}
