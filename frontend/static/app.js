let ws = null;
let currentSource = null;
let isPaused = false;
let sourceDuration = 0;
let isLive = false;
let reconnectTimer = null;
let seeking = false;
let pausedPosition = 0;
let resizeMode = 'off';
let resizeW = 0;
let resizeH = 0;

const $ = (id) => document.getElementById(id);
const sourceInput = $('source-uri');
const connectBtn = $('connect-btn');
const disconnectBtn = $('disconnect-btn');
const statusEl = $('status');
const playerSection = $('player-section');
const videoFeed = $('video-feed');
const streamOverlay = $('stream-overlay');
const playBtn = $('play-btn');
const timeline = $('timeline');
const timeCurrent = $('time-current');
const timeTotal = $('time-total');
const modelSection = $('model-section');
const statsSection = $('stats-section');
const statFps = $('stat-fps');
const statDisplayFps = $('stat-display-fps');
const statLatency = $('stat-latency');
const statFrames = $('stat-frames');
const statPosition = $('stat-position');
const statInference = $('stat-inference');
const statDetections = $('stat-detections');

// ---- connect / disconnect ----

connectBtn.addEventListener('click', connectToSource);
sourceInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') connectToSource(); });
disconnectBtn.addEventListener('click', disconnectFromSource);

async function connectToSource() {
  const uri = sourceInput.value.trim();
  if (!uri) return;
  disconnectFromSource();
  setStatus('Fetching source info...');
  connectBtn.disabled = true;
  try {
    const resp = await fetch(`/api/source/info?source=${encodeURIComponent(uri)}`);
    if (!resp.ok) { setStatus(await resp.text() || `HTTP ${resp.status}`, true); connectBtn.disabled = false; return; }
    const info = await resp.json();
    currentSource = uri;
    isLive = info.is_live;
    sourceDuration = info.duration_sec;
    setStatus(`Connected — ${info.width}x${info.height} @ ${info.fps.toFixed(1)} fps${isLive ? ' (live)' : `, ${formatTime(sourceDuration)}`}`);
    playerSection.classList.remove('hidden');
    statsSection.classList.remove('hidden');
    modelSection.classList.remove('hidden');
    document.getElementById('resize-section').classList.remove('hidden');
    connectBtn.disabled = false;
    disconnectBtn.disabled = false;
    if (isLive || sourceDuration <= 0) { timeline.max = 1000; timeline.disabled = true; timeTotal.textContent = 'LIVE'; }
    else { timeline.max = Math.ceil(sourceDuration); timeline.disabled = false; timeTotal.textContent = formatTime(sourceDuration); }
    timeline.value = 0;
    timeCurrent.textContent = '00:00';
    streamOverlay.classList.add('hidden');
    isPaused = false;
    playBtn.innerHTML = '&#10074;&#10074;';
    startStream();
    connectWs();
    fetchModelList();
  } catch (err) { setStatus(`Error: ${err.message}`, true); connectBtn.disabled = false; }
}

function disconnectFromSource() {
  if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  currentSource = null;
  stopWs();
  stopStream();
  isPaused = false;
  seeking = false;
  pausedPosition = 0;
  playerSection.classList.add('hidden');
  statsSection.classList.add('hidden');
  modelSection.classList.add('hidden');
  document.getElementById('resize-section').classList.add('hidden');
  disconnectBtn.disabled = true;
  setStatus('Disconnected');
  const ms = document.getElementById('model-select');
  ms.innerHTML = '<option value="">Select a model...</option>';
  document.getElementById('model-status').textContent = '';
  document.getElementById('load-model-btn').disabled = false;
  document.getElementById('unload-model-btn').disabled = true;
}

// ---- MJPEG stream ----

function startStream(seekPos) {
  if (!currentSource) return;
  let url = `/api/stream?source=${encodeURIComponent(currentSource)}`;
  if (seekPos != null && seekPos > 0 && !isLive) url += `&seek=${seekPos}`;
  url += `&resize=${resizeMode}&rw=${resizeW}&rh=${resizeH}`;
  videoFeed.src = url;
  videoFeed.onerror = () => { streamOverlay.classList.remove('hidden'); };
  videoFeed.onload = () => { streamOverlay.classList.add('hidden'); };
}

function stopStream() {
  videoFeed.src = '';
  videoFeed.onerror = null;
  videoFeed.onload = null;
}

// ---- play/pause ----

playBtn.addEventListener('click', togglePlay);

function togglePlay() {
  if (!currentSource) return;
  isPaused = !isPaused;
  playBtn.innerHTML = isPaused ? '&#9654;' : '&#10074;&#10074;';
  if (isPaused) pauseStream();
  else startStream(pausedPosition);
}

function pauseStream(pos) {
  pausedPosition = pos != null ? pos : (parseFloat(statPosition.textContent) || 0);
  // freeze last frame via canvas snapshot
  try {
    const canvas = document.createElement('canvas');
    canvas.width = videoFeed.naturalWidth || 640;
    canvas.height = videoFeed.naturalHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoFeed, 0, 0);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
    videoFeed.src = dataUrl;
  } catch (_) {
    stopStream();
  }
}

// ---- timeline seek ----

timeline.addEventListener('input', () => {
  if (isLive || timeline.disabled) return;
  timeCurrent.textContent = formatTime(parseFloat(timeline.value));
});

timeline.addEventListener('change', () => {
  if (isLive || timeline.disabled || !currentSource) return;
  const sec = parseFloat(timeline.value);
  const wasPaused = isPaused;
  timeCurrent.textContent = formatTime(sec);
  if (wasPaused) {
    // load the frame at seek pos then freeze again
    seeking = true;
    stopStream();
    videoFeed.src = `/api/stream?source=${encodeURIComponent(currentSource)}&seek=${sec}`;
    videoFeed.onload = () => { pauseStream(sec); seeking = false; };
    videoFeed.onerror = () => { seeking = false; };
  } else {
    seeking = true;
    stopStream();
    videoFeed.src = `/api/stream?source=${encodeURIComponent(currentSource)}&seek=${sec}`;
    videoFeed.onerror = () => { streamOverlay.classList.remove('hidden'); };
    videoFeed.onload = () => { streamOverlay.classList.add('hidden'); seeking = false; };
    isPaused = false;
    playBtn.innerHTML = '&#10074;&#10074;';
  }
});

// ---- WebSocket stats ----

let wsGen = 0;

function connectWs() {
  stopWs();
  const gen = ++wsGen;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.source && msg.source !== currentSource) return;
      updateStats(msg);
    } catch (e) { /* ignore non-JSON */ }
  };
  ws.onclose = () => {
    ws = null;
    if (currentSource && gen === wsGen) {
      reconnectTimer = setTimeout(() => { if (gen === wsGen) connectWs(); }, 2000);
    }
  };
}

function stopWs() {
  wsGen++;
  if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
}

function updateStats(msg) {
  statFps.textContent = msg.fps ? Number(msg.fps).toFixed(1) : '--';
  statDisplayFps.textContent = msg.display_fps != null ? Number(msg.display_fps).toFixed(0) : '--';
  statLatency.textContent = msg.latency_ms != null ? Number(msg.latency_ms).toFixed(0) : '--';
  statFrames.textContent = msg.frame_count || msg.frames || 0;
  const pos = msg.position_sec || 0;
  statPosition.textContent = pos.toFixed(1);
  statInference.textContent = msg.inference_time_ms != null ? Number(msg.inference_time_ms).toFixed(0) : '--';
  statDetections.textContent = msg.detections != null ? msg.detections : 0;
  if (!isLive && !timeline.disabled && !seeking) {
    timeline.value = Math.min(pos, Number(timeline.max));
    timeCurrent.textContent = formatTime(pos);
  }
}

// ---- helpers ----

function setStatus(msg, isError) {
  statusEl.textContent = msg;
  statusEl.className = 'status-info' + (isError ? ' error' : '');
}

function formatTime(sec) {
  if (sec == null || isNaN(sec)) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

// ---- model management ----

let _modelCatalog = [];

async function fetchModelList() {
  try {
    const resp = await fetch('/api/models/list');
    if (!resp.ok) return;
    const data = await resp.json();
    _modelCatalog = data.available;
    populateModelSelect(data.available, data.loaded);
    updateModelStatus(data.loaded);
  } catch (_) {}
}

function _selectedModelInfo() {
  const sel = document.getElementById('model-select');
  return _modelCatalog.find(m => m.id === sel.value) || null;
}

document.getElementById('model-select').addEventListener('change', () => {
  const info = _selectedModelInfo();
  const del = document.getElementById('delete-model-btn');
  del.disabled = !info || info.size_mb == null;
});

function populateModelSelect(available, loaded) {
  const sel = document.getElementById('model-select');
  sel.innerHTML = '<option value="">Select a model...</option>';
  const groups = {};
  for (const m of available) {
    if (!groups[m.family]) groups[m.family] = [];
    groups[m.family].push(m);
  }
  for (const [family, models] of Object.entries(groups)) {
    const optgroup = document.createElement('optgroup');
    optgroup.label = family;
    for (const m of models) {
      const opt = document.createElement('option');
      opt.value = m.id;
      const sizeLabel = m.params_m < 10 ? m.params_m.toFixed(1) : m.params_m.toFixed(0);
      const weightStr = m.size_mb != null ? `, ${m.size_mb} MB` : '';
      let label = `${m.id}  (${sizeLabel}M params${weightStr})`;
      if (loaded.some(l => l.id === m.id)) {
        label += ' [active]';
        opt.style.fontWeight = 'bold';
      }
      if (m.size_mb != null) {
        opt.style.color = '#4caf50';
      }
      opt.textContent = label;
      optgroup.appendChild(opt);
    }
    sel.appendChild(optgroup);
  }
}

function updateModelStatus(loaded) {
  const statusEl = document.getElementById('model-status');
  const loadBtn = document.getElementById('load-model-btn');
  const unloadBtn = document.getElementById('unload-model-btn');
  if (loaded.length === 0) {
    statusEl.textContent = '';
    loadBtn.textContent = 'Load';
    loadBtn.disabled = false;
    unloadBtn.disabled = true;
  } else {
    const active = loaded[0];
    statusEl.textContent = `${active.id} (${active.task})`;
    loadBtn.textContent = 'Switch';
    loadBtn.disabled = false;
    unloadBtn.disabled = false;
  }
}

document.getElementById('load-model-btn').addEventListener('click', async () => {
  const sel = document.getElementById('model-select');
  const modelId = sel.value;
  if (!modelId) return;
  const statusEl = document.getElementById('model-status');
  const loadBtn = document.getElementById('load-model-btn');
  loadBtn.disabled = true;
  statusEl.textContent = 'Loading...';
  try {
    const listResp = await fetch('/api/models/list');
    const listData = await listResp.json();
    for (const loaded of listData.loaded) {
      if (loaded.id !== modelId) {
        await fetch('/api/models/unload', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({model_id: loaded.id}),
        });
      }
    }
    const resp = await fetch('/api/models/load', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_id: modelId}),
    });
    if (!resp.ok) { statusEl.textContent = `Error: ${resp.status}`; loadBtn.disabled = false; return; }
    await fetchModelList();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    loadBtn.disabled = false;
  }
});

document.getElementById('unload-model-btn').addEventListener('click', async () => {
  const statusEl = document.getElementById('model-status');
  const sel = document.getElementById('model-select');
  const unloadBtn = document.getElementById('unload-model-btn');
  unloadBtn.disabled = true;
  statusEl.textContent = 'Unloading...';
  try {
    const resp = await fetch('/api/models/list');
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.loaded.length === 0) return;
    const modelId = data.loaded[0].id;
    const r2 = await fetch('/api/models/unload', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_id: modelId}),
    });
    if (!r2.ok) { statusEl.textContent = `Error: ${r2.status}`; unloadBtn.disabled = false; return; }
    await fetchModelList();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    unloadBtn.disabled = false;
  }
});

document.getElementById('delete-model-btn').addEventListener('click', async () => {
  const info = _selectedModelInfo();
  if (!info || info.size_mb == null) return;
  if (!window.confirm(`Delete ${info.id} weight file (${info.size_mb} MB)?`)) return;
  const statusEl = document.getElementById('model-status');
  const delBtn = document.getElementById('delete-model-btn');
  delBtn.disabled = true;
  statusEl.textContent = 'Deleting...';
  try {
    const resp = await fetch(`/api/models/${info.id}`, { method: 'DELETE' });
    if (!resp.ok) { statusEl.textContent = `Error: ${resp.status}`; delBtn.disabled = false; return; }
    await fetchModelList();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    delBtn.disabled = false;
  }
});

// ---- resize controls ----

document.getElementById('resize-mode').addEventListener('change', function() {
  const mode = this.value;
  document.getElementById('resize-preset').classList.toggle('hidden', mode !== 'preset');
  document.getElementById('resize-ar').classList.toggle('hidden', mode !== 'ar');
  document.getElementById('resize-custom').classList.toggle('hidden', mode !== 'custom');
});

document.getElementById('apply-resize-btn').addEventListener('click', async function() {
  const mode = document.getElementById('resize-mode').value;
  resizeMode = mode;
  if (mode === 'preset') {
    const val = document.getElementById('resize-preset').value;
    const parts = val.split('x');
    resizeW = parseInt(parts[0]);
    resizeH = parseInt(parts[1]);
  } else if (mode === 'ar') {
    const val = document.getElementById('resize-ar').value;
    const parts = val.split(':');
    resizeW = parseInt(parts[0]);
    resizeH = parseInt(parts[1]);
  } else if (mode === 'custom') {
    resizeW = parseInt(document.getElementById('resize-width').value) || 0;
    resizeH = parseInt(document.getElementById('resize-height').value) || 0;
  } else {
    resizeW = 0;
    resizeH = 0;
  }
  try {
    await fetch('/api/stream/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({resize_mode: mode, resize_w: resizeW, resize_h: resizeH}),
    });
  } catch (_) {}
  if (currentSource) {
    const wasPaused = isPaused;
    const currentPos = parseFloat(statPosition.textContent) || 0;
    stopStream();
    if (wasPaused) {
      pausedPosition = currentPos;
      startStream(pausedPosition);
    } else {
      startStream(currentPos > 0 ? currentPos : undefined);
    }
  }
});
