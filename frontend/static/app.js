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
let selectedTask = 'detect';
let engineType = 'threaded';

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
const filterSection = $('filter-section');
const filterTaskType = $('filter-task-type');
const engineSelect = $('engine-select');
const engineStatus = $('engine-status');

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
    fetchEngineConfig();
    connectBtn.disabled = false;
    disconnectBtn.disabled = false;
    if (isLive || sourceDuration <= 0) { timeline.max = 1000; timeline.disabled = true; timeTotal.textContent = 'LIVE'; }
    else { timeline.max = Math.ceil(sourceDuration); timeline.disabled = false; timeTotal.textContent = formatTime(sourceDuration); }
    timeline.value = 0;
    timeCurrent.textContent = '00:00';
    streamOverlay.classList.add('hidden');
    isPaused = false;
    playBtn.innerHTML = '&#10074;&#10074;';
    await fetchEngineConfig();
    startStream();
    connectWs();
    fetchModelList(selectedTask);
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
  engineStatus.textContent = '';
  disconnectBtn.disabled = true;
  setStatus('Disconnected');
  (async () => {
    try {
      const resp = await fetch('/api/models/list');
      if (resp.ok) {
        const data = await resp.json();
        for (const loaded of data.loaded) {
          await fetch('/api/models/unload', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({model_id: loaded.id}),
          });
        }
      }
    } catch (_) {}
  })();
  document.getElementById('model-select').innerHTML = '<option value="">Select a model...</option>';
  document.getElementById('model-status').textContent = '';
  document.getElementById('load-model-btn').disabled = false;
  document.getElementById('unload-model-btn').disabled = true;
  filterSection.classList.add('hidden');
  filterTaskType.textContent = '';
}

// ---- MJPEG stream ----

function startStream(seekPos) {
  if (!currentSource) return;
  let url = `/api/stream?source=${encodeURIComponent(currentSource)}`;
  if (seekPos != null && seekPos > 0 && !isLive) url += `&seek=${seekPos}`;
  url += `&resize=${resizeMode}&rw=${resizeW}&rh=${resizeH}`;
  if (engineType) url += `&engine=${engineType}`;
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
  const wsUrl = `${proto}//${location.host}/ws/stream${currentSource ? `?source=${encodeURIComponent(currentSource)}` : ''}`;
  ws = new WebSocket(wsUrl);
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
  if (msg.task_type && filterSection && !filterSection.classList.contains('hidden')) {
    filterTaskType.innerHTML = `Task: <span class="task-type-value">${msg.task_type}</span>`;
  }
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

// ---- task selector ----

document.querySelectorAll('.task-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.task-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedTask = btn.dataset.task;
    _currentFilterModelId = null;
    filterSection.classList.add('hidden');
    document.getElementById('model-select').innerHTML = '<option value="">Select a model...</option>';
    document.getElementById('load-model-btn').disabled = false;
    document.getElementById('unload-model-btn').disabled = true;
    document.getElementById('model-status').textContent = '';
    document.getElementById('tracker-algo-row').classList.toggle('hidden', selectedTask !== 'tracking');
    if (currentSource) fetchModelList(selectedTask);
  });
});

document.getElementById('filter-trk-algorithm').addEventListener('change', () => {
  _showTrackerParams(document.getElementById('filter-trk-algorithm').value);
  if (_currentFilterModelId) _sendTrackingFilter(_currentFilterModelId);
});

// ---- model management ----

let _modelCatalog = [];

async function fetchModelList(task) {
  try {
    let url = '/api/models/list';
    let filterTask = task;
    if (task === 'tracking') filterTask = 'detect';
    if (filterTask) url += `?task=${encodeURIComponent(filterTask)}`;
    const resp = await fetch(url);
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
  document.getElementById('delete-model-btn').disabled = !info || info.size_mb == null;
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
  if (loaded.length > 0) {
    sel.value = loaded[0].id;
  }
}

function updateModelStatus(loaded) {
  const statusEl = document.getElementById('model-status');
  const loadBtn = document.getElementById('load-model-btn');
  const unloadBtn = document.getElementById('unload-model-btn');
  const delBtn = document.getElementById('delete-model-btn');
  if (loaded.length === 0) {
    statusEl.textContent = '';
    loadBtn.textContent = 'Load';
    loadBtn.disabled = false;
    unloadBtn.disabled = true;
    delBtn.disabled = true;
  } else {
    const active = loaded[0];
    statusEl.textContent = `${active.id} (${active.task})`;
    loadBtn.textContent = 'Switch';
    loadBtn.disabled = false;
    unloadBtn.disabled = false;
    delBtn.disabled = active.size_mb == null;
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
    // unload any loaded model first so engine picks up fresh config
    const listResp = await fetch('/api/models/list');
    const listData = await listResp.json();
    for (const loaded of listData.loaded) {
      await fetch('/api/models/unload', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model_id: loaded.id}),
      });
    }
    const config = { _task_type: selectedTask };
    if (selectedTask === 'tracking') {
      const algo = document.getElementById('filter-trk-algorithm').value;
      if (algo) {
        config.tracker_type = algo;
        const tc = {};
        if (algo === 'bytetrack') {
          tc.track_buffer = parseInt(document.getElementById('filter-trk-track-buffer').value);
          tc.min_hits = parseInt(document.getElementById('filter-trk-min-hits').value);
          tc.match_threshold = parseFloat(document.getElementById('filter-trk-match-thresh').value) / 100;
          tc.high_threshold = parseFloat(document.getElementById('filter-trk-high-thresh').value) / 100;
        } else if (algo === 'centroid') {
          tc.max_distance = parseFloat(document.getElementById('filter-trk-max-dist').value);
          tc.max_frames_missed = parseInt(document.getElementById('filter-trk-max-missed').value);
          tc.min_hits = parseInt(document.getElementById('filter-trk-cent-min-hits').value);
        }
        config.tracker_config = tc;
      }
    }
    const resp = await fetch('/api/models/load-with-config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_id: modelId, config: config}),
    });
    if (!resp.ok) {
      // fallback to plain load then patch config via filter
      const resp2 = await fetch('/api/models/load', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model_id: modelId}),
      });
      if (!resp2.ok) { statusEl.textContent = `Error: ${resp2.status}`; loadBtn.disabled = false; return; }
      // patch _task_type so engine uses the right task
      await fetch(`/api/models/${modelId}/filter`, {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ _task_type: selectedTask }),
      }).catch(() => {});
    }
    await fetchModelList(selectedTask);
    loadTaskConfig(modelId);
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    loadBtn.disabled = false;
  }
});

document.getElementById('unload-model-btn').addEventListener('click', async () => {
  const statusEl = document.getElementById('model-status');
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
    await fetchModelList(selectedTask);
    filterSection.classList.add('hidden');
    filterTaskType.textContent = '';
    _currentFilterModelId = null;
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
    await fetchModelList(selectedTask);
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

// ---- engine controls ----

document.getElementById('apply-engine-btn').addEventListener('click', async function() {
  const newEngine = engineSelect.value;
  engineType = newEngine;
  engineStatus.textContent = 'Switching...';
  try {
    await fetch('/api/engine/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode: newEngine}),
    });
    if (currentSource) {
      const resp = await fetch('/api/engine/switch', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({source: currentSource, engine: newEngine}),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        engineStatus.textContent = `Switch failed: ${resp.status}`;
        return;
      }
      engineStatus.textContent = `Switched to ${newEngine}`;
      setTimeout(() => { engineStatus.textContent = ''; }, 3000);
      // Restart stream with new engine
      const currentPos = parseFloat(statPosition.textContent) || 0;
      startStream(currentPos > 0 ? currentPos : undefined);
      fetchModelList(selectedTask);
    } else {
      engineStatus.textContent = `Default: ${newEngine}`;
      setTimeout(() => { engineStatus.textContent = ''; }, 2000);
    }
  } catch (err) {
    engineStatus.textContent = `Error: ${err.message}`;
  }
});

async function fetchEngineConfig() {
  try {
    const resp = await fetch('/api/engine/config');
    if (resp.ok) {
      const data = await resp.json();
      engineType = data.mode;
      engineSelect.value = data.mode;
    }
  } catch (_) {}
}

// ---- per-task config ----

let _currentFilterModelId = null;

function _showConfigPanel(taskType) {
  document.querySelectorAll('.task-config').forEach(el => el.classList.add('hidden'));
  const panel = document.getElementById(`config-${taskType}`);
  if (panel) panel.classList.remove('hidden');
}

async function loadTaskConfig(modelId) {
  _currentFilterModelId = modelId;
  _showConfigPanel(selectedTask);
  try {
    const [classesResp, filterResp] = await Promise.all([
      fetch(`/api/models/${modelId}/classes`),
      fetch(`/api/models/${modelId}/filter`),
    ]);
    if (!classesResp.ok || !filterResp.ok) {
      filterSection.classList.add('hidden');
      return;
    }
    const classesData = await classesResp.json();
    const filterData = await filterResp.json();
    const classNames = classesData.classes || {};
    const enabled = filterData.enabled || {};
    const thresholds = filterData.thresholds || {};
    const colors = filterData.colors || {};
    filterSection.classList.remove('hidden');

    if (selectedTask === 'detect') {
      _setupDetectConfig(modelId, classNames, enabled, thresholds, colors, filterData);
    } else if (selectedTask === 'segment') {
      _setupSegmentConfig(modelId, classNames, enabled, thresholds, colors, filterData);
    } else if (selectedTask === 'pose') {
      _setupPoseConfig(modelId, filterData);
    } else if (selectedTask === 'tracking') {
      _setupTrackingConfig(modelId, classNames, enabled, thresholds, colors, filterData);
    }
  } catch (_) {
    filterSection.classList.add('hidden');
  }
}

// ---- Detection config ----

function _setupDetectConfig(modelId, classNames, enabled, thresholds, colors, filterData) {
  const list = document.getElementById('filter-list');
  _renderClassFilter(list, classNames, enabled, thresholds, colors, 'detect');
  const nmsIou = document.getElementById('filter-nms-iou');
  const nmsIouVal = document.getElementById('filter-nms-iou-value');
  const nmsConf = document.getElementById('filter-nms-conf');
  const nmsConfVal = document.getElementById('filter-nms-conf-value');
  nmsIou.value = Math.round((filterData.nms_iou || 0) * 100);
  nmsIouVal.textContent = (filterData.nms_iou || 0).toFixed(2);
  nmsConf.value = Math.round((filterData.nms_conf || 0) * 100);
  nmsConfVal.textContent = (filterData.nms_conf || 0).toFixed(2);
  _wireDetectSliders(modelId);
  _wireSelectAll('filter-select-all', 'filter-list', modelId, 'detect');
  _wireDeselectAll('filter-deselect-all', 'filter-list', modelId, 'detect');
}

function _wireDetectSliders(modelId) {
  const nmsIou = document.getElementById('filter-nms-iou');
  const nmsIouVal = document.getElementById('filter-nms-iou-value');
  const nmsConf = document.getElementById('filter-nms-conf');
  const nmsConfVal = document.getElementById('filter-nms-conf-value');
  nmsIou.oninput = () => { nmsIouVal.textContent = (parseFloat(nmsIou.value) / 100).toFixed(2); };
  nmsIou.onchange = () => _sendDetectFilter(modelId);
  nmsConf.oninput = () => { nmsConfVal.textContent = (parseFloat(nmsConf.value) / 100).toFixed(2); };
  nmsConf.onchange = () => _sendDetectFilter(modelId);
}

function _sendDetectFilter(modelId) {
  _sendClassFilter(modelId, 'filter-list', 'filter-nms-iou', 'filter-nms-conf');
}

// ---- Segmentation config ----

function _setupSegmentConfig(modelId, classNames, enabled, thresholds, colors, filterData) {
  const list = document.getElementById('filter-seg-list');
  _renderClassFilter(list, classNames, enabled, thresholds, colors, 'segment');
  const nmsConf = document.getElementById('filter-seg-nms-conf');
  const nmsConfVal = document.getElementById('filter-seg-nms-conf-value');
  const opacity = document.getElementById('filter-opacity');
  const opacityVal = document.getElementById('filter-opacity-value');
  nmsConf.value = Math.round((filterData.nms_conf || 0) * 100);
  nmsConfVal.textContent = (filterData.nms_conf || 0).toFixed(2);
  opacity.value = Math.round((filterData.opacity || 0.4) * 100);
  opacityVal.textContent = (filterData.opacity || 0.4).toFixed(2);
  nmsConf.oninput = () => { nmsConfVal.textContent = (parseFloat(nmsConf.value) / 100).toFixed(2); };
  nmsConf.onchange = () => _sendSegmentFilter(modelId);
  opacity.oninput = () => { opacityVal.textContent = (parseFloat(opacity.value) / 100).toFixed(2); };
  opacity.onchange = () => _sendSegmentFilter(modelId);
  _wireSelectAll('filter-seg-select-all', 'filter-seg-list', modelId, 'segment');
  _wireDeselectAll('filter-seg-deselect-all', 'filter-seg-list', modelId, 'segment');
}

function _sendSegmentFilter(modelId) {
  const list = document.getElementById('filter-seg-list');
  const { enabled, thresholds } = _readClassFilter(list);
  const nms_conf = parseFloat(document.getElementById('filter-seg-nms-conf').value) / 100;
  const opacity = parseFloat(document.getElementById('filter-opacity').value) / 100;
  fetch(`/api/models/${modelId}/filter`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled, thresholds, nms_conf, opacity }),
  }).catch(() => {});
}

// ---- Pose config ----

function _setupPoseConfig(modelId, filterData) {
  const kpConf = document.getElementById('filter-keypoint-conf');
  const kpConfVal = document.getElementById('filter-keypoint-conf-value');
  const showSkel = document.getElementById('filter-show-skeleton');
  kpConf.value = Math.round((filterData.keypoint_conf || 0) * 100);
  kpConfVal.textContent = (filterData.keypoint_conf || 0).toFixed(2);
  showSkel.checked = filterData.show_skeleton !== false;
  kpConf.oninput = () => { kpConfVal.textContent = (parseFloat(kpConf.value) / 100).toFixed(2); };
  kpConf.onchange = () => _sendPoseFilter(modelId);
  showSkel.onchange = () => _sendPoseFilter(modelId);
}

function _sendPoseFilter(modelId) {
  const keypoint_conf = parseFloat(document.getElementById('filter-keypoint-conf').value) / 100;
  const show_skeleton = document.getElementById('filter-show-skeleton').checked;
  fetch(`/api/models/${modelId}/filter`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ keypoint_conf, show_skeleton }),
  }).catch(() => {});
}

// ---- Tracking config ----

function _showTrackerParams(algo) {
  document.getElementById('filter-trk-byte-params').classList.toggle('hidden', algo !== 'bytetrack');
  document.getElementById('filter-trk-centroid-params').classList.toggle('hidden', algo !== 'centroid');
}

function _wireTrackerSliders(modelId) {
  const sliders = [
    { id: 'filter-trk-track-buffer', valId: 'filter-trk-track-buffer-value' },
    { id: 'filter-trk-min-hits', valId: 'filter-trk-min-hits-value' },
    { id: 'filter-trk-match-thresh', valId: 'filter-trk-match-thresh-value' },
    { id: 'filter-trk-high-thresh', valId: 'filter-trk-high-thresh-value' },
    { id: 'filter-trk-max-dist', valId: 'filter-trk-max-dist-value' },
    { id: 'filter-trk-max-missed', valId: 'filter-trk-max-missed-value' },
    { id: 'filter-trk-cent-min-hits', valId: 'filter-trk-cent-min-hits-value' },
    { id: 'filter-trk-nms-iou', valId: 'filter-trk-nms-iou-value' },
    { id: 'filter-trk-nms-conf', valId: 'filter-trk-nms-conf-value' },
  ];
  for (const { id, valId } of sliders) {
    const el = document.getElementById(id);
    const val = document.getElementById(valId);
    if (!el || !val) continue;
    const isPct = id.includes('thresh') || id.includes('iou') || id.includes('conf');
    el.oninput = () => {
      val.textContent = isPct ? (parseFloat(el.value) / 100).toFixed(2) : el.value;
    };
    el.onchange = () => _sendTrackingFilter(modelId);
  }
}

function _setupTrackingConfig(modelId, classNames, enabled, thresholds, colors, filterData) {
  const algo = document.getElementById('filter-trk-algorithm');
  algo.value = filterData.tracker_type || '';
  _showTrackerParams(algo.value);

  const setSlider = (id, val, isPct) => {
    const el = document.getElementById(id);
    const valEl = document.getElementById(id + '-value');
    if (!el) return;
    if (isPct) {
      el.value = Math.round((val || 0) * 100);
      if (valEl) valEl.textContent = (val || 0).toFixed(2);
    } else {
      el.value = val || 0;
      if (valEl) valEl.textContent = val || 0;
    }
  };
  const tc = filterData.tracker_config || {};
  setSlider('filter-trk-track-buffer', tc.track_buffer, false);
  setSlider('filter-trk-min-hits', tc.min_hits, false);
  setSlider('filter-trk-match-thresh', tc.match_threshold, true);
  setSlider('filter-trk-high-thresh', tc.high_threshold, true);
  setSlider('filter-trk-max-dist', tc.max_distance, false);
  setSlider('filter-trk-max-missed', tc.max_frames_missed, false);
  setSlider('filter-trk-cent-min-hits', tc.min_hits, false);

  const list = document.getElementById('filter-trk-list');
  _renderClassFilter(list, classNames, enabled, thresholds, colors, 'tracking');
  const nmsIou = document.getElementById('filter-trk-nms-iou');
  const nmsIouVal = document.getElementById('filter-trk-nms-iou-value');
  const nmsConf = document.getElementById('filter-trk-nms-conf');
  const nmsConfVal = document.getElementById('filter-trk-nms-conf-value');
  nmsIou.value = Math.round((filterData.nms_iou || 0) * 100);
  nmsIouVal.textContent = (filterData.nms_iou || 0).toFixed(2);
  nmsConf.value = Math.round((filterData.nms_conf || 0) * 100);
  nmsConfVal.textContent = (filterData.nms_conf || 0).toFixed(2);
  _wireTrackerSliders(modelId);
  _wireSelectAll('filter-trk-select-all', 'filter-trk-list', modelId, 'tracking');
  _wireDeselectAll('filter-trk-deselect-all', 'filter-trk-list', modelId, 'tracking');
}

function _sendTrackingFilter(modelId) {
  const list = document.getElementById('filter-trk-list');
  const { enabled, thresholds } = _readClassFilter(list);
  const nms_iou = parseFloat(document.getElementById('filter-trk-nms-iou').value) / 100;
  const nms_conf = parseFloat(document.getElementById('filter-trk-nms-conf').value) / 100;
  const algo = document.getElementById('filter-trk-algorithm').value;
  const body = { enabled, thresholds, nms_iou, nms_conf };
  if (algo) {
    body.tracker_type = algo;
    const tc = {};
    if (algo === 'bytetrack') {
      tc.track_buffer = parseInt(document.getElementById('filter-trk-track-buffer').value);
      tc.min_hits = parseInt(document.getElementById('filter-trk-min-hits').value);
      tc.match_threshold = parseFloat(document.getElementById('filter-trk-match-thresh').value) / 100;
      tc.high_threshold = parseFloat(document.getElementById('filter-trk-high-thresh').value) / 100;
    } else if (algo === 'centroid') {
      tc.max_distance = parseFloat(document.getElementById('filter-trk-max-dist').value);
      tc.max_frames_missed = parseInt(document.getElementById('filter-trk-max-missed').value);
      tc.min_hits = parseInt(document.getElementById('filter-trk-cent-min-hits').value);
    }
    body.tracker_config = tc;
  }
  fetch(`/api/models/${modelId}/filter`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).catch(() => {});
}

// ---- shared filter utilities ----

function _renderClassFilter(container, classNames, enabled, thresholds, colors, prefix) {
  container.innerHTML = '';
  const keys = Object.keys(classNames).sort((a, b) => Number(a) - Number(b));
  if (keys.length === 0) {
    container.innerHTML = '<p class="config-note">No classes available</p>';
    return;
  }
  for (const id of keys) {
    const name = classNames[id];
    const isChecked = enabled[id] !== false;
    const threshold = thresholds[id] != null ? Number(thresholds[id]) : 0;
    const rgb = colors ? colors[id] : null;
    const item = document.createElement('div');
    item.className = 'filter-item';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = isChecked;
    checkbox.dataset.classId = id;
    checkbox.dataset.prefix = prefix;
    const colorSwatch = document.createElement('span');
    colorSwatch.className = 'color-swatch';
    if (rgb) colorSwatch.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    const idSpan = document.createElement('span');
    idSpan.className = 'class-id';
    idSpan.textContent = id;
    const label = document.createElement('label');
    label.textContent = name;
    const threshInput = document.createElement('input');
    threshInput.type = 'number';
    threshInput.className = 'class-threshold';
    threshInput.min = 0;
    threshInput.max = 1;
    threshInput.step = 0.05;
    threshInput.value = threshold || '';
    threshInput.placeholder = 'conf';
    item.appendChild(checkbox);
    item.appendChild(colorSwatch);
    item.appendChild(idSpan);
    item.appendChild(label);
    item.appendChild(threshInput);
    container.appendChild(item);
  }
  _wireFilterItems(container, prefix);
}

function _wireFilterItems(container, prefix) {
  container.querySelectorAll('input[type="checkbox"]').forEach(cb => {
    cb.addEventListener('change', () => _scheduleTaskFilter(prefix));
  });
  container.querySelectorAll('.class-threshold').forEach(inp => {
    inp.addEventListener('change', () => _scheduleTaskFilter(prefix));
  });
}

let _filterTimers = {};

function _scheduleTaskFilter(prefix) {
  if (_filterTimers[prefix]) clearTimeout(_filterTimers[prefix]);
  _filterTimers[prefix] = setTimeout(() => _sendTaskFilter(prefix), 300);
}

function _sendTaskFilter(prefix) {
  if (!_currentFilterModelId) return;
  const map = {
    'detect': _sendDetectFilter,
    'segment': _sendSegmentFilter,
    'tracking': _sendTrackingFilter,
  };
  const fn = map[prefix];
  if (fn) fn(_currentFilterModelId);
}

function _readClassFilter(container) {
  const enabled = {};
  const thresholds = {};
  container.querySelectorAll('.filter-item').forEach(item => {
    const cb = item.querySelector('input[type="checkbox"]');
    const th = item.querySelector('.class-threshold');
    const id = cb.dataset.classId;
    enabled[id] = cb.checked;
    const val = parseFloat(th.value);
    if (!isNaN(val) && val > 0) thresholds[id] = val;
  });
  return { enabled, thresholds };
}

function _sendClassFilter(modelId, listId, iouId, confId) {
  const list = document.getElementById(listId);
  const { enabled, thresholds } = _readClassFilter(list);
  const nms_iou = parseFloat(document.getElementById(iouId).value) / 100;
  const nms_conf = parseFloat(document.getElementById(confId).value) / 100;
  fetch(`/api/models/${modelId}/filter`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled, thresholds, nms_iou, nms_conf }),
  }).catch(() => {});
}

function _wireSelectAll(btnId, listId, modelId, prefix) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.disabled = false;
  btn.onclick = () => {
    document.getElementById(listId).querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = true);
    _sendTaskFilter(prefix);
  };
}

function _wireDeselectAll(btnId, listId, modelId, prefix) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.disabled = false;
  btn.onclick = () => {
    document.getElementById(listId).querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = false);
    _sendTaskFilter(prefix);
  };
}
