// AI Brain Tests v3 — rebuilt from scratch. A REAL model, built in front of you.
// No retrieval, no facts file, no quotes. The model is Qwen2.5-0.5B-Instruct
// running in your browser via @huggingface/transformers 3.7.0. Every number on
// this page is real: tokens from the real tokenizer, vectors from the real
// embedding table (read out of the model file), layer numbers from the real
// config, probabilities from the real logits, answers from the real model.
// Anything that is only a sketch is labelled SCHEMATIC.

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.0/+esm';
const MODEL_ID = 'onnx-community/Qwen2.5-0.5B-Instruct';
const CONFIG_URL = 'https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/main/config.json';
const GEN_MAX_TOKENS = 150;
const GEN_TIMEOUT_MS = 120000;
// The big model file is ~750 MB. There is NO fixed wall-clock timeout on
// the download itself: it is allowed to take as long as it keeps moving.
// It only gives up if nothing arrives for MODEL_STALL_MS, or after a very
// long last-resort cap. (The old 300s cap could kill a slow-but-healthy
// phone download.)
const MODEL_STALL_MS = 120000;
const MODEL_OVERALL_MS = 30 * 60 * 1000;
const ADAPTER_TIMEOUT_MS = 8000;

// Config verified live from config.json on 2026-12-01. Used until the live
// fetch below confirms (or corrects) it.
const EMBEDDED_CONFIG = {
  hidden_size: 896, intermediate_size: 4864, num_hidden_layers: 24,
  num_attention_heads: 14, num_key_value_heads: 2, vocab_size: 151936,
  max_position_embeddings: 32768, hidden_act: 'silu', tie_word_embeddings: true,
};

let T = null;
let tokenizer = null;
let model = null;
let modelConfig = EMBEDDED_CONFIG;
let configSource = 'verified copy';
let modelDevice = '';
let modelReady = false;
let tokenizerReady = false;
let genError = '';
let embedFileName = 'model_q4.onnx'; // WASM path; WebGPU uses model_q4f16.onnx
let loadStart = 0;
let elapsedTimer = null;
const progressFiles = new Map(); // file -> {loaded, total}
let lastProgressAt = 0; // last time any download progress arrived
let bigFileDone = false; // true once a .onnx model file has fully downloaded

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const now = () => performance.now();
const fmt = (n, d = 2) => Number(n).toFixed(d);
function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function withTimeout(promise, ms, label) {
  let timer = null;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(label + ' timed out after ' + Math.round(ms / 1000) + 's')), ms);
  });
  return Promise.race([promise, timeout]).finally(() => { if (timer) clearTimeout(timer); });
}

// ---------- loading UI: spinner + progress bar + elapsed time ----------
function setDot(id, state) {
  const el = $(id);
  el.className = 'dot' + (state === 'ready' ? ' ready' : state === 'failed' ? ' failed' : '');
}
function setBadge(id, text) { $(id).textContent = text; }
function setLoadDetail(msg) { $('loadDetail').textContent = msg || ''; }
function updateProgress() {
  let loaded = 0, total = 0, known = 0;
  progressFiles.forEach((f) => {
    if (f.total > 0) { loaded += f.loaded; total += f.total; known++; }
  });
  const secs = Math.max(0, Math.round((now() - loadStart) / 1000));
  if (known > 0 && total > 0) {
    const pct = Math.min(100, (loaded / total) * 100);
    $('progressFill').style.width = pct.toFixed(1) + '%';
    $('progressText').textContent = 'Downloaded ' + (loaded / 1048576).toFixed(0) + ' MB of ' + (total / 1048576).toFixed(0) + ' MB · ' + secs + 's elapsed';
  } else {
    $('progressText').textContent = 'Downloading… ' + secs + 's elapsed';
  }
}
function startElapsed() {
  loadStart = now();
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = setInterval(updateProgress, 250);
}
function stopSpinner() {
  if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
  $('spinnerRow').classList.add('done');
}
function onProgress(p) {
  if (!p || !p.file) return;
  lastProgressAt = now();
  if (p.status === 'progress') progressFiles.set(p.file, { loaded: p.loaded || 0, total: p.total || 0 });
  else if (p.status === 'done') {
    progressFiles.set(p.file, { loaded: p.total || 0, total: p.total || 0 });
    if (p.file.endsWith('.onnx')) bigFileDone = true;
  }
  updateProgress();
}

// ---------- model loading (robust: dynamic import, timeout, mirror retry) ----------
async function loadTransformers() {
  if (T) return T;
  T = await import(TRANSFORMERS_URL);
  if (T.env) { T.env.allowLocalModels = false; T.env.useBrowserCache = true; }
  return T;
}
async function loadTokenizer() {
  setBadge('tokBadge', 'Tokenizer — loading…');
  try {
    const Tmod = await loadTransformers();
    tokenizer = await withTimeout(
      Tmod.AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress }),
      90000, 'Tokenizer'
    );
    tokenizerReady = true;
    setDot('tokDot', 'ready');
    setBadge('tokBadge', 'Tokenizer — ready');
    $('tokStatus').textContent = 'Tokenizer ready — ' + MODEL_ID + '. Type something and split it.';
    $('tokBtn').disabled = false;
    buildTokExamples();
    runTokenizerDemo();
  } catch (e) {
    setDot('tokDot', 'failed');
    setBadge('tokBadge', 'Tokenizer — failed to load');
    $('tokStatus').textContent = 'Tokenizer could not load: ' + ((e && e.message) || e) + ' — the token demo needs it.';
    setLoadDetail('Tokenizer failed: ' + ((e && e.message) || e));
  }
}
async function fetchConfig() {
  try {
    const res = await withTimeout(fetch(CONFIG_URL), 15000, 'config.json');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const cfg = await res.json();
    if (cfg.hidden_size && cfg.num_hidden_layers && cfg.vocab_size) {
      modelConfig = cfg;
      configSource = 'live from config.json';
      renderModelStats();
    }
  } catch (e) {
    console.warn('Live config fetch failed — using the verified copy.', e);
  }
}
// Ask the device for a real graphics adapter BEFORE trying WebGPU.
// navigator.gpu exists on many phones that have NO usable adapter, so
// checking `navigator.gpu` alone sends those phones down a doomed path:
// a wasted attempt, then the confusing "Failed to get GPU adapter" error.
// If there is no adapter, WebGPU is never attempted at all.
async function webgpuAvailable() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await withTimeout(navigator.gpu.requestAdapter(), ADAPTER_TIMEOUT_MS, 'WebGPU adapter check');
    return !!adapter;
  } catch (e) {
    return false;
  }
}
// Wait for a model download with a STALL watchdog instead of a fixed
// timeout: the download may take as long as it keeps moving (a ~750 MB
// file on a phone connection can take many minutes), and it only fails if
// no progress arrives for MODEL_STALL_MS, or after a very long last-resort
// cap. Progress events — or the .onnx file finishing — reset the stall
// clock, so a slow-but-healthy download is never killed for being slow.
function loadWithWatchdog(promise, label) {
  lastProgressAt = now();
  bigFileDone = false;
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (ok, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(overall);
      clearInterval(watch);
      if (ok) resolve(value); else reject(value);
    };
    const overall = setTimeout(() => {
      finish(false, new Error(label + ' did not finish within ' + Math.round(MODEL_OVERALL_MS / 60000) + ' minutes'));
    }, MODEL_OVERALL_MS);
    const watch = setInterval(() => {
      if (!bigFileDone && now() - lastProgressAt > MODEL_STALL_MS) {
        finish(false, new Error(label + ' stalled — no download progress for ' + Math.round(MODEL_STALL_MS / 1000) + 's'));
      }
    }, Math.min(10000, MODEL_STALL_MS / 2)); // poll at most twice per stall window
    promise.then((v) => finish(true, v), (e) => finish(false, e));
  });
}
async function loadModelOnce(device, dtype) {
  const Tmod = await loadTransformers();
  progressFiles.clear(); // drop any stale partial entries from a failed attempt
  const attempt = () => Tmod.AutoModelForCausalLM.from_pretrained(MODEL_ID, {
    device, dtype, progress_callback: onProgress,
  });
  try {
    return await loadWithWatchdog(attempt(), 'Thinking model (' + device + ')');
  } catch (e1) {
    console.warn('Model load failed on huggingface.co — retrying via mirror.', e1);
    try {
      if (Tmod.env && 'remoteHost' in Tmod.env) Tmod.env.remoteHost = 'https://hf-mirror.com';
      return await loadWithWatchdog(attempt(), 'Thinking model (' + device + ')');
    } catch (e2) {
      if (Tmod.env && 'remoteHost' in Tmod.env) Tmod.env.remoteHost = 'https://huggingface.co';
      throw new Error(((e2 && e2.message) || e2) + ' (first try: ' + ((e1 && e1.message) || e1) + ')');
    }
  }
}
async function loadModel() {
  setBadge('genBadge', 'Thinking model — starting…');
  setLoadDetail('');
  startElapsed();
  try {
    // 1. WebGPU ONLY if this device actually has a graphics adapter.
    // The old check (`navigator.gpu` exists) was wrong: it is defined on
    // many phones with no usable adapter, so those phones tried WebGPU,
    // failed in under a minute with "Failed to get GPU adapter" — before
    // any download had even started — and the error looked like the whole
    // load had failed. Now the adapter is probed first; no adapter means
    // WebGPU is never attempted and its error can never appear.
    setLoadDetail('Checking whether this device has a graphics chip for WebGPU…');
    const hasWebGPU = await webgpuAvailable();
    if (hasWebGPU) {
      try {
        setBadge('genBadge', 'Thinking model — downloading the graphics version (~460 MB)…');
        model = await loadModelOnce('webgpu', 'q4f16');
        modelDevice = 'WebGPU';
        embedFileName = 'model_q4f16.onnx';
      } catch (eWeb) {
        console.warn('WebGPU path failed, falling back to WASM.', eWeb);
        setLoadDetail('The graphics path did not work on this device — switching to the CPU path…');
        model = null;
      }
    } else {
      setLoadDetail('No graphics chip for WebGPU on this device — using the CPU path. Slower to load, same answers.');
    }
    // 2. CPU path (WASM): the ~750 MB model. This is a flat, sequential
    // step — it ALWAYS runs when the graphics path did not produce a
    // model. There is no fixed download timeout: the progress bar shows
    // the real MB as they arrive, and the download is allowed to take as
    // long as it keeps moving. It only gives up if nothing arrives for
    // two minutes.
    if (!model) {
      setBadge('genBadge', 'Thinking model — downloading the CPU version (~750 MB)…');
      setLoadDetail('Downloading the CPU model — this is a big file and can take several minutes on a slow connection. The bar below shows the real progress.');
      model = await loadModelOnce('wasm', 'q4');
      modelDevice = 'WASM';
      embedFileName = 'model_q4.onnx';
    }
    if (model.config) { modelConfig = model.config; configSource = 'from the loaded model'; renderModelStats(); }
    modelReady = true;
    setDot('genDot', 'ready');
    setBadge('genBadge', 'Thinking model ready — Qwen 0.5B (' + modelDevice + ')');
    $('progressFill').style.width = '100%';
    $('progressText').textContent = 'Download complete.';
    stopSpinner();
    $('nextBtn').disabled = false;
    $('keepBtn').disabled = false;
    $('chatInput').disabled = false;
    $('chatSend').disabled = false;
    $('nextStatus').textContent = 'Model ready (' + modelDevice + '). Predict a word, or keep writing to build a sentence.';
    $('chatStatus').textContent = 'Model ready (' + modelDevice + '). Ask it something.';
    computeStep2();
  } catch (e) {
    genError = (e && e.message) || String(e);
    setDot('genDot', 'failed');
    setBadge('genBadge', 'Thinking model — failed to load');
    setLoadDetail('Thinking model failed to load: ' + genError);
    $('progressText').textContent = 'Download failed.';
    stopSpinner();
    $('nextStatus').textContent = 'Model could not load: ' + genError;
    $('chatStatus').textContent = 'Model could not load: ' + genError + ' — the chat needs it. Reload the page to try again.';
    $('vecStatus').textContent = 'Model could not load, so the vectors cannot be read: ' + genError;
    $('pcaStatus').textContent = 'Model could not load, so nothing is plotted — no made-up points.';
  }
}

// ---------- model numbers (computed live from the config) ----------
function paramCount(cfg) {
  const H = cfg.hidden_size, V = cfg.vocab_size, L = cfg.num_hidden_layers;
  const heads = cfg.num_attention_heads, kvHeads = cfg.num_key_value_heads;
  const headDim = H / heads, kvDim = kvHeads * headDim, I = cfg.intermediate_size;
  const embed = V * H; // tied with the output head: counted once
  const attn = H * H + H * kvDim + H * kvDim + H * H + 2 * headDim; // q, k, v, o + q/k norms
  const mlp = 3 * H * I; // gate, up, down
  const norms = 2 * H;
  const perLayer = attn + mlp + norms;
  return { embed, attn, mlp, norms, perLayer, total: embed + L * perLayer + H };
}
function renderModelStats() {
  const cfg = modelConfig;
  const p = paramCount(cfg);
  const el = $('modelStats');
  el.innerHTML =
    stat('Layers', cfg.num_hidden_layers) +
    stat('Hidden size', cfg.hidden_size) +
    stat('Attention heads', cfg.num_attention_heads + ' (KV: ' + cfg.num_key_value_heads + ')') +
    stat('Vocabulary', cfg.vocab_size.toLocaleString()) +
    stat('Context window', cfg.max_position_embeddings.toLocaleString() + ' tokens') +
    stat('Parameters', '≈ ' + (p.total / 1e6).toFixed(0) + ' million');
  $('embedDimLabel').textContent = cfg.hidden_size;
  function stat(k, v) { return '<div class="stat"><div class="k">' + k + '</div><div class="v">' + v + '</div></div>'; }
  buildLayerList();
}
function layerNumbers(cfg) {
  const p = paramCount(cfg);
  return { attn: p.attn, mlp: p.mlp, norms: p.norms, total: p.perLayer };
}
function buildLayerList() {
  const cfg = modelConfig;
  const list = $('layerList');
  list.innerHTML = '';
  for (let i = 0; i < cfg.num_hidden_layers; i++) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = 'Layer ' + (i + 1);
    b.addEventListener('click', () => showLayer(i, b));
    list.appendChild(b);
  }
  showLayer(0, list.querySelector('button'));
}
function showLayer(i, btn) {
  document.querySelectorAll('#layerList button').forEach((x) => x.classList.toggle('active', x === btn));
  const cfg = modelConfig;
  const n = layerNumbers(cfg);
  $('layerDetail').innerHTML =
    '<b>Layer ' + (i + 1) + ' of ' + cfg.num_hidden_layers + '</b> — identical in shape to every other layer; only the weights differ.' +
    '<div class="row"><span>Attention (14 heads × 64, KV heads 2)</span><b>' + n.attn.toLocaleString() + ' weights</b></div>' +
    '<div class="row"><span>Feed-forward (896 → 4,864 → 896, SiLU)</span><b>' + n.mlp.toLocaleString() + ' weights</b></div>' +
    '<div class="row"><span>Normalisation</span><b>' + n.norms.toLocaleString() + ' weights</b></div>' +
    '<div class="row"><span><b>Total for this layer</b></span><b>' + n.total.toLocaleString() + ' weights</b></div>' +
    '<div class="row"><span>Numbers per token passing through</span><b>' + cfg.hidden_size + '</b></div>';
}

// ---------- STEP 1: tokens ----------
function tokenizeText(text) {
  return tokenizer(text, { return_tensor: false });
}
function tokenIds(text) {
  const out = tokenizeText(text);
  return out.input_ids.map((x) => Number(x));
}
function runTokenizerDemo() {
  if (!tokenizerReady) return;
  const text = $('tokInput').value || 'Hello world';
  const ids = tokenIds(text);
  const chips = $('tokenChips');
  chips.innerHTML = '';
  ids.forEach((id) => {
    const piece = tokenizer.decode([id]);
    const chip = document.createElement('span');
    chip.className = 'token-chip';
    chip.innerHTML = '<b>' + esc(piece) + '</b><span class="tid">#' + id + '</span>';
    chips.appendChild(chip);
  });
  $('tokStatus').textContent = ids.length + (ids.length === 1 ? ' token' : ' tokens') + ' — the model sees these pieces, not whole words.';
}
function buildTokExamples() {
  const wrap = $('tokExamples');
  wrap.innerHTML = '';
  ['king', 'queen', 'unbelievable', 'Hello world', '2 + 2 = ?'].forEach((t) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = t;
    b.addEventListener('click', () => { $('tokInput').value = t; runTokenizerDemo(); });
    wrap.appendChild(b);
  });
}

// ---------- STEP 2: real embedding vectors ----------
const PCA_WORDS = ['king', 'queen', 'man', 'woman', 'dog', 'cat', 'Paris', 'France',
  'water', 'computer', 'sun', 'moon', 'star', 'earth', 'music', 'book', 'car',
  'tree', 'bird', 'fish', 'happy', 'red', 'doctor', 'apple', 'love', 'war', 'peace'];
const COS_PAIRS = [['king', 'queen'], ['man', 'woman'], ['dog', 'cat'], ['Paris', 'France'], ['king', 'dog'], ['king', 'Paris']];
let embedCache = null; // {words, ids, vectors, cosines, pca}
let embedRunning = false;

// --- minimal ONNX protobuf reader (only what the header needs) ---
function makeReader(buf, start, end) {
  let p = start;
  return {
    get pos() { return p; },
    varint() {
      let r = 0, s = 0;
      while (p < end) { const b = buf[p++]; r |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; if (s > 35) r = r + (b & 0x7f) * Math.pow(2, s - 7); }
      return r >>> 0;
    },
    bytes() {
      const len = this.varint();
      const startB = p;
      p += len;
      return { start: startB, len };
    },
    field() {
      if (p >= end) return null;
      const tag = this.varint();
      if (tag === 0) return null;
      return { field: tag >> 3, wire: tag & 7 };
    },
    skip(wire) {
      if (wire === 0) this.varint();
      else if (wire === 2) { const l = this.varint(); p += l; }
      else if (wire === 5) p += 4;
      else if (wire === 1) p += 8;
    },
  };
}
function parseTensorProto(buf, start, end) {
  const r = makeReader(buf, start, end);
  const t = { name: '', dataType: 0, dims: [], rawStart: 0, rawLen: 0 };
  let f;
  while ((f = r.field())) {
    if (f.wire === 0) {
      const v = r.varint();
      if (f.field === 1) t.dims.push(v); // dims are stored as UNPACKED varints here
      else if (f.field === 2) t.dataType = v;
    } else if (f.wire === 2) {
      const b = r.bytes();
      if (f.field === 1) {
        const rr = makeReader(buf, b.start, b.start + b.len);
        while (rr.pos < b.start + b.len) t.dims.push(rr.varint());
      } else if (f.field === 8) {
        t.name = new TextDecoder().decode(buf.subarray(b.start, b.start + b.len));
      } else if (f.field === 9) {
        t.rawStart = b.start; t.rawLen = b.len; break; // raw bytes follow; header is enough
      }
    } else r.skip(f.wire);
  }
  return t;
}
async function fetchRange(url, start, len) {
  const res = await fetch(url, { headers: { Range: 'bytes=' + start + '-' + (start + len - 1) } });
  if (!res.ok && res.status !== 206) throw new Error('Range fetch failed: HTTP ' + res.status);
  const ab = await res.arrayBuffer();
  return { buf: new Uint8Array(ab), url: res.url };
}
async function findEmbedTable(fileUrl) {
  const head = await fetchRange(fileUrl, 0, 8 * 1024 * 1024);
  const buf = head.buf;
  const r = makeReader(buf, 0, buf.length);
  let graphStart = 0, graphLen = 0, f;
  while ((f = r.field())) {
    if (f.field === 7 && f.wire === 2) { const b = r.bytes(); graphStart = b.start; graphLen = b.len; break; }
    else r.skip(f.wire);
  }
  if (!graphStart) throw new Error('Could not find the graph in the model file.');
  const g = makeReader(buf, graphStart, Math.min(graphStart + graphLen, buf.length));
  let gf;
  while ((gf = g.field())) {
    if (gf.field === 5 && gf.wire === 2) {
      const b = g.bytes();
      if (b.start >= buf.length) break;
      const t = parseTensorProto(buf, b.start, Math.min(b.start + b.len, buf.length));
      if (t.name === 'model.embed_tokens.weight') return { table: t, finalUrl: head.url };
    } else g.skip(gf.wire);
  }
  throw new Error('Embedding table (model.embed_tokens.weight) not found in the model file.');
}
function fp16ToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}
async function readEmbedRows(url, table, ids, dim) {
  const bytesPer = table.dataType === 1 ? 4 : 2;
  const rows = [];
  for (const id of ids) {
    const start = table.rawStart + id * dim * bytesPer;
    const { buf } = await fetchRange(url, start, dim * bytesPer);
    const row = new Float32Array(dim);
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    for (let i = 0; i < dim; i++) row[i] = table.dataType === 1 ? dv.getFloat32(i * 4, true) : fp16ToFloat(dv.getUint16(i * 2, true));
    rows.push(row);
  }
  return rows;
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}
function pca2d(vectors) {
  const n = vectors.length, d = vectors[0].length;
  const mean = new Float64Array(d);
  for (const v of vectors) for (let i = 0; i < d; i++) mean[i] += v[i] / n;
  const X = vectors.map((v) => { const r = new Float32Array(d); for (let i = 0; i < d; i++) r[i] = v[i] - mean[i]; return r; });
  // Gram matrix of the centered vectors
  const G = [];
  for (let i = 0; i < n; i++) G.push(new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += X[i][k] * X[j][k];
      G[i][j] = s; G[j][i] = s;
    }
  }
  function powerIter(M, seed) {
    let u = new Float64Array(n);
    let rng = mulberry32(seed);
    for (let i = 0; i < n; i++) u[i] = rng() - 0.5;
    let lam = 0;
    for (let it = 0; it < 200; it++) {
      const w = new Float64Array(n);
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += M[i][j] * u[j]; w[i] = s; }
      let norm = 0; for (let i = 0; i < n; i++) norm += w[i] * w[i];
      norm = Math.sqrt(norm) || 1;
      let change = 0;
      for (let i = 0; i < n; i++) { const nu = w[i] / norm; change = Math.max(change, Math.abs(nu - u[i])); u[i] = nu; }
      let num = 0; for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += M[i][j] * u[j]; num += u[i] * s; }
      lam = num;
      if (change < 1e-9) break;
    }
    return { u, lam };
  }
  const c1 = powerIter(G, 42);
  const G2 = G.map((row, i) => { const r = new Float64Array(n); for (let j = 0; j < n; j++) r[j] = row[j] - c1.lam * c1.u[i] * c1.u[j]; return r; });
  const c2 = powerIter(G2, 7);
  const s1 = Math.sqrt(Math.max(0, c1.lam)), s2 = Math.sqrt(Math.max(0, c2.lam));
  return X.map((_, i) => [s1 * c1.u[i], s2 * c2.u[i]]);
}
function drawHeatmap(canvas, row) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  let mx = 0; for (let i = 0; i < row.length; i++) mx = Math.max(mx, Math.abs(row[i]));
  mx = mx || 1;
  const cw = W / row.length;
  for (let i = 0; i < row.length; i++) {
    const v = row[i] / mx;
    ctx.fillStyle = v >= 0 ? 'rgba(255,' + Math.round(120 + 120 * (1 - v)) + ',60,' + (0.25 + 0.75 * v) + ')'
                            : 'rgba(60,140,255,' + (0.25 + 0.75 * (-v)) + ')';
    ctx.fillRect(i * cw, 0, Math.ceil(cw), H);
  }
}
function drawPca(canvas, pts, labels) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
  pts.forEach((p) => { minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); });
  const pad = 44;
  const sx = (x) => pad + ((x - minX) / ((maxX - minX) || 1)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - minY) / ((maxY - minY) || 1)) * (H - 2 * pad);
  ctx.strokeStyle = '#2b3242'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, H - pad); ctx.lineTo(W - pad, H - pad); ctx.moveTo(pad, pad); ctx.lineTo(pad, H - pad); ctx.stroke();
  ctx.fillStyle = '#7d8394'; ctx.font = '11px system-ui, sans-serif';
  ctx.fillText('first direction (most spread)', W / 2 - 90, H - 12);
  ctx.save(); ctx.translate(14, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('second direction', -45, 0); ctx.restore();
  const colors = ['#2f6fed', '#7be3a8', '#ffb37b', '#ef5350', '#c084fc', '#f472b6'];
  pts.forEach((p, i) => {
    ctx.fillStyle = colors[i % colors.length];
    ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e8eaf0'; ctx.font = 'bold 12px system-ui, sans-serif';
    ctx.fillText(labels[i], sx(p[0]) + 9, sy(p[1]) + 4);
  });
}
async function computeStep2() {
  if (embedCache || embedRunning || !modelReady) return;
  embedRunning = true;
  $('vecStatus').textContent = 'Reading the embedding table out of the model file…';
  $('pcaStatus').textContent = 'Reading the vectors, then reducing them to 2D with real PCA…';
  try {
    const dim = modelConfig.hidden_size;
    const fileUrl = 'https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/main/onnx/' + embedFileName;
    const { table, finalUrl } = await findEmbedTable(fileUrl);
    if (table.dataType !== 1 && table.dataType !== 10) throw new Error('Embedding table dtype ' + table.dataType + ' (expected fp32 or fp16).');
    if (table.dims[1] !== dim) throw new Error('Embedding table width ' + table.dims[1] + ' does not match hidden size ' + dim + '.');
    // Keep only words the tokenizer encodes as exactly one token.
    const words = [], ids = [];
    for (const w of PCA_WORDS) {
      const t = tokenIds(w);
      if (t.length === 1) { words.push(w); ids.push(t[0]); }
      if (words.length >= 20) break;
    }
    const vectors = await readEmbedRows(finalUrl, table, ids, dim);
    const cosines = COS_PAIRS.map(([a, b]) => {
      const ia = words.indexOf(a), ib = words.indexOf(b);
      return { a, b, v: (ia >= 0 && ib >= 0) ? cosine(vectors[ia], vectors[ib]) : null };
    });
    const pts = pca2d(vectors);
    embedCache = { words, ids, vectors, cosines, pts };
    $('vecStatus').textContent = 'Read ' + words.length + ' real vectors (' + dim + ' numbers each) from the model file. Tap a word to see its vector.';
    buildWordChips();
    showVector(0);
    drawPca($('pcaCanvas'), pts, words);
    $('pcaStatus').textContent = 'Every dot is a real vector from the real model, reduced to 2D by real PCA. Words that mean similar things sit near each other.';
    const cl = $('cosineList');
    cl.innerHTML = '';
    cosines.forEach((c) => {
      const row = document.createElement('div');
      row.className = 'cos-row';
      row.innerHTML = '<span>' + c.a + ' ↔ ' + c.b + '</span><span class="val">' + (c.v === null ? '—' : fmt(c.v, 3)) + '</span>';
      cl.appendChild(row);
    });
  } catch (e) {
    $('vecStatus').textContent = 'Could not read the embedding table: ' + ((e && e.message) || e) + ' — no made-up vectors are shown.';
    $('pcaStatus').textContent = 'The plot could not be made: ' + ((e && e.message) || e);
  }
  embedRunning = false;
}
function buildWordChips() {
  const wrap = $('wordChips');
  wrap.innerHTML = '';
  embedCache.words.forEach((w, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = w;
    if (i === 0) b.classList.add('active');
    b.addEventListener('click', () => {
      wrap.querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      showVector(i);
    });
    wrap.appendChild(b);
  });
}
function showVector(i) {
  if (!embedCache) return;
  const v = embedCache.vectors[i];
  const w = embedCache.words[i];
  drawHeatmap($('vecCanvas'), v);
  let mn = 1e9, mx = -1e9, sum = 0;
  for (let k = 0; k < v.length; k++) { mn = Math.min(mn, v[k]); mx = Math.max(mx, v[k]); sum += v[k]; }
  const first = Array.from(v.slice(0, 6)).map((x) => fmt(x, 4)).join(', ');
  $('vecReadout').textContent = '“' + w + '” = token #' + embedCache.ids[i] + ' → ' + v.length + ' numbers. First six: ' + first + ' … min ' + fmt(mn, 3) + ', max ' + fmt(mx, 3) + ', mean ' + fmt(sum / v.length, 4) + '.';
}

// ---------- STEP 3½: the math behind a node (live) ----------
const NODE_DEFAULTS = { x: [0.8, -0.4, 0.6], w: [0.9, -1.2, 0.5], b: 0.2 };
function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))); }
function buildNodeSliders() {
  const wrap = $('nodeSliders');
  wrap.innerHTML = '';
  const mk = (label, min, max, step, value, key, idx) => {
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML = '<label>' + label + '</label>';
    const input = document.createElement('input');
    input.type = 'range'; input.min = min; input.max = max; input.step = step; input.value = value;
    const out = document.createElement('output');
    out.textContent = fmt(value, 2);
    input.addEventListener('input', () => {
      NODE_DEFAULTS[key][idx] = parseFloat(input.value);
      out.textContent = fmt(input.value, 2);
      updateNodeMath();
    });
    if (key === 'b') input.addEventListener('input', () => {
      NODE_DEFAULTS.b = parseFloat(input.value);
      out.textContent = fmt(input.value, 2);
      updateNodeMath();
    });
    row.appendChild(input);
    row.appendChild(out);
    wrap.appendChild(row);
  };
  NODE_DEFAULTS.x.forEach((v, i) => mk('Input ' + (i + 1), -1, 1, 0.05, v, 'x', i));
  NODE_DEFAULTS.w.forEach((v, i) => mk('Weight ' + (i + 1), -2, 2, 0.05, v, 'w', i));
  mk('Bias', -2, 2, 0.05, NODE_DEFAULTS.b, 'b', 0);
}
function updateNodeMath() {
  const { x, w, b } = NODE_DEFAULTS;
  const products = x.map((xi, i) => xi * w[i]);
  const sum = products.reduce((a, c) => a + c, 0);
  const z = sum + b;
  const out = sigmoid(z);
  const rows = products.map((p, i) =>
    '<div class="row"><span>Input ' + (i + 1) + ' × Weight ' + (i + 1) + ' = ' + fmt(x[i], 2) + ' × ' + fmt(w[i], 2) + '</span><b>' + fmt(p, 3) + '</b></div>').join('') +
    '<div class="row"><span>Sum of the products</span><b>' + fmt(sum, 3) + '</b></div>' +
    '<div class="row"><span>Sum + bias (' + fmt(b, 2) + ')</span><b>' + fmt(z, 3) + '</b></div>' +
    '<div class="row"><span>Sigmoid(' + fmt(z, 3) + ') — squashed to 0…1</span><b>' + fmt(out, 3) + '</b></div>';
  $('nodeSteps').innerHTML = rows;
  $('nodeOut').innerHTML = 'Final output: <b>' + fmt(out, 3) + '</b> — that is how strongly this node fires.';
  drawSigmoid($('actCanvas'), z, out);
}
function drawSigmoid(canvas, z, out) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const x0 = 30, x1 = W - 12, y0 = 12, y1 = H - 24;
  const X = (v) => x0 + ((v + 6) / 12) * (x1 - x0);
  const Y = (v) => y1 - v * (y1 - y0);
  ctx.strokeStyle = '#2b3242'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x0, Y(0.5)); ctx.lineTo(x1, Y(0.5)); ctx.stroke();
  ctx.strokeStyle = '#2f6fed'; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let px = x0; px <= x1; px += 2) {
    const v = -6 + ((px - x0) / (x1 - x0)) * 12;
    const y = Y(sigmoid(v));
    if (px === x0) ctx.moveTo(px, y); else ctx.lineTo(px, y);
  }
  ctx.stroke();
  ctx.fillStyle = '#7be3a8';
  ctx.beginPath(); ctx.arc(X(Math.max(-6, Math.min(6, z))), Y(out), 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#7d8394'; ctx.font = '11px system-ui, sans-serif';
  ctx.fillText('sigmoid curve — input ' + fmt(z, 2) + ' → output ' + fmt(out, 3), x0, H - 6);
}

// ---------- STEP 4: a real tiny network, trained live ----------
// The small model's job: a MINI version of the Wikipedia brain — but real.
// It learns ~119 simple facts (question -> answer) and answers questions
// from its weights. No lookup, no retrieval, no facts file at test time:
// the training corpus below is used ONLY to train it (and to check it).
// At test time it generates words from its weights, one at a time —
// exactly like the big model, at tiny scale.
// Architecture: a word-level RNN language model, written by hand in plain JS
// (embedding -> recurrent hidden state -> next-word probabilities).
// Next-token prediction, cross-entropy loss, backprop through time, Adam.
const CORPUS = [
  // planets
  ['what planet is called the red planet ?', 'mars'],
  ['what is the largest planet ?', 'jupiter'],
  ['what planet is closest to the sun ?', 'mercury'],
  ['what is the hottest planet ?', 'venus'],
  ['what planet has big rings ?', 'saturn'],
  ['what planet do we live on ?', 'earth'],
  ['what is the smallest planet ?', 'mercury'],
  ['what planet is farthest from the sun ?', 'neptune'],
  ['what planet is known as the blue planet ?', 'earth'],
  ['what planet has the great red spot ?', 'jupiter'],
  ['how many planets are in our solar system ?', 'eight'],
  ['what is the fourth planet from the sun ?', 'mars'],
  ['what planet is called the morning star ?', 'venus'],
  ['what planet spins on its side ?', 'uranus'],
  ['what is the coldest planet ?', 'neptune'],
  ['what planet is red ?', 'mars'],
  ['what planet has the most moons ?', 'saturn'],
  ['what do we call the star at the center of our solar system ?', 'the sun'],
  // animals
  ['what animal says moo ?', 'a cow'],
  ['what do cows eat ?', 'grass'],
  ['what is the fastest land animal ?', 'a cheetah'],
  ['what is the biggest land animal ?', 'an elephant'],
  ['what do bees make ?', 'honey'],
  ['what animal barks ?', 'a dog'],
  ['what animal meows ?', 'a cat'],
  ['what do birds do in the sky ?', 'fly'],
  ['what animal gives us milk ?', 'a cow'],
  ['what do chickens lay ?', 'eggs'],
  ['what animal has a long trunk ?', 'an elephant'],
  ['what animal is known as mans best friend ?', 'a dog'],
  ['what do caterpillars turn into ?', 'butterflies'],
  ['what animal lives in water and has fins ?', 'a fish'],
  ['what do frogs eat ?', 'flies'],
  ['what animal has black and white stripes ?', 'a zebra'],
  ['what is a baby dog called ?', 'a puppy'],
  ['what is a baby cat called ?', 'a kitten'],
  ['what animal has a shell ?', 'a turtle'],
  ['what do spiders make ?', 'webs'],
  ['what animal sleeps upside down ?', 'a bat'],
  ['what do penguins eat ?', 'fish'],
  ['what animal is the king of the jungle ?', 'a lion'],
  ['what do horses eat ?', 'hay'],
  ['what animal hops ?', 'a kangaroo'],
  ['what do monkeys eat ?', 'bananas'],
  ['what animal has a long neck ?', 'a giraffe'],
  ['what do bears eat ?', 'fish'],
  ['what animal quacks ?', 'a duck'],
  ['what do owls do at night ?', 'hunt'],
  ['what animal has eight legs ?', 'a spider'],
  ['what do sheep give us ?', 'wool'],
  // everyday things
  ['what do we drink when we are thirsty ?', 'water'],
  ['what do we use to write ?', 'a pen'],
  ['how many days are in a week ?', 'seven'],
  ['what color is the sky ?', 'blue'],
  ['what do we sleep in ?', 'a bed'],
  ['what do we use to cut paper ?', 'scissors'],
  ['how many legs does a table have ?', 'four'],
  ['what do we wear on our feet ?', 'shoes'],
  ['what do we eat with a spoon ?', 'soup'],
  ['what do we use to tell the time ?', 'a clock'],
  ['what do we brush our teeth with ?', 'a toothbrush'],
  ['how many months are in a year ?', 'twelve'],
  ['what do we sit on ?', 'a chair'],
  ['what do we read ?', 'a book'],
  ['what do we use to open a door ?', 'a key'],
  ['what color is grass ?', 'green'],
  ['what do we do with a ball ?', 'kick it'],
  ['what do we wear when it rains ?', 'a coat'],
  ['how many fingers do we have on one hand ?', 'five'],
  ['what do we use to wash our hands ?', 'soap'],
  ['what do we eat for breakfast ?', 'cereal'],
  ['what do we put on bread ?', 'butter'],
  ['what do we use to see in the dark ?', 'a flashlight'],
  ['what is the opposite of hot ?', 'cold'],
  ['what is the opposite of big ?', 'small'],
  ['what do we call a house for a dog ?', 'a kennel'],
  ['what do we use to clean the floor ?', 'a broom'],
  ['what do we wear on our head ?', 'a hat'],
  ['how many wheels does a car have ?', 'four'],
  ['what do we use to take a photo ?', 'a camera'],
  // food
  ['what fruit is yellow ?', 'a banana'],
  ['what fruit is red ?', 'an apple'],
  ['what is made from milk ?', 'cheese'],
  ['what do we put on toast ?', 'jam'],
  ['what vegetable makes you cry ?', 'an onion'],
  ['what fruit grows on a tree ?', 'an apple'],
  ['what do we drink in the morning ?', 'coffee'],
  ['what is bread made from ?', 'flour'],
  ['what fruit is orange ?', 'an orange'],
  ['what do we eat on a birthday ?', 'cake'],
  ['what vegetable is orange ?', 'a carrot'],
  ['what do we put on a sandwich ?', 'cheese'],
  ['what fruit has a peel ?', 'a banana'],
  ['what do we make from eggs ?', 'an omelette'],
  ['what do we drink from a cow ?', 'milk'],
  ['what is sweet and made by bees ?', 'honey'],
  ['what fruit is small and red ?', 'a cherry'],
  ['what do we eat with rice ?', 'chicken'],
  ['what vegetable is green ?', 'broccoli'],
  ['what do we bake in an oven ?', 'bread'],
  // nature and geography
  ['what is the largest ocean ?', 'the pacific ocean'],
  ['what falls from clouds ?', 'rain'],
  ['what star gives us light ?', 'the sun'],
  ['what do we call a big body of water ?', 'an ocean'],
  ['what season comes after winter ?', 'spring'],
  ['what season is the coldest ?', 'winter'],
  ['what do trees give us ?', 'oxygen'],
  ['what is frozen water called ?', 'ice'],
  ['what do we call water falling from the sky ?', 'rain'],
  ['what is the tallest mountain on earth ?', 'mount everest'],
  ['what do we see in the sky at night ?', 'stars'],
  ['what makes plants grow ?', 'sunlight'],
  ['what do we call a river that flows into the sea ?', 'a stream'],
  ['what is the largest desert ?', 'the sahara desert'],
  ['what do fish live in ?', 'water'],
  ['what makes the wind blow ?', 'air'],
  ['what do we call the top of a mountain ?', 'a peak'],
  ['how many continents are there ?', 'seven'],
  ['what is the longest river ?', 'the nile'],
];
const SAMPLE_Q = 'what planet is called the red planet ?';
const SAMPLE_A = 'mars';
const CHECK_IDX = [0, 3, 9, 18, 20, 25, 31, 40, 45, 51, 55, 60, 70, 80, 85, 95, 101, 105, 111, 118];
const EMB = 16, HID = 64, RNN_BATCH = 16;
// Learning rate with a step decay, verified in Node: 0.02 learns fast at
// first (86% by step 250, 100% by 500), then 0.005 from step 400 so the
// weights settle instead of bouncing around. A constant 0.02 diverges after
// ~600 steps (accuracy falls back to ~50%); this schedule holds 100%.
function rnnLr(step) { return step <= 400 ? 0.02 : 0.005; }

function buildVocab(corpus) {
  const words = new Map();
  const add = (w) => { if (!words.has(w)) words.set(w, words.size); };
  ['<pad>', '<bos>', '<sep>', '<eos>', '<unk>'].forEach(add);
  corpus.forEach(([q, a]) => { q.split(' ').forEach(add); a.split(' ').forEach(add); });
  return { words, inv: [...words.keys()] };
}
function rnnEncode(text, vocab) {
  return text.split(' ').map((w) => vocab.words.get(w) ?? vocab.words.get('<unk>'));
}
function makeRnn(vocabSize, seed) {
  const rng = mulberry32(seed);
  const rand = (n, scale) => { const a = new Float64Array(n); for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * scale; return a; };
  const V = vocabSize, E = EMB, H = HID;
  const params = {
    We: rand(V * E, 0.5), Wxh: rand(E * H, 1 / Math.sqrt(E)), Whh: rand(H * H, 1 / Math.sqrt(H)),
    bh: new Float64Array(H), Why: rand(H * V, 1 / Math.sqrt(H)), by: new Float64Array(V),
  };
  const adam = {};
  for (const k of Object.keys(params)) adam[k] = { m: new Float64Array(params[k].length), v: new Float64Array(params[k].length) };
  return { params, adam, t: 0, V, E, H };
}
function zeroGrads(rnn) {
  const g = {};
  for (const k of Object.keys(rnn.params)) g[k] = new Float64Array(rnn.params[k].length);
  return g;
}
function rnnForward(rnn, inputIds, targetIds) {
  const { params: p, H, V, E } = rnn;
  const T = inputIds.length;
  const hs = new Float64Array((T + 1) * H);
  const probs = new Float64Array(T * V);
  let loss = 0;
  for (let t = 0; t < T; t++) {
    const eOff = inputIds[t] * E, hPrev = t * H, hCur = (t + 1) * H;
    for (let j = 0; j < H; j++) {
      let s = p.bh[j];
      for (let i = 0; i < E; i++) s += p.Wxh[i * H + j] * p.We[eOff + i];
      for (let i = 0; i < H; i++) s += p.Whh[i * H + j] * hs[hPrev + i];
      hs[hCur + j] = Math.tanh(s);
    }
    let mx = -Infinity;
    const lOff = t * V;
    for (let k = 0; k < V; k++) {
      let s = p.by[k];
      for (let j = 0; j < H; j++) s += p.Why[j * V + k] * hs[hCur + j];
      if (s > mx) mx = s;
      probs[lOff + k] = s;
    }
    let sum = 0;
    for (let k = 0; k < V; k++) { const e = Math.exp(probs[lOff + k] - mx); probs[lOff + k] = e; sum += e; }
    for (let k = 0; k < V; k++) probs[lOff + k] /= sum;
    loss -= Math.log(Math.max(1e-12, probs[lOff + targetIds[t]]));
  }
  return { hs, probs, loss: loss / T, T };
}
function rnnBackward(rnn, g, inputIds, targetIds, fwd) {
  const { params: p, H, V, E } = rnn;
  const { hs, probs, T } = fwd;
  const dhNext = new Float64Array(H);
  for (let t = T - 1; t >= 0; t--) {
    const hCur = (t + 1) * H, hPrev = t * H, lOff = t * V;
    const dlogits = new Float64Array(V);
    for (let k = 0; k < V; k++) dlogits[k] = probs[lOff + k] / T;
    dlogits[targetIds[t]] -= 1 / T;
    for (let j = 0; j < H; j++) {
      const hj = hs[hCur + j];
      for (let k = 0; k < V; k++) g.Why[j * V + k] += hj * dlogits[k];
    }
    for (let k = 0; k < V; k++) g.by[k] += dlogits[k];
    const dt = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let dh = dhNext[j];
      for (let k = 0; k < V; k++) dh += p.Why[j * V + k] * dlogits[k];
      dt[j] = dh * (1 - hs[hCur + j] * hs[hCur + j]);
    }
    for (let j = 0; j < H; j++) g.bh[j] += dt[j];
    const eOff = inputIds[t] * E;
    for (let i = 0; i < E; i++) {
      const xi = p.We[eOff + i];
      for (let j = 0; j < H; j++) g.Wxh[i * H + j] += dt[j] * xi;
    }
    for (let i = 0; i < H; i++) {
      const hp = hs[hPrev + i];
      for (let j = 0; j < H; j++) g.Whh[i * H + j] += dt[j] * hp;
    }
    for (let i = 0; i < E; i++) {
      let s = 0;
      for (let j = 0; j < H; j++) s += p.Wxh[i * H + j] * dt[j];
      g.We[eOff + i] += s;
    }
    for (let i = 0; i < H; i++) {
      let s = 0;
      for (let j = 0; j < H; j++) s += p.Whh[i * H + j] * dt[j];
      dhNext[i] = s;
    }
  }
}
function adamStep(rnn, g, lr) {
  rnn.t++;
  const { params: p, adam } = rnn;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, rnn.t), bc2 = 1 - Math.pow(b2, rnn.t);
  for (const k of Object.keys(p)) {
    const pk = p[k], gk = g[k], mk = adam[k].m, vk = adam[k].v;
    for (let i = 0; i < pk.length; i++) {
      const gi = Math.max(-5, Math.min(5, gk[i]));
      mk[i] = b1 * mk[i] + (1 - b1) * gi;
      vk[i] = b2 * vk[i] + (1 - b2) * gi * gi;
      pk[i] -= lr * (mk[i] / bc1) / (Math.sqrt(vk[i] / bc2) + eps);
    }
  }
}
function makeSeq(pair, vocab) {
  const bos = vocab.words.get('<bos>'), sep = vocab.words.get('<sep>'), eos = vocab.words.get('<eos>');
  const ids = [bos, ...rnnEncode(pair[0], vocab), sep, ...rnnEncode(pair[1], vocab), eos];
  return { input: ids.slice(0, -1), target: ids.slice(1), ids, pair };
}
// Next-word probabilities after a prompt (used by the Guess display).
function rnnNextProbs(rnn, promptIds) {
  const { params: p, H, V, E } = rnn;
  let h = new Float64Array(H);
  for (const id of promptIds) {
    const hn = new Float64Array(H);
    const eOff = id * E;
    for (let j = 0; j < H; j++) {
      let s = p.bh[j];
      for (let i = 0; i < E; i++) s += p.Wxh[i * H + j] * p.We[eOff + i];
      for (let i = 0; i < H; i++) s += p.Whh[i * H + j] * h[i];
      hn[j] = Math.tanh(s);
    }
    h = hn;
  }
  const logits = new Float64Array(V);
  let mx = -Infinity;
  for (let k = 0; k < V; k++) {
    let s = p.by[k];
    for (let j = 0; j < H; j++) s += p.Why[j * V + k] * h[j];
    logits[k] = s;
    if (s > mx) mx = s;
  }
  const probs = new Float64Array(V);
  let sum = 0;
  for (let k = 0; k < V; k++) { probs[k] = Math.exp(logits[k] - mx); sum += probs[k]; }
  for (let k = 0; k < V; k++) probs[k] /= sum;
  return probs;
}
// Greedy generation: prompt ids -> answer words until <eos> or 8 tokens.
function rnnGenerate(rnn, promptIds, vocab, maxNew) {
  const { params: p, H, V, E } = rnn;
  let h = new Float64Array(H);
  const eos = vocab.words.get('<eos>');
  const feed = (id) => {
    const hn = new Float64Array(H);
    const eOff = id * E;
    for (let j = 0; j < H; j++) {
      let s = p.bh[j];
      for (let i = 0; i < E; i++) s += p.Wxh[i * H + j] * p.We[eOff + i];
      for (let i = 0; i < H; i++) s += p.Whh[i * H + j] * h[i];
      hn[j] = Math.tanh(s);
    }
    h = hn;
  };
  const predict = () => {
    let best = -1, bestVal = -Infinity;
    for (let k = 0; k < V; k++) {
      let s = p.by[k];
      for (let j = 0; j < H; j++) s += p.Why[j * V + k] * h[j];
      if (s > bestVal) { bestVal = s; best = k; }
    }
    return best;
  };
  for (const id of promptIds) feed(id);
  const out = [];
  for (let n = 0; n < (maxNew || 8); n++) {
    const id = predict();
    if (id === eos) break;
    out.push({ id, word: vocab.inv[id] });
    feed(id);
  }
  return out;
}
function rnnAnswer(rnn, vocab, question) {
  const bos = vocab.words.get('<bos>'), sep = vocab.words.get('<sep>');
  const prompt = [bos, ...rnnEncode(question, vocab), sep];
  return rnnGenerate(rnn, prompt, vocab).map((o) => o.word).join(' ');
}

// ---------- the live training run ----------
const RNN = {
  rnn: null, vocab: null, seqs: [], sampleSeq: null,
  steps: 0, running: false, timer: null, lossHist: [], checkAcc: 0,
  userPaused: false, lastBatch: [], lastUpdate: null, birth: null, visible: new Set(),
};
function rnnParamCount() {
  const { V, E, H } = RNN.rnn;
  return V * E + E * H + H * H + H + H * V + V;
}
function rnnInit(seed) {
  RNN.vocab = buildVocab(CORPUS);
  RNN.seqs = CORPUS.map((pair) => makeSeq(pair, RNN.vocab));
  RNN.sampleSeq = makeSeq([SAMPLE_Q, SAMPLE_A], RNN.vocab);
  RNN.rnn = makeRnn(RNN.vocab.words.size, seed);
  RNN.steps = 0; RNN.lossHist = []; RNN.checkAcc = 0;
  RNN.lastBatch = []; RNN.lastUpdate = null;
  rnnCaptureBirth();
}
function rnnCaptureBirth() {
  const rnn = RNN.rnn, vocab = RNN.vocab;
  const marsId = vocab.words.get('mars');
  const emb = Array.from(rnn.params.We.slice(marsId * EMB, marsId * EMB + 6)).map((v) => fmt(v, 3));
  const firstAnswer = rnnAnswer(rnn, vocab, SAMPLE_Q);
  RNN.birth = { emb, firstAnswer, paramCount: rnnParamCount(), vocabSize: vocab.words.size };
}
function rnnTrainStepOnce() {
  const rnn = RNN.rnn;
  const marsId = RNN.vocab.words.get('mars');
  const wBefore = [rnn.params.We[marsId * EMB], rnn.params.Why[0 * rnn.V + marsId], rnn.params.Whh[0]];
  const lossBefore = rnnForward(rnn, RNN.sampleSeq.input, RNN.sampleSeq.target).loss;
  const rng = mulberry32(RNN.steps * 7919 + 13);
  const g = zeroGrads(rnn);
  let loss = 0;
  const batch = [];
  for (let b = 0; b < RNN_BATCH; b++) {
    const s = RNN.seqs[Math.floor(rng() * RNN.seqs.length)];
    batch.push(s);
    const fwd = rnnForward(rnn, s.input, s.target);
    rnnBackward(rnn, g, s.input, s.target, fwd);
    loss += fwd.loss;
  }
  for (const k of Object.keys(g)) for (let i = 0; i < g[k].length; i++) g[k][i] /= RNN_BATCH;
  adamStep(rnn, g, rnnLr(RNN.steps));
  const lossAfter = rnnForward(rnn, RNN.sampleSeq.input, RNN.sampleSeq.target).loss;
  const wAfter = [rnn.params.We[marsId * EMB], rnn.params.Why[0 * rnn.V + marsId], rnn.params.Whh[0]];
  RNN.lastUpdate = { wBefore, wAfter, lossBefore, lossAfter, q: batch[0].pair[0], a: batch[0].pair[1] };
  RNN.lastBatch = batch;
  RNN.steps++;
  RNN.lossHist.push(loss / RNN_BATCH);
}
// Training loop: run steps in a ~25ms time budget, then yield so the page
// never freezes — it trains as fast as the device allows.
function rnnTick() {
  if (!RNN.running) return;
  const t0 = performance.now();
  do { rnnTrainStepOnce(); } while (performance.now() - t0 < 25);
  renderRnnStats();
  renderTrainExamples();
  renderGuessDisplay();
  renderLossDisplay();
  renderUpdateDisplay();
  if (RNN.steps % 20 === 0) drawLoss();
  if (RNN.steps % 100 === 0) rnnCheckAccuracy();
  RNN.timer = setTimeout(rnnTick, 16);
}
function rnnCheckAccuracy() {
  let ok = 0;
  for (const i of CHECK_IDX) {
    const [q, a] = CORPUS[i];
    if (rnnAnswer(RNN.rnn, RNN.vocab, q) === a) ok++;
  }
  RNN.checkAcc = ok / CHECK_IDX.length;
  renderRnnStats();
}
function renderRnnStats() {
  const avg = RNN.lossHist.slice(-20).reduce((a, c) => a + c, 0) / Math.max(1, Math.min(20, RNN.lossHist.length));
  $('trainStats').textContent = 'Steps: ' + RNN.steps + ' · Examples fed: ' + (RNN.steps * RNN_BATCH) + ' · Loss (recent avg): ' + fmt(avg, 3) + ' · Check questions right: ' + Math.round(RNN.checkAcc * CHECK_IDX.length) + ' of ' + CHECK_IDX.length;
  const rnn = RNN.rnn;
  const marsId = RNN.vocab.words.get('mars');
  const emb = Array.from(rnn.params.We.slice(marsId * EMB, marsId * EMB + 4)).map((v) => fmt(v, 2)).join(' ');
  $('liveWeights').innerHTML = 'Live weights — the word “mars” as 16 numbers (first 4 shown): <b>' + emb + '</b> · output bias for “mars”: <b>' + fmt(rnn.params.by[marsId], 2) + '</b> · these numbers move a little on every step.';
}
function renderTrainExamples() {
  const el = $('trainExamples');
  if (!RNN.lastBatch.length) {
    el.textContent = 'No examples fed yet — keep scrolling and it starts learning.';
    return;
  }
  const shown = RNN.lastBatch.slice(0, 4).map((s) => s.pair[0] + ' → ' + s.pair[1]).join(' · ');
  el.innerHTML = '<b>Latest batch fed in</b> (examples ' + (RNN.steps * RNN_BATCH - RNN_BATCH + 1) + '–' + (RNN.steps * RNN_BATCH) + ' of the run): ' + esc(shown) + ' · …';
}
function renderBirth() {
  const b = RNN.birth;
  $('birthWeights').innerHTML = 'The word “mars” starts as 16 random numbers — the first 6: <b>' + b.emb.join(', ') + '</b> · every one of the ' + b.vocabSize + ' words starts like this, so the whole model is <b>' + b.paramCount.toLocaleString() + ' random numbers</b> that know nothing yet.';
  $('birthGuess').innerHTML = 'Ask it “' + SAMPLE_Q + '” before it has seen a single fact, and it answers: <b>“' + esc(b.firstAnswer || '(nothing)') + '”</b> — pure nonsense from random weights. That is what “untrained” looks like.';
}
function renderGuessDisplay() {
  if (!RNN.rnn) return;
  const vocab = RNN.vocab;
  const prompt = [vocab.words.get('<bos>'), ...rnnEncode(SAMPLE_Q, vocab), vocab.words.get('<sep>')];
  const probs = rnnNextProbs(RNN.rnn, prompt);
  const idx = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b] - probs[a]).slice(0, 3);
  const rows = idx.map((i) => '<div class="row"><span>“' + esc(vocab.inv[i]) + '”</span><b>' + (probs[i] * 100).toFixed(1) + '%</b></div>').join('');
  $('guessDisplay').innerHTML = 'After reading “' + SAMPLE_Q + '”, the model’s top guesses for the next word are:' + rows +
    '<div class="row"><span>Correct first word</span><b>“mars”</b></div>';
}
function renderLossDisplay() {
  if (!RNN.rnn) return;
  const vocab = RNN.vocab;
  const fwd = rnnForward(RNN.rnn, RNN.sampleSeq.input, RNN.sampleSeq.target);
  const nQ = SAMPLE_Q.split(' ').length;
  const marsId = vocab.words.get('mars');
  const pFirst = fwd.probs[(nQ + 1) * RNN.rnn.V + marsId];
  const lossFirst = -Math.log(Math.max(1e-12, pFirst));
  $('lossDisplay').innerHTML =
    '<div class="row"><span>Chance it gives the right first word (“mars”)</span><b>' + (pFirst * 100).toFixed(1) + '%</b></div>' +
    '<div class="row"><span>Loss on that word (−log of the chance)</span><b>' + fmt(lossFirst, 3) + '</b></div>' +
    '<div class="row"><span>Loss over the whole example (all words)</span><b>' + fmt(fwd.loss, 3) + '</b></div>' +
    '<div class="row"><span>Steps trained so far</span><b>' + RNN.steps + '</b></div>';
}
function renderUpdateDisplay() {
  const el = $('updateDisplay');
  const u = RNN.lastUpdate;
  if (!u) { el.textContent = 'No learning step has happened yet — keep scrolling.'; return; }
  el.innerHTML = 'Most recent nudge, after the example “' + esc(u.q) + ' → ' + esc(u.a) + '”:' +
    '<div class="row"><span>Loss on the sample question, before → after</span><b>' + fmt(u.lossBefore, 3) + ' → ' + fmt(u.lossAfter, 3) + '</b></div>' +
    '<div class="row"><span>One weight in “mars” (embedding), before → after</span><b>' + fmt(u.wBefore[0], 4) + ' → ' + fmt(u.wAfter[0], 4) + '</b></div>' +
    '<div class="row"><span>One output weight for “mars”, before → after</span><b>' + fmt(u.wBefore[1], 4) + ' → ' + fmt(u.wAfter[1], 4) + '</b></div>' +
    '<div class="row"><span>One hidden-to-hidden weight, before → after</span><b>' + fmt(u.wBefore[2], 4) + ' → ' + fmt(u.wAfter[2], 4) + '</b></div>';
}
function drawRnnDiagram() {
  const cv = $('rnnCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const box = (x, y, w, h, label, sub) => {
    ctx.fillStyle = '#10131a'; ctx.strokeStyle = '#333a48'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(x, y, w, h, 8); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#e8eaf0'; ctx.font = 'bold 13px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(label, x + w / 2, y + h / 2 - 2);
    ctx.fillStyle = '#9aa0b0'; ctx.font = '11px system-ui, sans-serif';
    ctx.fillText(sub, x + w / 2, y + h / 2 + 14);
  };
  const arrow = (x1, x2, y) => {
    ctx.strokeStyle = '#2f6fed'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x2, y); ctx.stroke();
    ctx.fillStyle = '#2f6fed';
    ctx.beginPath(); ctx.moveTo(x2, y); ctx.lineTo(x2 - 8, y - 5); ctx.lineTo(x2 - 8, y + 5); ctx.closePath(); ctx.fill();
  };
  const y = 70;
  box(10, y, 130, 56, 'word', '“mars”');
  arrow(140, 165, y + 28);
  box(165, y, 130, 56, 'embedding', '16 numbers');
  arrow(295, 320, y + 28);
  box(320, y, 130, 56, 'hidden state', '64 numbers');
  arrow(450, 475, y + 28);
  box(475, y, 150, 56, 'next word', '298 chances');
  ctx.fillStyle = '#7d8394'; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('SCHEMATIC — one word at a time, left to right. The real numbers are in the sections above.', 10, H - 14);
}
function drawLoss() {
  const cv = $('lossCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const data = RNN.lossHist;
  if (data.length < 2) return;
  let mx = 0; data.forEach((v) => { mx = Math.max(mx, v); });
  mx = Math.max(mx, 0.1);
  ctx.strokeStyle = '#2f6fed'; ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = 8 + (i / (data.length - 1)) * (W - 16);
    const y = H - 14 - (v / mx) * (H - 28);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#9aa0b0'; ctx.font = '11px system-ui, sans-serif';
  ctx.fillText('loss over training — it should fall from about 5.7 toward 0', 8, 14);
}
function rnnStart() {
  if (RNN.running) return;
  RNN.running = true;
  $('trainBtn').textContent = 'Pause';
  RNN.timer = setTimeout(rnnTick, 16);
}
function rnnPause() {
  if (!RNN.running) return;
  RNN.running = false;
  clearTimeout(RNN.timer);
  $('trainBtn').textContent = RNN.steps > 0 ? 'Resume training' : 'Start training';
}
function rnnToggle() {
  if (RNN.running) { rnnPause(); RNN.userPaused = true; }
  else { RNN.userPaused = false; rnnStart(); }
}
function stepOnceSmall() {
  RNN.userPaused = true;
  if (RNN.running) rnnPause();
  rnnTrainStepOnce();
  renderRnnStats();
  renderTrainExamples();
  renderGuessDisplay();
  renderLossDisplay();
  renderUpdateDisplay();
  drawLoss();
}
function rnnReset() {
  rnnPause();
  RNN.userPaused = false;
  rnnInit(42 + Math.floor(Math.random() * 1000));
  renderBirth();
  renderGuessDisplay();
  renderLossDisplay();
  renderUpdateDisplay();
  renderRnnStats();
  renderTrainExamples();
  drawLoss();
  drawRnnDiagram();
}
// Auto-start when any journey section scrolls into view, pause when all are
// scrolled away — the user literally sees it learn as he scrolls down.
function setupTrainObserver() {
  const ids = ['step4Birth', 'step4Data', 'step4Guess', 'step4Loss', 'step4Update', 'step4', 'step4Works'];
  if (!('IntersectionObserver' in window)) { rnnStart(); return; }
  const obs = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) RNN.visible.add(entry.target.id);
      else RNN.visible.delete(entry.target.id);
    });
    if (RNN.visible.size > 0) { if (!RNN.userPaused && !RNN.running) rnnStart(); }
    else if (RNN.running) rnnPause();
  }, { threshold: 0.1 });
  ids.forEach((id) => { const el = $(id); if (el) obs.observe(el); });
}
// ---------- the test: ask the small model ----------
function askSmall() {
  const raw = $('askInput').value.trim();
  if (!raw) return;
  const q = raw.toLowerCase().replace(/\?/g, ' ?').replace(/[.!,]/g, '').replace(/\s+/g, ' ').trim();
  const words = q.split(' ').filter((w) => w !== '?');
  const unknown = [...new Set(words.filter((w) => !RNN.vocab.words.has(w)))];
  const ans = rnnAnswer(RNN.rnn, RNN.vocab, q.endsWith('?') ? q : q + ' ?');
  let html = '<b>You asked:</b> ' + esc(raw) + '<br><b>It answered:</b> ' + esc(ans || '(nothing — it stopped right away)');
  if (unknown.length) html += '<br><span style="color:#ffb37b">It never learned the word' + (unknown.length > 1 ? 's' : '') + ' ' + esc(unknown.map((w) => '“' + w + '”').join(', ')) + ' — so that part of your question is a guess at best.</span>';
  html += '<br><span style="color:#9aa0b0">Answered from its weights only — it never looks anything up. It only knows the ' + CORPUS.length + ' facts it trained on, so expect rough answers.</span>';
  $('askAnswer').innerHTML = html;
  $('askStatus').textContent = 'Trained for ' + RNN.steps + ' steps · ' + Math.round(RNN.checkAcc * CHECK_IDX.length) + ' of ' + CHECK_IDX.length + ' check questions right.';
}
function checkAllSmall() {
  const btn = $('checkAllBtn');
  btn.disabled = true;
  $('checkAllResult').textContent = 'Checking all ' + CORPUS.length + ' questions — this takes a few seconds…';
  setTimeout(() => {
    let ok = 0;
    const misses = [];
    for (const [q, a] of CORPUS) {
      const got = rnnAnswer(RNN.rnn, RNN.vocab, q);
      if (got === a) ok++;
      else if (misses.length < 5) misses.push('“' + q + '” → got “' + got + '”, right answer “' + a + '”');
    }
    $('checkAllResult').innerHTML = '<b>' + ok + ' of ' + CORPUS.length + ' right (' + (100 * ok / CORPUS.length).toFixed(0) + '%)</b>' +
      (misses.length ? '<br>Some it still gets wrong:<br>' + esc(misses.join(' · ')) : '<br>It got every single one right.');
    btn.disabled = false;
  }, 30);
}

// ---------- STEP 5: next-word prediction from the real logits ----------
let nextPrompt = 'The capital of France is';
async function nextWordOnce(promptText) {
  const enc = tokenizer(promptText, { return_tensor: false });
  const inputIds = enc.input_ids;
  const attn = enc.attention_mask;
  const out = await model({ input_ids: inputIds, attention_mask: attn });
  const logits = out.logits; // shape [1, seq, vocab]
  const vocabSize = (model.config && model.config.vocab_size) || 151936;
  const last = logits.data.slice(logits.data.length - vocabSize);
  let maxLogit = -Infinity;
  for (let i = 0; i < last.length; i++) if (last[i] > maxLogit) maxLogit = last[i];
  const probs = new Float64Array(last.length);
  let sum = 0;
  for (let i = 0; i < last.length; i++) { probs[i] = Math.exp(last[i] - maxLogit); sum += probs[i]; }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  const idx = Array.from({ length: probs.length }, (_, i) => i);
  idx.sort((a, b) => probs[b] - probs[a]);
  return idx.slice(0, 5).map((i) => ({ id: i, word: tokenizer.decode([i]), p: probs[i] }));
}
async function runNextWord() {
  if (!modelReady) { $('nextStatus').textContent = 'Wait for the model to finish loading.'; return; }
  $('nextBtn').disabled = true;
  $('keepBtn').disabled = true;
  $('nextStatus').textContent = 'Asking the model for the next word…';
  try {
    const top = await nextWordOnce(nextPrompt);
    const el = $('top5');
    el.innerHTML = '';
    top.forEach((t) => {
      const row = document.createElement('div');
      row.className = 'top5-row';
      row.innerHTML = '<span class="w">' + esc(t.word) + '</span><span class="bar"><i style="width:' + Math.max(1, t.p * 100) + '%"></i></span><span class="p">' + (t.p * 100).toFixed(1) + '%</span>';
      el.appendChild(row);
    });
    $('nextStatus').textContent = 'The model’s favourite next word for “' + nextPrompt + '” is “' + top[0].word + '” (' + (top[0].p * 100).toFixed(1) + '%). Keep writing to append it and predict again.';
    $('builtSentence').innerHTML = esc(nextPrompt) + ' <b>' + esc(top[0].word) + '</b>';
    $('keepBtn').dataset.nextWord = top[0].word;
  } catch (e) {
    $('nextStatus').textContent = 'Prediction failed: ' + ((e && e.message) || e);
  }
  $('nextBtn').disabled = false;
  $('keepBtn').disabled = false;
}
function keepWriting() {
  const w = $('keepBtn').dataset.nextWord;
  if (!w) return;
  nextPrompt = nextPrompt + w;
  $('nextInput').value = nextPrompt;
  $('builtSentence').textContent = nextPrompt;
  $('keepBtn').dataset.nextWord = '';
  runNextWord();
}

// ---------- CHAT: the real model, streaming ----------
let chatBusy = false;
async function sendChat() {
  const q = $('chatInput').value.trim();
  if (!q || chatBusy || !modelReady) return;
  chatBusy = true;
  $('chatSend').disabled = true;
  $('chatInput').value = '';
  $('chatStatus').textContent = 'Thinking… (a small model on a phone CPU can take a while before the first word)';
  const log = $('chatLog');
  const userBubble = document.createElement('div');
  userBubble.className = 'chat-msg user';
  userBubble.textContent = q;
  log.appendChild(userBubble);
  const bubble = document.createElement('div');
  bubble.className = 'chat-msg';
  bubble.innerHTML = '<span class="stream-cursor"></span>';
  log.appendChild(bubble);
  log.scrollTop = log.scrollHeight;
  let cancelled = false;
  let streamer = null;
  try {
    const prompt = tokenizer.apply_chat_template(
      [{ role: 'system', content: 'You are a helpful assistant. Answer briefly and simply.' }, { role: 'user', content: q }],
      { tokenize: false, add_generation_prompt: true }
    );
    const enc = tokenizer(prompt, { return_tensor: false });
    const inputIds = enc.input_ids;
    const attn = enc.attention_mask;
    let text = '';
    if (T.TextStreamer) {
      streamer = new T.TextStreamer(tokenizer, {
        skip_prompt: true,
        callback_function: (t) => { if (!cancelled) { text += t; bubble.innerHTML = esc(text) + '<span class="stream-cursor"></span>'; } },
      });
    }
    const gen = model.generate(
      { input_ids: inputIds, attention_mask: attn },
      { max_new_tokens: GEN_MAX_TOKENS, temperature: 0.7, top_p: 0.8, repetition_penalty: 1.1, do_sample: true, streamer }
    );
    const result = await withTimeout(gen, GEN_TIMEOUT_MS, 'Answer generation');
    if (cancelled) return;
    if (!streamer) {
      const allIds = Array.from(result.data).map((x) => Number(x));
      const newIds = allIds.slice(inputIds.length);
      bubble.textContent = tokenizer.decode(newIds) || '(no text came back — try again)';
    } else {
      bubble.textContent = text || '(no text came back — try again)';
    }
    $('chatStatus').textContent = 'Done. Ask another.';
  } catch (e) {
    cancelled = true;
    const msg = (e && e.message) || String(e);
    if (modelDevice === 'webgpu') {
      // One fallback: reload on WASM and retry once.
      $('chatStatus').textContent = 'Generation failed on WebGPU — reloading the model on WASM and retrying…';
      try {
        model = await loadModelOnce('wasm', 'q4');
        modelDevice = 'WASM';
        embedFileName = 'model_q4.onnx';
        modelReady = true;
        setBadge('genBadge', 'Thinking model ready — Qwen 0.5B (WASM)');
        $('chatInput').disabled = false;
        $('chatSend').disabled = false;
        bubble.textContent = 'I hit a problem on the WebGPU path and reloaded on the CPU path. Ask me again — it should work now.';
        $('chatStatus').textContent = 'Reloaded on WASM. Ask again.';
        return;
      } catch (e2) {
        bubble.textContent = 'Generation failed: ' + msg + ' (WASM reload also failed: ' + ((e2 && e2.message) || e2) + ')';
        $('chatStatus').textContent = 'Generation failed: ' + msg;
        return;
      }
    }
    bubble.textContent = 'Generation failed: ' + msg + ' — the model did not answer. Try again or reload the page.';
    $('chatStatus').textContent = 'Generation failed: ' + msg;
  } finally {
    chatBusy = false;
    $('chatSend').disabled = false;
  }
}

// ---------- boot ----------
function init() {
  renderModelStats();
  buildNodeSliders();
  updateNodeMath();
  rnnInit(42);
  renderBirth();
  renderGuessDisplay();
  renderLossDisplay();
  renderUpdateDisplay();
  renderRnnStats();
  renderTrainExamples();
  drawRnnDiagram();
  drawLoss();
  $('vocabLine').textContent = CORPUS.length + ' question–answer pairs';
  $('nextInput').value = nextPrompt;

  $('tokBtn').addEventListener('click', runTokenizerDemo);
  $('tokInput').addEventListener('input', runTokenizerDemo);
  $('nextBtn').addEventListener('click', runNextWord);
  $('keepBtn').addEventListener('click', keepWriting);
  $('chatSend').addEventListener('click', sendChat);
  $('chatInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') sendChat(); });
  $('trainBtn').addEventListener('click', rnnToggle);
  $('resetBtn').addEventListener('click', rnnReset);
  $('stepOnceBtn').addEventListener('click', stepOnceSmall);
  $('askBtn').addEventListener('click', askSmall);
  $('askInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') askSmall(); });
  $('checkAllBtn').addEventListener('click', checkAllSmall);
  buildAskExamples();
  $('wordChips').innerHTML = '<button type="button" disabled>Waiting for the model…</button>';
  setupTrainObserver();

  loadTokenizer();
  fetchConfig();
  loadModel();
}
function buildAskExamples() {
  const wrap = $('askExamples');
  wrap.innerHTML = '';
  ['What planet is called the red planet?', 'What do cows eat?', 'What fruit is yellow?', 'How many days are in a week?', 'What is the largest ocean?'].forEach((q) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = q;
    b.addEventListener('click', () => { $('askInput').value = q; askSmall(); });
    wrap.appendChild(b);
  });
}
document.addEventListener('DOMContentLoaded', init);
