// Big AI tab — load a real pretrained model, layer by layer, and
// experiment on it.
//
// The headline model is Qwen2.5-0.5B-Instruct: about half a billion
// parameters, small enough to have a real chance on a modern phone,
// and big enough to actually answer questions. The 1.5B and 3B
// options are the same family scaled up, for a computer or a brave
// phone.
//
// Nothing here downloads when the tab opens. The WebLLM engine is
// imported from its CDN only inside loadModel(), after the Load
// button is pressed, and the model weights stream from the
// WebLLM/Hugging Face CDN at runtime. No weights live in this repo.
//
// Experiment controls, all wired to real generation:
//   - temperature and top-p pass straight to WebLLM's chat API;
//   - WebLLM has no native top-k parameter, so top-k is implemented
//     with WebLLM's LogitProcessor hook: before each token is
//     sampled, every logit outside the top k is masked to -infinity.
//     That is a real top-k cut, not a decorative slider. It does
//     force the logits to be read back every token, so generation
//     is slower than plain WebLLM chat.
//   - logprobs/top_logprobs are requested on chat replies, and the
//     latest token's top alternatives are shown with real
//     probabilities (exp of the logprob WebLLM returns).
//   - the system prompt is editable and is sent with every chat
//     message and every quiz question.
//   - the 50-question quiz reuses the Testing tab's exact questions,
//     expected answers, and PASS rule (imported from testing.js),
//     so the score sits directly next to those baselines.
import { FACTS, scoreFact, TEST_RESULTS } from './testing.js';

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

// Pinned WebLLM build (the version whose API this tab was written
// against: CreateMLCEngine, initProgressCallback, logprobs,
// top_logprobs, logitProcessorRegistry, unload).
const WEBLLM_URL = 'https://esm.run/@mlc-ai/web-llm@0.2.89';

// Model ladder. IDs, context, and estimated VRAM are from WebLLM's
// prebuilt model list. Download sizes are the q4 weight shards plus
// tokenizer files on Hugging Face (about 290 MB / 880 MB / 1.75 GB
// for the q4f16 builds; the q4f32 fallback builds are a little
// bigger because their scales are 32-bit). Layer counts and
// parameter counts are the Qwen2.5 architecture's real numbers.
// q4f16 needs the WebGPU shader-f16 feature; without it the tab
// loads the q4f32 build of the same model instead.
export const BIGAI_MODELS = [
  {
    key: 'qwen05',
    name: 'Qwen2.5-0.5B-Instruct',
    headline: 'Start here — the half-billion experiment model',
    params: 'about 0.49 billion parameters',
    layers: 24,
    downloadMB: 290,
    downloadMB32: 320,
    vram: 'about 945 MB',
    vram32: 'about 1.0 GB',
    device:
      'Best phone shot: a modern phone with WebGPU and roughly 1 GB of GPU memory to spare. Not literally any phone — old or low-memory phones will fail or get the tab killed. Easy on a computer.',
    id16: 'Qwen2.5-0.5B-Instruct-q4f16_1-MLC',
    id32: 'Qwen2.5-0.5B-Instruct-q4f32_1-MLC'
  },
  {
    key: 'qwen15',
    name: 'Qwen2.5-1.5B-Instruct',
    headline: 'Three times bigger, noticeably smarter',
    params: 'about 1.54 billion parameters',
    layers: 28,
    downloadMB: 880,
    downloadMB32: 980,
    vram: 'about 1.6 GB',
    vram32: 'about 1.8 GB',
    device:
      'Many modern WebGPU phones can try it, but 1.6–1.8 GB of GPU memory is a real risk on a phone — expect possible tab kills. Comfortable on most computers with WebGPU.',
    id16: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC',
    id32: 'Qwen2.5-1.5B-Instruct-q4f32_1-MLC'
  },
  {
    key: 'qwen3',
    name: 'Qwen2.5-3B-Instruct',
    headline: 'The big one — computer territory',
    params: 'about 3.09 billion parameters',
    layers: 36,
    downloadMB: 1750,
    downloadMB32: 1940,
    vram: 'about 2.4 GB',
    vram32: 'about 2.8 GB',
    device:
      'Borderline on phones: only a high-memory phone has a chance, and it may still be killed. Fine on a computer with WebGPU and a few GB of GPU memory.',
    id16: 'Qwen2.5-3B-Instruct-q4f16_1-MLC',
    id32: 'Qwen2.5-3B-Instruct-q4f32_1-MLC'
  }
];

let B_READY = false;
let selectedKey = 'qwen05'; // the 0.5B is the point of the tab
let webllm = null;
let engine = null;
let loadedModel = null; // { model, modelId, build }
let busy = false; // loading, chatting, or quizzing — one at a time
let quizStop = false;
let history = []; // chat turns: { role, content }
let activeTopK = 40;

const modelByKey = (key) => BIGAI_MODELS.find((m) => m.key === key) || BIGAI_MODELS[0];
const fmtMB = (mb) => (mb >= 1000 ? (mb / 1000).toFixed(2) + ' GB' : Math.round(mb) + ' MB');

function setLoadStatus(text) {
  const el = $('bLoadStatus');
  if (el) el.textContent = text;
}
function setChatStatus(text) {
  const el = $('bChatStatus');
  if (el) el.textContent = text;
}
function setQuizStatus(text) {
  const el = $('bQuizStatus');
  if (el) el.textContent = text;
}

// ---------- model cards + layer stack ----------
function renderModelCards() {
  const wrap = $('bModelCards');
  if (!wrap) return;
  wrap.innerHTML = BIGAI_MODELS.map((m) => {
    const checked = m.key === selectedKey ? ' checked' : '';
    const sel = m.key === selectedKey ? ' b-model-sel' : '';
    return (
      '<label class="b-model' + sel + '">' +
      '<input type="radio" name="bModel" value="' + m.key + '"' + checked + '> ' +
      '<b>' + esc(m.name) + '</b> — ' + esc(m.headline) + '<br>' +
      esc(m.params) + ' · ' + m.layers + ' transformer layers · 4K context<br>' +
      'Download: about ' + fmtMB(m.downloadMB) + ' (q4f16) or ' + fmtMB(m.downloadMB32) +
      ' (q4f32 fallback) · GPU memory while running: ' + esc(m.vram) +
      ' (q4f16) or ' + esc(m.vram32) + ' (q4f32)<br>' +
      '<span class="b-device">' + esc(m.device) + '</span><br>' +
      '<span class="b-modelid">' + esc(m.id16) + ' / ' + esc(m.id32) + '</span>' +
      '</label>'
    );
  }).join('');
}

function renderLayers(progress) {
  const stack = $('bLayerStack');
  if (!stack) return;
  const m = modelByKey(selectedKey);
  const lit = Math.round(Math.max(0, Math.min(1, progress || 0)) * m.layers);
  let html = '';
  for (let i = 0; i < m.layers; i++) {
    const cls = i < lit ? 'b-layer lit' : i === lit && progress > 0 && progress < 1 ? 'b-layer filling' : 'b-layer';
    html += '<div class="' + cls + '">Layer ' + (i + 1) + '</div>';
  }
  stack.innerHTML = html;
  const label = $('bLayerLabel');
  if (label)
    label.textContent =
      m.name + ' has ' + m.layers + ' real transformer layers. ' +
      (progress >= 1
        ? 'All ' + m.layers + ' are in GPU memory.'
        : lit + ' of ' + m.layers + ' lit so far (proportional to WebLLM’s overall load progress — weight shards do not map exactly one-to-one onto layers, so this fill is approximate).');
}

function renderProgress(report, model, downloadMB) {
  const wrap = $('bProgressWrap');
  if (wrap) wrap.hidden = false;
  const p = Math.max(0, Math.min(1, (report && report.progress) || 0));
  const fill = $('bProgressFill');
  if (fill) fill.style.width = Math.round(p * 100) + '%';
  const text = $('bProgressText');
  if (text)
    text.textContent =
      Math.round(p * 100) + '% — about ' + fmtMB(p * downloadMB) + ' of about ' +
      fmtMB(downloadMB) + ' of model processed (download or cache, plus shader setup; estimated from WebLLM’s overall progress).';
  const raw = $('bProgressRaw');
  if (raw && report && report.text) raw.textContent = report.text;
  renderLayers(p);
}

// ---------- experiment settings ----------
function readSettings() {
  const num = (id, fallback) => {
    const v = parseFloat(($(id) || {}).value);
    return Number.isFinite(v) ? v : fallback;
  };
  const temperature = Math.max(0, Math.min(2, num('bTemp', 0.7)));
  const topK = Math.max(1, Math.min(100, Math.round(num('bTopK', 40))));
  const topP = Math.max(0.05, Math.min(1, num('bTopP', 0.95)));
  activeTopK = topK;
  return { temperature, topK, topP };
}

function syncKnobLabels() {
  const s = readSettings();
  const set = (id, v) => {
    const el = $(id);
    if (el) el.textContent = v;
  };
  set('bTempVal', s.temperature.toFixed(2));
  set('bTopKVal', String(s.topK));
  set('bTopPVal', s.topP.toFixed(2));
}

function systemPrompt() {
  const el = $('bSystem');
  const v = el ? el.value.trim() : '';
  return v || 'You are a helpful assistant. Answer clearly and briefly.';
}

// Top-k, for real: WebLLM calls this with the raw logits before
// sampling each token. Everything outside the top k is masked out,
// so the sampler can only pick from those k tokens. (Exact ties at
// the cut can keep a token or two extra — that is the honest limit
// of a threshold cut.)
export function applyTopK(logits, k) {
  if (!k || k >= logits.length) return logits;
  const sorted = Float32Array.from(logits).sort();
  const threshold = sorted[logits.length - k];
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] < threshold) logits[i] = -Infinity;
  }
  return logits;
}

const topKProcessor = {
  processLogits(logits) {
    return applyTopK(logits, activeTopK);
  },
  processSampledToken() {},
  resetState() {}
};

function logitProcessorRegistry() {
  const registry = new Map();
  for (const m of BIGAI_MODELS) {
    registry.set(m.id16, topKProcessor);
    registry.set(m.id32, topKProcessor);
  }
  return registry;
}

// ---------- loading ----------
function noWebGpuMessage(reason) {
  return (
    reason +
    ' This tab needs WebGPU — the browser feature that lets a web page run big math on the graphics chip. ' +
    'Without it, none of the three models can run here: the 0.5B (about 290 MB download, about 945 MB GPU memory) is the phone-sized one, ' +
    'the 1.5B (about 880 MB, about 1.6 GB) suits many modern WebGPU phones or a computer, and the 3B (about 1.75 GB, about 2.4 GB) is computer territory. ' +
    'Try a current Chrome/Edge on a computer, or a recent phone browser with WebGPU. Nothing was downloaded. ' +
    'The other tabs on this site still run — they are small models that need no WebGPU.'
  );
}

function setControlsEnabled() {
  const ready = !!loadedModel && !busy;
  for (const id of ['bChatSend', 'bQuizBtn']) {
    const el = $(id);
    if (el) el.disabled = !ready;
  }
  const input = $('bChatInput');
  if (input) input.disabled = !ready;
  const load = $('bLoadBtn');
  if (load) load.disabled = busy;
  const unload = $('bUnloadBtn');
  if (unload) unload.disabled = busy || !loadedModel;
  const stop = $('bQuizStop');
  if (stop) stop.disabled = !busy;
}

async function loadModel() {
  if (busy) return;
  const model = modelByKey(selectedKey);
  busy = true;
  setControlsEnabled();
  try {
    // Probe first, download second: if this device cannot run the
    // model, we say so before a single byte of engine or weights
    // is fetched.
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      setLoadStatus(noWebGpuMessage('This browser does not expose WebGPU at all.'));
      return;
    }
    let adapter = null;
    try {
      adapter = await navigator.gpu.requestAdapter();
    } catch (e) {
      adapter = null;
    }
    if (!adapter) {
      setLoadStatus(
        noWebGpuMessage('This browser mentions WebGPU, but no usable graphics adapter answered.')
      );
      return;
    }
    const hasF16 = !!(adapter.features && adapter.features.has && adapter.features.has('shader-f16'));
    const modelId = hasF16 ? model.id16 : model.id32;
    const downloadMB = hasF16 ? model.downloadMB : model.downloadMB32;
    if (loadedModel && loadedModel.modelId === modelId && engine) {
      setLoadStatus(model.name + ' is already loaded — talk to it below, or pick a bigger model and press Load.');
      renderLayers(1);
      return;
    }
    setLoadStatus(
      'Loading ' + model.name + ' (' + (hasF16 ? 'q4f16' : 'q4f32 fallback — this GPU lacks shader-f16') +
      ' build, about ' + fmtMB(downloadMB) + ' to download the first time). Fetching the WebLLM engine…'
    );
    renderProgress({ progress: 0, text: 'Starting…' }, model, downloadMB);
    if (!webllm) webllm = await import(WEBLLM_URL);
    const onProgress = (report) => renderProgress(report, model, downloadMB);
    if (engine) {
      if (engine.setInitProgressCallback) engine.setInitProgressCallback(onProgress);
      await engine.reload(modelId);
    } else {
      engine = await webllm.CreateMLCEngine(modelId, {
        initProgressCallback: onProgress,
        logitProcessorRegistry: logitProcessorRegistry()
      });
    }
    loadedModel = { model, modelId, build: hasF16 ? 'q4f16' : 'q4f32' };
    history = [];
    renderChat();
    renderLayers(1);
    const info = $('bLoadedInfo');
    if (info)
      info.textContent =
        'Loaded: ' + model.name + ' — ' + model.params + ', ' + model.layers +
        ' layers, 4-bit quantized (' + loadedModel.build + '), running on this device’s GPU. ' +
        'Model ID: ' + modelId + '.';
    setLoadStatus(
      'Loaded. All ' + model.layers + ' layers are in GPU memory. Chat below, turn the knobs, or run the 50 questions. ' +
      'WebLLM caches the weights in this browser, so loading this model again should be much faster and usually needs no re-download — ' +
      'unless the browser evicts the cache. The engine code itself still comes from the CDN, so full offline use is not promised.'
    );
    const loadBtn = $('bLoadBtn');
    if (loadBtn) loadBtn.textContent = 'Load selected model';
  } catch (e) {
    loadedModel = null;
    const info = $('bLoadedInfo');
    if (info) info.textContent = '';
    setLoadStatus(
      'Loading failed: ' + (e && e.message ? e.message : String(e)) +
      ' — no model is loaded, and nothing here is faked. Common causes: not enough GPU memory for this size (try the 0.5B), ' +
      'the tab being killed by the phone, or a dropped connection mid-download. Press Retry load to try again; ' +
      'shards already fetched are cached, so a retry usually resumes faster.'
    );
    const loadBtn = $('bLoadBtn');
    if (loadBtn) loadBtn.textContent = 'Retry load';
  } finally {
    busy = false;
    setControlsEnabled();
    renderQuizScore();
  }
}

async function unloadModel() {
  if (busy || !engine || !loadedModel) return;
  busy = true;
  setControlsEnabled();
  try {
    await engine.unload();
    loadedModel = null;
    history = [];
    renderChat();
    renderLayers(0);
    const info = $('bLoadedInfo');
    if (info) info.textContent = '';
    setLoadStatus('Unloaded — GPU memory freed. The cached weights stay in the browser, so loading again is fast.');
  } catch (e) {
    setLoadStatus('Unload failed: ' + (e && e.message ? e.message : String(e)));
  } finally {
    busy = false;
    setControlsEnabled();
  }
}

// ---------- generation ----------
async function generate(messages, opts) {
  const s = readSettings();
  const request = {
    messages,
    temperature: s.temperature,
    top_p: s.topP,
    max_tokens: opts.maxTokens || 256,
    stream: !!opts.stream
  };
  if (opts.stream) request.stream_options = { include_usage: true };
  if (opts.logprobs) {
    request.logprobs = true;
    request.top_logprobs = 5;
  }
  const t0 = performance.now();
  let text = '';
  let usage = null;
  let lastLogprobs = null;
  if (opts.stream) {
    const chunks = await engine.chat.completions.create(request);
    for await (const chunk of chunks) {
      const choice = chunk && chunk.choices && chunk.choices[0];
      const piece = choice && choice.delta && choice.delta.content;
      if (piece) {
        text += piece;
        if (opts.onText) opts.onText(text);
      }
      const content = choice && choice.logprobs && choice.logprobs.content;
      if (content && content.length) lastLogprobs = content[content.length - 1];
      if (chunk && chunk.usage) usage = chunk.usage;
    }
  } else {
    const reply = await engine.chat.completions.create(request);
    const choice = reply && reply.choices && reply.choices[0];
    text = (choice && choice.message && choice.message.content) || '';
    usage = reply && reply.usage;
    const content = choice && choice.logprobs && choice.logprobs.content;
    if (content && content.length) lastLogprobs = content[content.length - 1];
  }
  const elapsed = (performance.now() - t0) / 1000;
  const completionTokens = usage && usage.completion_tokens;
  const rate =
    completionTokens && elapsed > 0 ? completionTokens / elapsed : null;
  return { text, usage, elapsed, rate, lastLogprobs, settings: s };
}

function renderChat(streamingText) {
  const log = $('bChatLog');
  if (!log) return;
  let html = history
    .map(
      (m) =>
        '<div class="chat-msg' + (m.role === 'user' ? ' user' : '') + '"><b>' +
        (m.role === 'user' ? 'You' : 'Big AI') + ':</b> ' + esc(m.content) + '</div>'
    )
    .join('');
  if (streamingText !== undefined)
    html +=
      '<div class="chat-msg"><b>Big AI:</b> ' + esc(streamingText) +
      '<span class="stream-cursor"></span></div>';
  log.innerHTML = html || '<div class="chat-msg">No messages yet — load the model, then ask it something.</div>';
}

function renderLogprobs(entry) {
  const el = $('bLogprobs');
  if (!el) return;
  if (!entry || !entry.top_logprobs || !entry.top_logprobs.length) {
    el.innerHTML =
      'Next-token alternatives: WebLLM returned no logprobs for the last reply, so there is nothing honest to show. ' +
      '(At temperature 0 its top_logprobs can collapse to a single certain token.)';
    return;
  }
  const rows = entry.top_logprobs
    .map((t) => {
      const pct = Math.exp(t.logprob) * 100;
      const token = JSON.stringify(String(t.token ?? ''));
      return (
        '<div class="top5-row"><span class="w">' + esc(token) + '</span>' +
        '<span class="bar"><i style="width:' + Math.max(1, Math.min(100, pct)) + '%"></i></span>' +
        '<span class="p">' + pct.toFixed(1) + '%</span></div>'
      );
    })
    .join('');
  el.innerHTML =
    '<b>What the model almost said</b> — top alternatives for its latest token ' +
    JSON.stringify(String(entry.token ?? '')) +
    ', real probabilities from WebLLM logprobs:' + rows;
}

async function sendChat() {
  if (busy || !loadedModel) return;
  const input = $('bChatInput');
  const prompt = input ? input.value.trim() : '';
  if (!prompt) {
    setChatStatus('Type a message first.');
    return;
  }
  busy = true;
  setControlsEnabled();
  history.push({ role: 'user', content: prompt });
  if (input) input.value = '';
  renderChat('');
  setChatStatus('Generating on this device…');
  try {
    const messages = [{ role: 'system', content: systemPrompt() }, ...history];
    const out = await generate(messages, {
      stream: true,
      logprobs: true,
      maxTokens: 256,
      onText: (t) => renderChat(t)
    });
    history.push({ role: 'assistant', content: out.text });
    renderChat();
    renderLogprobs(out.lastLogprobs);
    const rateEl = $('bRate');
    if (rateEl)
      rateEl.textContent = out.rate
        ? 'Last reply: ' + out.usage.completion_tokens + ' tokens in ' +
          out.elapsed.toFixed(1) + ' s = ' + out.rate.toFixed(1) +
          ' tokens/second, measured on this device (temperature ' +
          out.settings.temperature.toFixed(2) + ', top-k ' + out.settings.topK +
          ', top-p ' + out.settings.topP.toFixed(2) + ').'
        : 'Last reply finished, but WebLLM returned no token usage, so no tokens/second number is claimed.';
    setChatStatus('Done.');
  } catch (e) {
    renderChat();
    setChatStatus('Generation failed: ' + (e && e.message ? e.message : String(e)));
  } finally {
    busy = false;
    setControlsEnabled();
  }
}

// ---------- the 50-question quiz ----------
let quizResults = FACTS.map(() => null);

function baselineLine() {
  const done = (key) => {
    const rows = (TEST_RESULTS && TEST_RESULTS[key]) || [];
    const answered = rows.filter((r) => r && !r.error);
    return answered.length ? answered.filter((r) => r.pass).length : null;
  };
  const rnn = done('rnn');
  const xf = done('xf');
  const phys = done('phys');
  const bigAnswered = quizResults.filter((r) => r && !r.error);
  const big = bigAnswered.length
    ? bigAnswered.filter((r) => r.pass).length + '/' + FACTS.length
    : 'not run yet';
  return (
    'RNN — ' + (rnn === null ? '0/' + FACTS.length + ' (measured baseline)' : rnn + '/' + FACTS.length) +
    ' · Transformer — ' + (xf === null ? '0/' + FACTS.length + ' (measured baseline)' : xf + '/' + FACTS.length) +
    ' · Physics — ' + (phys === null ? 'not measured yet (run it on the Testing tab)' : phys + '/' + FACTS.length) +
    ' · Big AI — ' + big
  );
}

function renderQuizScore() {
  const el = $('bQuizScore');
  if (el) el.textContent = baselineLine();
}

function renderQuizTable() {
  const body = $('bQuizTableBody');
  if (!body) return;
  body.innerHTML = FACTS.map((f, i) => {
    const r = quizResults[i];
    let cell;
    if (!r) cell = '<span class="t-notrun">— not run yet</span>';
    else if (r.error) cell = '<span class="t-fail">Could not run: ' + esc(r.error) + '</span>';
    else
      cell =
        (r.text ? esc(r.text) : '<i>(the model wrote nothing)</i>') +
        '<br>' + (r.pass ? '<b class="t-pass">PASS</b>' : '<b class="t-fail">FAIL</b>');
    return (
      '<tr><td>' + (i + 1) + '</td><td>' + esc(f.q) + '</td><td>' + esc(f.expect) +
      '</td><td>' + cell + '</td></tr>'
    );
  }).join('');
}

async function runQuiz() {
  if (busy || !loadedModel) return;
  busy = true;
  quizStop = false;
  setControlsEnabled();
  quizResults = FACTS.map(() => null);
  renderQuizTable();
  renderQuizScore();
  const s = readSettings();
  const modelName = loadedModel.model.name;
  try {
    for (let i = 0; i < FACTS.length; i++) {
      if (quizStop) {
        setQuizStatus('Stopped after ' + i + ' of ' + FACTS.length + ' questions. Partial score: ' + baselineLine());
        return;
      }
      setQuizStatus(
        'Asking ' + modelName + ' — question ' + (i + 1) + ' of ' + FACTS.length +
        ' (temperature ' + s.temperature.toFixed(2) + ', top-k ' + s.topK +
        ', top-p ' + s.topP.toFixed(2) + ', current system prompt)…'
      );
      try {
        const out = await generate(
          [
            { role: 'system', content: systemPrompt() },
            { role: 'user', content: FACTS[i].q }
          ],
          { stream: false, logprobs: false, maxTokens: 80 }
        );
        quizResults[i] = { text: out.text.trim(), pass: scoreFact(FACTS[i], out.text) };
      } catch (e) {
        quizResults[i] = { error: e && e.message ? e.message : String(e) };
      }
      renderQuizTable();
      renderQuizScore();
    }
    const passed = quizResults.filter((r) => r && r.pass).length;
    setQuizStatus(
      modelName + ' done — ' + passed + '/' + FACTS.length +
      ' with temperature ' + s.temperature.toFixed(2) + ', top-k ' + s.topK +
      ', top-p ' + s.topP.toFixed(2) + '. Same questions and same PASS rule as the Testing tab. ' +
      'Turn a knob or rewrite the system prompt and run it again to experiment.'
    );
  } finally {
    busy = false;
    setControlsEnabled();
    renderQuizScore();
  }
}

// ---------- init ----------
export function initBigAi() {
  if (B_READY) return;
  B_READY = true;
  // Defaults (the HTML carries them too; this also covers any
  // environment that does not parse value attributes).
  const defaults = { bTemp: '0.7', bTopK: '40', bTopP: '0.95' };
  for (const [id, v] of Object.entries(defaults)) {
    const el = $(id);
    if (el && !el.value) el.value = v;
  }
  const sys = $('bSystem');
  if (sys && !sys.value)
    sys.value = 'You are a helpful assistant. Answer clearly and briefly.';
  renderModelCards();
  renderLayers(0);
  renderChat();
  renderQuizTable();
  renderQuizScore();
  syncKnobLabels();
  setControlsEnabled();
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    setLoadStatus(noWebGpuMessage('Heads-up before you press Load: this browser does not expose WebGPU.'));
  }
  const cards = $('bModelCards');
  if (cards)
    cards.addEventListener('change', (e) => {
      const v = e && e.target && e.target.value;
      if (v && modelByKey(v).key === v) {
        selectedKey = v;
        renderModelCards();
        renderLayers(loadedModel && loadedModel.model.key === v ? 1 : 0);
      }
    });
  const wire = (id, fn, event) => {
    const el = $(id);
    if (el) el.addEventListener(event || 'click', fn);
  };
  wire('bLoadBtn', loadModel);
  wire('bUnloadBtn', unloadModel);
  wire('bChatSend', sendChat);
  wire('bChatInput', (e) => {
    if (e.key === 'Enter') sendChat();
  }, 'keydown');
  wire('bClearChat', () => {
    history = [];
    renderChat();
    setChatStatus('Chat cleared. The system prompt and knobs stay as they are.');
  });
  wire('bQuizBtn', runQuiz);
  wire('bQuizStop', () => {
    quizStop = true;
    setQuizStatus('Stopping after the current question…');
  });
  for (const id of ['bTemp', 'bTopK', 'bTopP']) wire(id, syncKnobLabels, 'input');
}
